#include "device.h"
#include "stratus/log.h"

#include <algorithm>

namespace stratus::vulkan {
namespace {

void memoryBarrier(VkCommandBuffer commands) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

} // namespace

CommandList* VulkanDevice::beginFrame() {
    {
        const std::lock_guard lock(m_mutex);
        if (m_recording) {
            logging::error("vk", "a frame is already being recorded");
            return nullptr;
        }
        if (m_lost) return nullptr;
        if (!m_headless) {
            if (!m_surface || m_surfaceLost) return nullptr;
            if (m_requestedExtent.width == 0 || m_requestedExtent.height == 0) return nullptr;
            if (m_swapchainDirty && (!recreateSwapchain() || m_swapchainDirty)) return nullptr;
        }
    }

    Frame& frame = m_frames[m_frameIndex];
    if (!check(watch(vkWaitForFences(m_device.device, 1, &frame.fence, VK_TRUE, UINT64_MAX)),
               "vkWaitForFences"))
        return nullptr;
    if (!m_headless && !acquireImage(frame)) return nullptr;

    const std::lock_guard lock(m_mutex);
    releaseRetired(m_frameIndex);
    m_retired[m_frameIndex].swap(m_retiredOutsideFrame);
    collectUploads();

    vkResetFences(m_device.device, 1, &frame.fence);
    vkResetCommandPool(m_device.device, frame.pool, 0);
    m_slotSerials[m_frameIndex] = ++m_frameSerial;

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!check(vkBeginCommandBuffer(frame.commands, &beginInfo), "vkBeginCommandBuffer"))
        return nullptr;

    m_imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    m_recording = true;
    vmaSetCurrentFrameIndex(m_allocator, static_cast<uint32_t>(m_frameSerial));
    beginTiming();
    m_commands = frame.commands;
    m_workersUsed = 0;
    m_splitting = false;
    m_target = 0;
    m_depthTarget = 0;
    resetBindings();
    resetFrameMemory();
    m_staging[m_frameIndex].reset();
    return this;
}

bool VulkanDevice::acquireImage(const Frame& frame) {
    VkResult acquired = vkAcquireNextImageKHR(m_device.device, m_swapchain.swapchain, UINT64_MAX,
                                              frame.imageAcquired, VK_NULL_HANDLE, &m_imageIndex);
    if (acquired == VK_ERROR_SURFACE_LOST_KHR) {
        m_surfaceLost = true;
        return false;
    }
    if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
        m_swapchainDirty = true;
        return false;
    }
    if (acquired == VK_SUBOPTIMAL_KHR) {
        if (!m_compositorRotates) m_swapchainDirty = true;
        return true;
    }
    return check(watch(acquired), "vkAcquireNextImageKHR");
}

void VulkanDevice::transitionImage(VkImageLayout layout) {
    constexpr VkPipelineStageFlags2 kWriters =
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = kWriters;
    barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    if (layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask =
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    } else if (layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }
    barrier.oldLayout = m_imageLayout;
    barrier.newLayout = layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = m_images[m_imageIndex];
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(m_frames[m_frameIndex].commands, &dependency);
    m_imageLayout = layout;
}

void VulkanDevice::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    const std::lock_guard lock(m_mutex);
    const auto* pipeline = m_pipelines.find(m_computePipeline);
    if (!m_recording || m_inPass || !pipeline) {
        logging::error("vk", "dispatch needs a compute pipeline, outside a render pass");
        return;
    }
    if (pipeline->tracesRays && !isSceneBuilt()) {
        logging::error("vk", "dispatch needs an acceleration structure built this frame");
        return;
    }
    if (!bindCompute()) return;

    std::vector<const Texture*> written;
    for (const uint32_t id : m_boundStorage) {
        const auto* found = m_textures.find(id);
        if (!found || std::ranges::find(written, found) != written.end()) continue;
        written.push_back(found);
    }
    written.push_back(m_textures.find(m_defaultStorage.id));

    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    const auto move = [&](VkImageLayout from, VkImageLayout to) {
        for (const Texture* texture : written)
            transition(commands, texture->image, texture->shape.layers, from, to,
                       VK_IMAGE_ASPECT_COLOR_BIT, 0, texture->shape.levels);
    };
    memoryBarrier(commands);
    move(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    vkCmdDispatch(commands, groupsX, groupsY, groupsZ);
    move(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    memoryBarrier(commands);
}

Recorder* VulkanDevice::acquireWorker() {
    if (m_workersUsed == m_workers.size()) {
        auto worker = std::make_unique<Recorder>(*this, false);
        if (!worker->createSecondary()) {
            worker->destroyRecorder();
            return nullptr;
        }
        m_workers.push_back(std::move(worker));
    }
    Recorder* worker = m_workers[m_workersUsed].get();
    if (!worker->beginSecondary()) return nullptr;
    ++m_workersUsed;
    return worker;
}

bool VulkanDevice::record(uint32_t parts,
                          const std::function<void(CommandList&, uint32_t)>& draw) {
    std::vector<Recorder*> workers;
    {
        const std::lock_guard lock(m_mutex);
        if (!m_recording || m_inPass || m_splitting) {
            logging::error("vk", "parts are recorded during a frame, outside a render pass");
            return false;
        }
        for (uint32_t part = 0; part < parts; ++part) {
            Recorder* worker = acquireWorker();
            if (!worker) return false;
            workers.push_back(worker);
        }
        m_splitting = true;
    }
    m_pool.run(parts, [&](uint32_t part) { draw(*workers[part], part); });

    const std::lock_guard lock(m_mutex);
    m_splitting = false;
    std::vector<VkCommandBuffer> buffers;
    buffers.reserve(parts);
    for (Recorder* worker : workers)
        if (const VkCommandBuffer buffer = worker->finishSecondary()) buffers.push_back(buffer);
    if (!buffers.empty())
        vkCmdExecuteCommands(m_commands, static_cast<uint32_t>(buffers.size()), buffers.data());
    resetBindings();
    return buffers.size() == parts;
}

bool VulkanDevice::presentImage() {
    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &m_renderFinished[m_imageIndex];
    present.swapchainCount = 1;
    present.pSwapchains = &m_swapchain.swapchain;
    present.pImageIndices = &m_imageIndex;

    const VkResult presented = watch(vkQueuePresentKHR(m_presentQueue, &present));
    if (presented == VK_ERROR_SURFACE_LOST_KHR)
        m_surfaceLost = true;
    else if (presented == VK_ERROR_OUT_OF_DATE_KHR)
        m_swapchainDirty = true;
    else if (presented == VK_SUBOPTIMAL_KHR)
        m_swapchainDirty = !m_compositorRotates || m_swapchainDirty;
    else
        return check(presented, "vkQueuePresentKHR");
    return true;
}

bool VulkanDevice::endFrame() {
    const std::lock_guard lock(m_mutex);
    if (!m_recording) return false;
    Frame& frame = m_frames[m_frameIndex];
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    writeTimestamp(m_spans[m_frameIndex].close());
    m_recording = false;
    if (!m_headless) transitionImage(VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    if (!check(watch(vkEndCommandBuffer(frame.commands)), "vkEndCommandBuffer")) {
        markLost();
        return false;
    }

    VkCommandBufferSubmitInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    commandInfo.commandBuffer = frame.commands;

    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;

    VkSemaphoreSubmitInfo wait{};
    VkSemaphoreSubmitInfo signal{};
    if (!m_headless) {
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wait.semaphore = frame.imageAcquired;
        wait.stageMask =
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signal.semaphore = m_renderFinished[m_imageIndex];
        signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        submit.waitSemaphoreInfoCount = 1;
        submit.pWaitSemaphoreInfos = &wait;
        submit.signalSemaphoreInfoCount = 1;
        submit.pSignalSemaphoreInfos = &signal;
    }
    flushUploads();
    collectUploads();
    const std::lock_guard queue(m_queueMutex);
    if (!check(watch(vkQueueSubmit2(m_graphicsQueue, 1, &submit, frame.fence)), "vkQueueSubmit2")) {
        markLost();
        return false;
    }
    const bool presented = m_headless || presentImage();

    m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
    return presented;
}

} // namespace stratus::vulkan
