#include "device.h"

namespace stratus::vulkan {

CommandList* VulkanDevice::beginFrame() {
    if (m_requestedExtent.width == 0 || m_requestedExtent.height == 0) return nullptr;
    if (m_swapchainDirty && (!recreateSwapchain() || m_swapchainDirty)) return nullptr;

    Frame& frame = m_frames[m_frameIndex];
    vkWaitForFences(m_device.device, 1, &frame.fence, VK_TRUE, UINT64_MAX);

    VkResult acquired = vkAcquireNextImageKHR(m_device.device, m_swapchain.swapchain, UINT64_MAX,
                                              frame.imageAcquired, VK_NULL_HANDLE, &m_imageIndex);
    if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
        m_swapchainDirty = true;
        return nullptr;
    }
    if (acquired == VK_SUBOPTIMAL_KHR)
        m_swapchainDirty = true;
    else if (!check(acquired, "vkAcquireNextImageKHR"))
        return nullptr;

    vkResetFences(m_device.device, 1, &frame.fence);
    vkResetCommandPool(m_device.device, frame.pool, 0);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!check(vkBeginCommandBuffer(frame.commands, &beginInfo), "vkBeginCommandBuffer"))
        return nullptr;

    m_imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return this;
}

void VulkanDevice::transitionImage(VkImageLayout layout) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    if (layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask =
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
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

void VulkanDevice::beginRenderPass(const Color& clear) {
    transitionImage(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    VkRenderingAttachmentInfo color{};
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color.imageView = m_imageViews[m_imageIndex];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{clear.r, clear.g, clear.b, clear.a}};

    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, m_swapchain.extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;

    VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    vkCmdBeginRendering(commands, &rendering);

    const float width = static_cast<float>(m_swapchain.extent.width);
    const float height = static_cast<float>(m_swapchain.extent.height);
    const VkViewport viewport{0.0f, height, width, -height, 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, m_swapchain.extent};
    vkCmdSetViewport(commands, 0, 1, &viewport);
    vkCmdSetScissor(commands, 0, 1, &scissor);
}

void VulkanDevice::endRenderPass() {
    vkCmdEndRendering(m_frames[m_frameIndex].commands);
}

void VulkanDevice::setPipeline(PipelineHandle pipeline) {
    auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    vkCmdBindPipeline(m_frames[m_frameIndex].commands, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      found->second);
}

void VulkanDevice::setBuffer(BufferHandle buffer) {
    auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end()) return;
    vkCmdBindDescriptorSets(m_frames[m_frameIndex].commands, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m_pipelineLayout, 0, 1, &found->second.set, 0, nullptr);
}

void VulkanDevice::setConstants(std::span<const std::byte> data) {
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    vkCmdPushConstants(m_frames[m_frameIndex].commands, m_pipelineLayout, kConstantStages, 0,
                       static_cast<uint32_t>(data.size()), data.data());
}

void VulkanDevice::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance) {
    vkCmdDraw(m_frames[m_frameIndex].commands, vertexCount, instanceCount, firstVertex,
              firstInstance);
}

void VulkanDevice::endFrame() {
    Frame& frame = m_frames[m_frameIndex];
    transitionImage(VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    if (!check(vkEndCommandBuffer(frame.commands), "vkEndCommandBuffer")) return;

    VkSemaphoreSubmitInfo wait{};
    wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    wait.semaphore = frame.imageAcquired;
    wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkSemaphoreSubmitInfo signal{};
    signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signal.semaphore = m_renderFinished[m_imageIndex];
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkCommandBufferSubmitInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    commandInfo.commandBuffer = frame.commands;

    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    if (!check(vkQueueSubmit2(m_graphicsQueue, 1, &submit, frame.fence), "vkQueueSubmit2")) return;

    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &m_renderFinished[m_imageIndex];
    present.swapchainCount = 1;
    present.pSwapchains = &m_swapchain.swapchain;
    present.pImageIndices = &m_imageIndex;

    VkResult presented = vkQueuePresentKHR(m_presentQueue, &present);
    if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR)
        m_swapchainDirty = true;
    else
        check(presented, "vkQueuePresentKHR");

    m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
}

} // namespace stratus::vulkan
