#include "device.h"
#include "stratus/log.h"

#include <algorithm>

namespace stratus::vulkan {
namespace {

void transitionTarget(VkCommandBuffer commands, VkImage image, VkImageLayout from,
                      VkImageLayout to) {
    const bool toAttachment = to == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    constexpr VkPipelineStageFlags2 kShaderStages =
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask =
        toAttachment ? kShaderStages : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    barrier.srcAccessMask =
        toAttachment ? VK_ACCESS_2_NONE : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstStageMask =
        toAttachment ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : kShaderStages;
    barrier.dstAccessMask = toAttachment ? VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                                         : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

void transitionDepth(VkCommandBuffer commands, VkImage image, VkImageLayout from, VkImageLayout to,
                     VkImageAspectFlags aspects) {
    constexpr VkPipelineStageFlags2 kDepthStages =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    constexpr VkPipelineStageFlags2 kShaderStages =
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    const bool toAttachment = to == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = toAttachment ? kShaderStages | kDepthStages : kDepthStages;
    barrier.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstStageMask = toAttachment ? kDepthStages : kShaderStages;
    barrier.dstAccessMask = toAttachment ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                         : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspects, 0, 1, 0, 1};

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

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
    m_target = 0;
    m_depthTarget = 0;
    m_pipeline = 0;
    m_computePipeline = 0;
    m_pipelineMatchesPass = false;
    m_vertexSlots = 0;
    m_hasIndexBuffer = false;
    resetBindings();
    m_transient[m_frameIndex].reset();
    m_staging[m_frameIndex].reset();
    return this;
}

bool VulkanDevice::acquireImage(const Frame& frame) {
    VkResult acquired = vkAcquireNextImageKHR(m_device.device, m_swapchain.swapchain, UINT64_MAX,
                                              frame.imageAcquired, VK_NULL_HANDLE, &m_imageIndex);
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

void VulkanDevice::beginRenderPass(const RenderPassDesc& desc) {
    const std::lock_guard lock(m_mutex);
    VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    VkImageView view = VK_NULL_HANDLE;
    VkExtent2D extent = m_swapchain.extent;
    m_target = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    PassLayout layout;
    std::array<VkImageView, kMaxColorTargets> views{};

    const auto found = m_textures.find(desc.target.id);
    if (!desc.extraTargets.empty()) {
        bool valid = desc.extraTargets.size() < kMaxColorTargets && found != m_textures.end() &&
                     found->second.renderTarget && !found->second.depth;
        for (size_t i = 0; valid && i < desc.extraTargets.size(); ++i) {
            const auto extra = m_textures.find(desc.extraTargets[i].id);
            valid = extra != m_textures.end() && extra->second.renderTarget &&
                    !extra->second.depth &&
                    extra->second.extent.width == found->second.extent.width &&
                    extra->second.extent.height == found->second.extent.height &&
                    extra->second.shape.samples == found->second.shape.samples &&
                    desc.extraTargets[i].id != desc.target.id;
            for (size_t j = 0; valid && j < i; ++j)
                valid = desc.extraTargets[j].id != desc.extraTargets[i].id;
        }
        if (!valid) {
            logging::error("vk", "color targets must be different render targets of one size");
            return;
        }
    }
    if (found != m_textures.end() && found->second.renderTarget && !found->second.depth) {
        m_target = desc.target.id;
        view = found->second.view;
        extent = found->second.extent;
        transitionTarget(commands, found->second.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        layout.window = false;
        layout.colors[0] = found->second.shape.format;
        layout.samples = found->second.shape.samples;
        for (const TextureHandle handle : desc.extraTargets) {
            const Texture& extra = m_textures.at(handle.id);
            transitionTarget(commands, extra.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            m_extraTargets[layout.colorCount - 1] = handle.id;
            views[layout.colorCount] = extra.view;
            layout.colors[layout.colorCount++] = extra.shape.format;
        }
    } else if (m_headless) {
        logging::error("vk", "a headless render pass needs a render target");
        return;
    } else {
        if (desc.target)
            logging::error("vk", "render pass target is not a render target, using the window");
        transitionImage(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        view = m_imageViews[m_imageIndex];
    }
    m_dirtyGroups[kTextureGroup] = true;
    m_pipelineMatchesPass = false;
    m_pipeline = 0;

    views[0] = view;
    std::array<VkRenderingAttachmentInfo, kMaxColorTargets> colors{};
    for (uint32_t i = 0; i < layout.colorCount; ++i) {
        VkRenderingAttachmentInfo& color = colors[i];
        color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color.imageView = views[i];
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = desc.clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color = {
            {desc.clearColor.r, desc.clearColor.g, desc.clearColor.b, desc.clearColor.a}};
    }

    if (const VkImageView resolved = bindResolve(desc.resolveTarget)) {
        colors[0].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        colors[0].resolveImageView = resolved;
        colors[0].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }

    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = layout.colorCount;
    rendering.pColorAttachments = colors.data();

    VkRenderingAttachmentInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth.imageView = bindDepthStencil(desc.depthStencil, extent);
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp =
        desc.clearDepthStencil ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil = {desc.clearDepth, desc.clearStencil};
    m_passHasDepth = depth.imageView != VK_NULL_HANDLE;
    if (m_passHasDepth) {
        rendering.pDepthAttachment = &depth;
        layout.hasDepth = true;
        layout.depth = m_textures.at(m_depthTarget).shape.format;
        if (depthAspects(depthFormatFor(layout.depth)) & VK_IMAGE_ASPECT_STENCIL_BIT)
            rendering.pStencilAttachment = &depth;
    }
    m_passLayout = layout;

    vkCmdBeginRendering(commands, &rendering);
    vkCmdSetStencilReference(commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
    m_inPass = true;

    m_passExtent = extent;
    setViewport(
        {.width = static_cast<float>(extent.width), .height = static_cast<float>(extent.height)});
    setScissor({0, 0, extent.width, extent.height});
}

void VulkanDevice::setViewport(const Viewport& viewport) {
    const std::lock_guard lock(m_mutex);
    if (!m_inPass || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    const VkViewport flipped{viewport.x,        viewport.y + viewport.height,
                             viewport.width,    -viewport.height,
                             viewport.minDepth, viewport.maxDepth};
    vkCmdSetViewport(m_frames[m_frameIndex].commands, 0, 1, &flipped);
}

void VulkanDevice::setScissor(const Rect& scissor) {
    const std::lock_guard lock(m_mutex);
    if (!m_inPass) return;
    const auto clamp = [](int64_t value, uint32_t limit) {
        return static_cast<int32_t>(std::clamp<int64_t>(value, 0, limit));
    };
    const int32_t left = clamp(scissor.x, m_passExtent.width);
    const int32_t top = clamp(scissor.y, m_passExtent.height);
    const int32_t right = clamp(int64_t{scissor.x} + scissor.width, m_passExtent.width);
    const int32_t bottom = clamp(int64_t{scissor.y} + scissor.height, m_passExtent.height);
    const VkRect2D clamped{
        {left, top}, {static_cast<uint32_t>(right - left), static_cast<uint32_t>(bottom - top)}};
    vkCmdSetScissor(m_frames[m_frameIndex].commands, 0, 1, &clamped);
}

void VulkanDevice::endRenderPass() {
    const std::lock_guard lock(m_mutex);
    if (!m_inPass) return;
    for (; m_groups.inPass > 0; --m_groups.inPass)
        emitPopGroup();
    m_inPass = false;
    VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    vkCmdEndRendering(commands);

    const auto release = [&](uint32_t id) {
        const auto found = m_textures.find(id);
        if (found != m_textures.end())
            transitionTarget(commands, found->second.image,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    };
    release(m_target);
    release(m_resolveTarget);
    for (const uint32_t id : m_extraTargets)
        release(id);
    const auto depth = m_textures.find(m_depthTarget);
    if (depth != m_textures.end())
        transitionDepth(commands, depth->second.image,
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        depthAspects(depthFormatFor(depth->second.shape.format)));
    m_target = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_dirtyGroups[kTextureGroup] = true;
}

VkImageView VulkanDevice::bindResolve(TextureHandle texture) {
    if (!texture) return VK_NULL_HANDLE;
    const auto source = m_textures.find(m_target);
    const auto target = m_textures.find(texture.id);
    if (source == m_textures.end() || target == m_textures.end() || !target->second.renderTarget) {
        logging::error("vk", "samples are resolved from one render target into another");
        return VK_NULL_HANDLE;
    }
    if (!canResolve(source->second.shape, target->second.shape, "vk")) return VK_NULL_HANDLE;
    transitionTarget(m_frames[m_frameIndex].commands, target->second.image,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    m_resolveTarget = texture.id;
    return target->second.view;
}

VkImageView VulkanDevice::bindDepthStencil(TextureHandle texture, VkExtent2D extent) {
    if (!texture) return VK_NULL_HANDLE;
    const auto found = m_textures.find(texture.id);
    if (found == m_textures.end() || !found->second.depth ||
        found->second.extent.width != extent.width ||
        found->second.extent.height != extent.height) {
        logging::error("vk", "depth texture is missing or does not match the target size");
        return VK_NULL_HANDLE;
    }

    const uint32_t samples = m_target ? m_textures.at(m_target).shape.samples : 1;
    if (found->second.shape.samples != samples) {
        logging::error("vk", "depth texture has other samples than the target");
        return VK_NULL_HANDLE;
    }

    transitionDepth(m_frames[m_frameIndex].commands, found->second.image,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    depthAspects(depthFormatFor(found->second.shape.format)));
    m_depthTarget = texture.id;
    return found->second.attachmentView;
}

void VulkanDevice::setStencilReference(uint8_t reference) {
    const std::lock_guard lock(m_mutex);
    if (!m_inPass) return;
    vkCmdSetStencilReference(m_frames[m_frameIndex].commands, VK_STENCIL_FACE_FRONT_AND_BACK,
                             reference);
}

void VulkanDevice::setPipeline(PipelineHandle pipeline) {
    const std::lock_guard lock(m_mutex);
    auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    if (found->second.compute) {
        m_computePipeline = pipeline.id;
        vkCmdBindPipeline(m_frames[m_frameIndex].commands, VK_PIPELINE_BIND_POINT_COMPUTE,
                          found->second.handle);
        return;
    }
    m_pipeline = pipeline.id;
    m_pipelineMatchesPass = found->second.layout == m_passLayout;
    if (!m_pipelineMatchesPass) {
        logging::error("vk", "pipeline attachments do not match the render pass");
        return;
    }
    vkCmdBindPipeline(m_frames[m_frameIndex].commands, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      found->second.handle);
}

void VulkanDevice::setConstants(std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    vkCmdPushConstants(m_frames[m_frameIndex].commands, m_pipelineLayout, kConstantStages, 0,
                       static_cast<uint32_t>(data.size()), data.data());
}

void VulkanDevice::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxVertexBuffers) {
        logging::error("vk", "vertex buffer slot is out of range");
        return;
    }
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.usage != BufferUsage::Vertex) {
        logging::error("vk", "that buffer is not a vertex buffer");
        m_vertexSlots &= ~(1u << slot);
        return;
    }
    const VkDeviceSize start = offset;
    vkCmdBindVertexBuffers(m_frames[m_frameIndex].commands, slot, 1, &found->second.handle, &start);
    m_vertexSlots |= 1u << slot;
}

void VulkanDevice::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_buffers.find(buffer.id);
    m_hasIndexBuffer = found != m_buffers.end() && found->second.usage == BufferUsage::Index;
    if (!m_hasIndexBuffer) {
        logging::error("vk", "that buffer is not an index buffer");
        return;
    }
    vkCmdBindIndexBuffer(m_frames[m_frameIndex].commands, found->second.handle, offset,
                         type == IndexType::Uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
}

bool VulkanDevice::isTarget(uint32_t texture) const {
    return texture != 0 && (texture == m_target || texture == m_resolveTarget ||
                            std::ranges::find(m_extraTargets, texture) != m_extraTargets.end());
}

bool VulkanDevice::prepareDraw() {
    if (!m_inPass || !m_pipelineMatchesPass) return false;
    const auto pipeline = m_pipelines.find(m_pipeline);
    if (pipeline == m_pipelines.end()) return false;
    if ((pipeline->second.vertexSlots & m_vertexSlots) != pipeline->second.vertexSlots) {
        logging::error("vk", "draw is missing a vertex buffer");
        return false;
    }
    return flushBindings();
}

void VulkanDevice::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance) {
    const std::lock_guard lock(m_mutex);
    if (!prepareDraw()) return;
    vkCmdDraw(m_frames[m_frameIndex].commands, vertexCount, instanceCount, firstVertex,
              firstInstance);
}

void VulkanDevice::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                               int32_t vertexOffset, uint32_t firstInstance) {
    const std::lock_guard lock(m_mutex);
    if (!m_hasIndexBuffer) {
        logging::error("vk", "indexed draw without an index buffer");
        return;
    }
    if (!prepareDraw()) return;
    vkCmdDrawIndexed(m_frames[m_frameIndex].commands, indexCount, instanceCount, firstIndex,
                     vertexOffset, firstInstance);
}

void VulkanDevice::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || m_inPass || !m_pipelines.contains(m_computePipeline)) {
        logging::error("vk", "dispatch needs a compute pipeline, outside a render pass");
        return;
    }
    if (m_pipelines.at(m_computePipeline).tracesRays && !isSceneBuilt()) {
        logging::error("vk", "dispatch needs an acceleration structure built this frame");
        return;
    }
    if (!bindCompute()) return;

    std::vector<const Texture*> written;
    for (const uint32_t id : m_boundStorage) {
        const auto found = m_textures.find(id);
        if (found == m_textures.end() ||
            std::ranges::find(written, &found->second) != written.end())
            continue;
        written.push_back(&found->second);
    }
    const auto fallback = m_textures.find(m_defaultStorage.id);
    written.push_back(&fallback->second);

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

bool VulkanDevice::presentImage() {
    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &m_renderFinished[m_imageIndex];
    present.swapchainCount = 1;
    present.pSwapchains = &m_swapchain.swapchain;
    present.pImageIndices = &m_imageIndex;

    const VkResult presented = watch(vkQueuePresentKHR(m_presentQueue, &present));
    if (presented == VK_ERROR_OUT_OF_DATE_KHR)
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
