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

} // namespace

void Recorder::beginRenderPass(const RenderPassDesc& desc) {
    const auto lock = lockFrame();
    VkCommandBuffer commands = m_commands;
    VkImageView view = VK_NULL_HANDLE;
    VkExtent2D extent = m_owner.m_swapchain.extent;
    m_target = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    PassLayout layout;
    std::array<VkImageView, kMaxColorTargets> views{};

    const auto* found = m_owner.m_textures.find(desc.target.id);
    if (!desc.extraTargets.empty()) {
        bool valid = desc.extraTargets.size() < kMaxColorTargets && found && found->renderTarget &&
                     !found->depth;
        for (size_t i = 0; valid && i < desc.extraTargets.size(); ++i) {
            const auto* extra = m_owner.m_textures.find(desc.extraTargets[i].id);
            valid = extra && extra->renderTarget && !extra->depth &&
                    extra->extent.width == found->extent.width &&
                    extra->extent.height == found->extent.height &&
                    extra->shape.samples == found->shape.samples &&
                    desc.extraTargets[i].id != desc.target.id;
            for (size_t j = 0; valid && j < i; ++j)
                valid = desc.extraTargets[j].id != desc.extraTargets[i].id;
        }
        if (!valid) {
            logging::error("vk", "color targets must be different render targets of one size");
            return;
        }
    }
    if (found && found->renderTarget && !found->depth) {
        m_target = desc.target.id;
        view = found->view;
        extent = found->extent;
        transitionTarget(commands, found->image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        layout.window = false;
        layout.colors[0] = found->shape.format;
        layout.samples = found->shape.samples;
        for (const TextureHandle handle : desc.extraTargets) {
            const auto& extra = *m_owner.m_textures.find(handle.id);
            transitionTarget(commands, extra.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            m_extraTargets[layout.colorCount - 1] = handle.id;
            views[layout.colorCount] = extra.view;
            layout.colors[layout.colorCount++] = extra.shape.format;
        }
    } else if (!m_isFrameList) {
        logging::error("vk", "only the frame's command list draws to the window");
        return;
    } else if (m_owner.m_headless) {
        logging::error("vk", "a headless render pass needs a render target");
        return;
    } else {
        if (desc.target)
            logging::error("vk", "render pass target is not a render target, using the window");
        m_owner.transitionImage(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        view = m_owner.m_imageViews[m_owner.m_imageIndex];
    }
    m_dirty |= 1u << kTextureGroup;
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
        layout.depth = m_owner.m_textures.find(m_depthTarget)->shape.format;
        if (depthAspects(m_owner.depthFormatFor(layout.depth)) & VK_IMAGE_ASPECT_STENCIL_BIT)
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

void Recorder::setViewport(const Viewport& viewport) {
    if (!m_inPass || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    const VkViewport flipped{viewport.x,        viewport.y + viewport.height,
                             viewport.width,    -viewport.height,
                             viewport.minDepth, viewport.maxDepth};
    vkCmdSetViewport(m_commands, 0, 1, &flipped);
}

void Recorder::setScissor(const Rect& scissor) {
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
    vkCmdSetScissor(m_commands, 0, 1, &clamped);
}

void Recorder::endRenderPass() {
    const auto lock = lockFrame();
    if (!m_inPass) return;
    for (; m_groups.inPass > 0; --m_groups.inPass)
        emitPopGroup();
    m_inPass = false;
    VkCommandBuffer commands = m_commands;
    vkCmdEndRendering(commands);

    const auto release = [&](uint32_t id) {
        const auto* found = m_owner.m_textures.find(id);
        if (found)
            transitionTarget(commands, found->image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    };
    release(m_target);
    release(m_resolveTarget);
    for (const uint32_t id : m_extraTargets)
        release(id);
    const auto* depth = m_owner.m_textures.find(m_depthTarget);
    if (depth)
        transitionDepth(commands, depth->image, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        depthAspects(m_owner.depthFormatFor(depth->shape.format)));
    m_target = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_dirty |= 1u << kTextureGroup;
}

VkImageView Recorder::bindResolve(TextureHandle texture) {
    if (!texture) return VK_NULL_HANDLE;
    const auto* source = m_owner.m_textures.find(m_target);
    const auto* target = m_owner.m_textures.find(texture.id);
    if (!source || !target || !target->renderTarget) {
        logging::error("vk", "samples are resolved from one render target into another");
        return VK_NULL_HANDLE;
    }
    if (!canResolve(source->shape, target->shape, "vk")) return VK_NULL_HANDLE;
    transitionTarget(m_commands, target->image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    m_resolveTarget = texture.id;
    return target->view;
}

VkImageView Recorder::bindDepthStencil(TextureHandle texture, VkExtent2D extent) {
    if (!texture) return VK_NULL_HANDLE;
    const auto* found = m_owner.m_textures.find(texture.id);
    if (!found || !found->depth || found->extent.width != extent.width ||
        found->extent.height != extent.height) {
        logging::error("vk", "depth texture is missing or does not match the target size");
        return VK_NULL_HANDLE;
    }

    const uint32_t samples = m_target ? m_owner.m_textures.find(m_target)->shape.samples : 1;
    if (found->shape.samples != samples) {
        logging::error("vk", "depth texture has other samples than the target");
        return VK_NULL_HANDLE;
    }

    transitionDepth(m_commands, found->image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    depthAspects(m_owner.depthFormatFor(found->shape.format)));
    m_depthTarget = texture.id;
    return found->attachmentView;
}

void Recorder::setStencilReference(uint8_t reference) {
    if (!m_inPass) return;
    vkCmdSetStencilReference(m_commands, VK_STENCIL_FACE_FRONT_AND_BACK, reference);
}

void Recorder::setPipeline(PipelineHandle pipeline) {
    const auto* found = m_owner.m_pipelines.find(pipeline.id);
    if (!found) return;
    if (found->compute && !m_isFrameList) {
        logging::error("vk", "compute runs on the frame's command list");
        return;
    }
    if (found->compute) {
        m_computePipeline = pipeline.id;
        vkCmdBindPipeline(m_commands, VK_PIPELINE_BIND_POINT_COMPUTE, found->handle);
        return;
    }
    m_pipeline = pipeline.id;
    m_pipelineMatchesPass = found->layout == m_passLayout;
    if (!m_pipelineMatchesPass) {
        logging::error("vk", "pipeline attachments do not match the render pass");
        return;
    }
    vkCmdBindPipeline(m_commands, VK_PIPELINE_BIND_POINT_GRAPHICS, found->handle);
    if (m_uniformCount != found->uniformSlots) {
        m_uniformCount = found->uniformSlots;
        m_dirty |= kRebindUniforms;
    }
    m_neededSlots = found->vertexSlots;
}

void Recorder::setConstants(std::span<const std::byte> data) {
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    vkCmdPushConstants(m_commands, m_owner.m_pipelineLayouts.back(), kConstantStages, 0,
                       static_cast<uint32_t>(data.size()), data.data());
}

void Recorder::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxVertexBuffers) {
        logging::error("vk", "vertex buffer slot is out of range");
        return;
    }
    const auto* found = m_owner.m_buffers.find(buffer.id);
    if (!found || found->usage != BufferUsage::Vertex) {
        logging::error("vk", "that buffer is not a vertex buffer");
        m_vertexSlots &= ~(1u << slot);
        return;
    }
    const VkDeviceSize start = offset;
    vkCmdBindVertexBuffers(m_commands, slot, 1, &found->handle, &start);
    m_vertexSlots |= 1u << slot;
}

void Recorder::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const auto* found = m_owner.m_buffers.find(buffer.id);
    m_hasIndexBuffer = found && found->usage == BufferUsage::Index;
    if (!m_hasIndexBuffer) {
        logging::error("vk", "that buffer is not an index buffer");
        return;
    }
    vkCmdBindIndexBuffer(m_commands, found->handle, offset,
                         type == IndexType::Uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
}

bool Recorder::isTarget(uint32_t texture) const {
    return texture != 0 && (texture == m_target || texture == m_resolveTarget ||
                            std::ranges::find(m_extraTargets, texture) != m_extraTargets.end());
}

bool Recorder::prepareDraw() {
    if (!m_inPass || !m_pipelineMatchesPass) return false;
    if (m_neededSlots & ~m_vertexSlots) {
        logging::error("vk", "draw is missing a vertex buffer");
        return false;
    }
    return !m_dirty || flushBindings();
}

void Recorder::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                    uint32_t firstInstance) {
    if (!prepareDraw()) return;
    vkCmdDraw(m_commands, vertexCount, instanceCount, firstVertex, firstInstance);
}

void Recorder::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                           int32_t vertexOffset, uint32_t firstInstance) {
    if (!m_hasIndexBuffer) {
        logging::error("vk", "indexed draw without an index buffer");
        return;
    }
    if (!prepareDraw()) return;
    vkCmdDrawIndexed(m_commands, indexCount, instanceCount, firstIndex, vertexOffset,
                     firstInstance);
}

void Recorder::resetBindings() {
    m_boundTextures.fill(0);
    m_boundScene = 0;
    m_boundSamplers.fill(0);
    m_boundStorage.fill(0);
    m_boundStorageLevels.fill(0);
    m_boundBuffers.fill(0);
    m_boundOffsets.fill(0);
    m_boundUniforms.fill(0);
    m_boundUniformOffsets.fill(0);
    m_uniformDynamic.fill(false);
    m_dirty = kAllGroups;
    m_textureCount = 0;
    m_dynamicOffsets.fill(0);
    m_uniformSets.fill(VK_NULL_HANDLE);
    m_textureSets.clear();
    m_samplerSets.clear();

    m_uniformCount = 1;
    m_computePipeline = 0;
    m_pipeline = 0;
    m_pipelineMatchesPass = false;
    m_vertexSlots = 0;
    m_hasIndexBuffer = false;
}

void Recorder::resetFrameMemory() {
    Descriptors& descriptors = m_descriptors[m_owner.m_frameIndex];
    for (VkDescriptorPool pool : descriptors.pools)
        vkResetDescriptorPool(m_owner.m_device.device, pool, 0);
    descriptors.active = 0;
    m_transient[m_owner.m_frameIndex].reset();
}

void Recorder::setTexture(uint32_t slot, TextureHandle texture) {
    if (slot >= m_owner.m_limits.textureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    m_textureCount = std::max(m_textureCount, slot + 1);
    m_dirty |= 1u << kTextureGroup;
}

void Recorder::setSampler(uint32_t slot, SamplerHandle sampler) {
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    m_dirty |= 1u << kSamplerGroup;
}

void Recorder::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxBufferSlots) return;
    const auto* found = m_owner.m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("vk", "storage buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundBuffers[slot] == buffer.id && m_boundOffsets[slot] == offset) return;
    m_boundBuffers[slot] = buffer.id;
    m_boundOffsets[slot] = offset;
    m_dirty |= 1u << kBufferGroup;
}

void Recorder::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxUniformSlots) return;
    if (m_boundUniforms[slot] == buffer.id && m_uniformDynamic[slot] &&
        offset % kUniformOffsetAlignment == 0 && offset < m_uniformSizes[slot]) {
        if (m_boundUniformOffsets[slot] == offset) return;
        m_dirty |= kRebindUniforms;
        m_boundUniformOffsets[slot] = offset;
        return;
    }
    const auto* found = m_owner.m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("vk", "uniform buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundUniforms[slot] == buffer.id && m_boundUniformOffsets[slot] == offset) return;
    const bool dynamic = found && found->transient;
    m_dirty |=
        m_boundUniforms[slot] == buffer.id && dynamic ? kRebindUniforms : 1u << kUniformGroup;
    m_boundUniforms[slot] = buffer.id;
    m_boundUniformOffsets[slot] = offset;
    m_uniformDynamic[slot] = dynamic;
    m_uniformSizes[slot] = found ? found->size : 0;
}

VkDescriptorSet Recorder::allocateSet(VkDescriptorSetLayout layout) {
    Descriptors& frame = m_descriptors[m_owner.m_frameIndex];
    while (true) {
        const bool fresh = frame.active == frame.pools.size();
        if (fresh) {
            std::array<VkDescriptorPoolSize, kBindGroupCount + 2> sizes{};
            for (uint32_t group = 0; group < kBindGroupCount; ++group)
                sizes[group] = {kGroups[group].type, m_owner.groupSlots(group) * kSetsPerPool};
            sizes[kBindGroupCount] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                      std::max(m_owner.m_limits.storageTextureSlots, 1u) *
                                          kSetsPerPool};

            sizes[kBindGroupCount + 1] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                          kSetsPerPool};

            VkDescriptorPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            info.maxSets = kSetsPerPool;
            info.poolSizeCount =
                static_cast<uint32_t>(sizes.size()) - (m_owner.m_limits.rayQuery ? 0 : 1);
            info.pPoolSizes = sizes.data();
            VkDescriptorPool pool = VK_NULL_HANDLE;
            if (!check(vkCreateDescriptorPool(m_owner.m_device.device, &info, nullptr, &pool),
                       "vkCreateDescriptorPool"))
                return VK_NULL_HANDLE;
            frame.pools.push_back(pool);
        }

        VkDescriptorSetAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        info.descriptorPool = frame.pools[frame.active];
        info.descriptorSetCount = 1;
        info.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        const VkResult result = vkAllocateDescriptorSets(m_owner.m_device.device, &info, &set);
        if (result == VK_SUCCESS) return set;
        if (fresh ||
            (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL)) {
            check(result, "vkAllocateDescriptorSets");
            return VK_NULL_HANDLE;
        }
        ++frame.active;
    }
}

void Recorder::writeSet(uint32_t group, VkDescriptorSet set, bool compute, uint32_t uniformSlots) {
    std::array<VkDescriptorImageInfo, std::max(kMaxTextureSlots, kMaxSamplerSlots)> images{};
    std::array<VkDescriptorBufferInfo, std::max(kMaxBufferSlots, kMaxUniformSlots)> buffers{};
    const uint32_t slots = group == kUniformGroup ? uniformSlots : m_owner.groupSlots(group);

    for (uint32_t slot = 0; slot < slots; ++slot) {
        if (group == kTextureGroup) {
            const auto* found = m_owner.m_textures.find(sampledTexture(slot, compute));
            images[slot] = {VK_NULL_HANDLE, found->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        } else if (group == kSamplerGroup) {
            const auto* found = m_owner.m_samplers.find(boundSampler(slot));
            images[slot] = {*found, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        } else if (group == kUniformGroup) {
            const auto* found = m_owner.m_buffers.find(m_boundUniforms[slot]);
            VkDeviceSize offset = m_boundUniformOffsets[slot];
            if (!found || found->usage != BufferUsage::Uniform) {
                found = m_owner.m_buffers.find(m_owner.m_defaultUniform.id);
                offset = 0;
            }
            if (found->transient) offset = 0;
            buffers[slot] = {
                found->handle, offset,
                std::min<VkDeviceSize>(found->size - offset, m_owner.m_maxUniformRange)};
        } else {
            const auto* found = m_owner.m_buffers.find(m_boundBuffers[slot]);
            VkDeviceSize offset = m_boundOffsets[slot];
            if (!found || found->usage != BufferUsage::Storage) {
                found = m_owner.m_buffers.find(m_owner.m_defaultBuffer.id);
                offset = 0;
            }
            buffers[slot] = {found->handle, offset, VK_WHOLE_SIZE};
        }
    }

    std::array<VkWriteDescriptorSet,
               std::max({kMaxTextureSlots, kMaxSamplerSlots, kMaxBufferSlots, kMaxUniformSlots})>
        writes{};
    const bool buffer = group == kBufferGroup || group == kUniformGroup;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        VkWriteDescriptorSet& write = writes[slot];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = slot;
        write.descriptorType = kGroups[group].type;
        write.descriptorCount = 1;
        write.pImageInfo = buffer ? nullptr : &images[slot];
        write.pBufferInfo = buffer ? &buffers[slot] : nullptr;
    }
    vkUpdateDescriptorSets(m_owner.m_device.device, slots, writes.data(), 0, nullptr);
}

uint32_t Recorder::sampledTexture(uint32_t slot, bool compute) const {
    const uint32_t id = m_boundTextures[slot];
    const auto* found = m_owner.m_textures.find(id);
    if (!found || isTarget(id) || id == m_depthTarget || found->shape.samples != 1 ||
        (compute && isStorageBound(id)))
        return m_owner.m_defaultTexture.id;
    return id;
}

uint32_t Recorder::boundSampler(uint32_t slot) const {
    const uint32_t id = m_boundSamplers[slot];
    return m_owner.m_samplers.find(id) ? id : m_owner.m_defaultSampler.id;
}

VkDescriptorSet Recorder::cachedSet(uint32_t group) {
    BindingKey key{};
    const uint32_t slots = group == kTextureGroup ? m_textureCount : kMaxSamplerSlots;
    for (uint32_t slot = 0; slot < slots; ++slot)
        key[slot] = group == kTextureGroup ? sampledTexture(slot, false) : boundSampler(slot);
    SetCache& cache = group == kTextureGroup ? m_textureSets : m_samplerSets;
    const auto found = cache.find(key);
    if (found != cache.end()) return found->second;
    const VkDescriptorSet set = allocateSet(m_owner.m_setLayouts[group]);
    if (!set) return VK_NULL_HANDLE;
    writeSet(group, set);
    cache.emplace(key, set);
    return set;
}

bool Recorder::flushBindings() {
    const VkCommandBuffer commands = m_commands;
    uint32_t pending = m_dirty;
    if (pending & kRebindUniforms) pending |= 1u << kUniformGroup;
    for (pending &= kAllGroups; pending; pending &= pending - 1) {
        const auto group = static_cast<uint32_t>(std::countr_zero(pending));
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkPipelineLayout layout = m_owner.m_pipelineLayouts.back();
        uint32_t dynamicCount = 0;
        if (group == kTextureGroup || group == kSamplerGroup) {
            set = cachedSet(group);
            if (!set) return false;
        } else if (group == kBufferGroup) {
            set = allocateSet(m_owner.m_setLayouts[group]);
            if (!set) return false;
            writeSet(group, set);
        } else {
            if (m_dirty & (1u << group)) m_uniformSets.fill(VK_NULL_HANDLE);
            VkDescriptorSet& cached = m_uniformSets[m_uniformCount - 1];
            if (!cached) {
                const VkDescriptorSet fresh =
                    allocateSet(m_owner.m_uniformLayouts[m_uniformCount - 1]);
                if (!fresh) return false;
                writeSet(group, fresh, false, m_uniformCount);
                cached = fresh;
            }
            set = cached;
            for (uint32_t slot = 0; slot < m_uniformCount; ++slot)
                m_dynamicOffsets[slot] = m_uniformDynamic[slot] ? m_boundUniformOffsets[slot] : 0;
            dynamicCount = m_uniformCount;
            layout = m_owner.m_pipelineLayouts[m_uniformCount - 1];
        }
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, group, 1, &set,
                                dynamicCount, m_dynamicOffsets.data());
        m_dirty &= ~(1u << group);
        if (group == kUniformGroup) m_dirty &= ~kRebindUniforms;
    }
    return true;
}

bool Recorder::isStorageBound(uint32_t texture) const {
    return texture != 0 && std::ranges::find(m_boundStorage, texture) != m_boundStorage.end();
}

BufferSlice Recorder::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    if (!m_owner.m_recording || data.empty()) {
        logging::error("vk", "transient data needs a frame and at least one byte");
        return {};
    }
    const size_t padding = usage == BufferUsage::Uniform ? m_owner.m_maxUniformRange : 0;
    const BufferSlice slice =
        m_transient[m_owner.m_frameIndex].reserve(usage, data.size(), [&](size_t capacity) {
            const std::lock_guard lock(m_owner.m_mutex);
            return m_owner.allocateBuffer(capacity + padding, usage, true);
        });
    if (!slice) return {};
    const auto& buffer = *m_owner.m_buffers.find(slice.buffer.id);
    if (!m_owner.writeMapped(buffer, slice.offset, data)) return {};
    return slice;
}

void Recorder::emitPushGroup(const char* name) {
    if (!vkCmdBeginDebugUtilsLabelEXT) return;
    VkDebugUtilsLabelEXT label{};
    label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    label.pLabelName = name;
    vkCmdBeginDebugUtilsLabelEXT(m_commands, &label);
}

void Recorder::emitPopGroup() {
    if (vkCmdEndDebugUtilsLabelEXT) vkCmdEndDebugUtilsLabelEXT(m_commands);
}

void Recorder::pushGroup(const char* name) {
    if (!name) return;
    m_groups.open(m_inPass);
    emitPushGroup(name);
}

void Recorder::popGroup() {
    if (m_groups.close(m_inPass, "vk")) emitPopGroup();
}

bool Recorder::updateTexture(TextureHandle, const TextureRegion&, std::span<const std::byte>) {
    logging::error("vk", "textures are updated on the frame's command list");
    return false;
}

bool Recorder::generateMipmaps(TextureHandle) {
    logging::error("vk", "mipmaps are generated on the frame's command list");
    return false;
}

bool Recorder::blit(const BlitDesc&) {
    logging::error("vk", "blits run on the frame's command list");
    return false;
}

ReadbackHandle Recorder::readback(TextureHandle, std::span<const Rect>) {
    logging::error("vk", "readbacks are recorded on the frame's command list");
    return {};
}

std::unique_lock<std::recursive_mutex> Recorder::lockFrame() {
    std::unique_lock lock(m_owner.m_mutex, std::defer_lock);
    if (m_isFrameList) lock.lock();
    return lock;
}

bool Recorder::createSecondary() {
    for (uint32_t frame = 0; frame < kFramesInFlight; ++frame) {
        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = m_owner.m_graphicsFamily;
        if (!check(
                vkCreateCommandPool(m_owner.m_device.device, &poolInfo, nullptr, &m_pools[frame]),
                "vkCreateCommandPool"))
            return false;

        VkCommandBufferAllocateInfo allocateInfo{};
        allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocateInfo.commandPool = m_pools[frame];
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        allocateInfo.commandBufferCount = 1;
        if (!check(vkAllocateCommandBuffers(m_owner.m_device.device, &allocateInfo,
                                            &m_secondaries[frame]),
                   "vkAllocateCommandBuffers"))
            return false;
    }
    return true;
}

bool Recorder::beginSecondary() {
    const uint32_t frame = m_owner.m_frameIndex;
    vkResetCommandPool(m_owner.m_device.device, m_pools[frame], 0);
    m_commands = m_secondaries[frame];

    VkCommandBufferInheritanceInfo inheritance{};
    inheritance.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    beginInfo.pInheritanceInfo = &inheritance;
    if (!check(vkBeginCommandBuffer(m_commands, &beginInfo), "vkBeginCommandBuffer")) return false;

    m_inPass = false;
    m_target = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_groups = {};
    m_pending = true;
    resetBindings();
    resetFrameMemory();
    return true;
}

VkCommandBuffer Recorder::finishSecondary() {
    if (!m_pending) return VK_NULL_HANDLE;
    m_pending = false;
    endRenderPass();
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    if (!check(vkEndCommandBuffer(m_commands), "vkEndCommandBuffer")) return VK_NULL_HANDLE;
    return m_commands;
}

void Recorder::destroyRecorder() {
    for (Descriptors& descriptors : m_descriptors)
        for (VkDescriptorPool pool : descriptors.pools)
            vkDestroyDescriptorPool(m_owner.m_device.device, pool, nullptr);
    for (VkCommandPool pool : m_pools)
        vkDestroyCommandPool(m_owner.m_device.device, pool, nullptr);
}

} // namespace stratus::vulkan
