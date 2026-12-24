#include "metal/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <cstring>

namespace stratus::metal {
void MetalDevice::watch(MTL::CommandBuffer* commands, const char* what) {
    const MTL::HandlerFunction report = [lost = m_lost, what](MTL::CommandBuffer* done) {
        if (done->status() != MTL::CommandBufferStatusError) return;
        NS::Error* error = done->error();
        logging::error("metal", "%s: %s", what,
                       error ? error->localizedDescription()->utf8String() : "failed");
        if (error && (error->code() == MTL::CommandBufferErrorDeviceRemoved ||
                      error->code() == MTL::CommandBufferErrorAccessRevoked))
            lost->store(true);
    };
    commands->addCompletedHandler(report);
}

bool MetalDevice::isLost() const {
    return *m_lost;
}

CommandList* MetalDevice::beginFrame() {
    NS::SharedPtr<MTL::CommandBuffer> previous;
    {
        const std::lock_guard lock(m_mutex);
        if (m_recording) {
            logging::error("metal", "a frame is already being recorded");
            return nullptr;
        }
        if (isLost() || (!m_headless && (m_width == 0 || m_height == 0))) return nullptr;
        previous = m_submitted[m_frameIndex];
    }
    const AutoreleasePool pool;
    if (previous) previous->waitUntilCompleted();
    if (previous && m_gpuTimings &&
        previous->status() == MTL::CommandBufferStatusCompleted) {
        const double milliseconds = (previous->GPUEndTime() - previous->GPUStartTime()) * 1e3;
        const std::lock_guard lock(m_mutex);
        m_timings = {{"frame", 0, milliseconds}};
    }

    NS::SharedPtr<CA::MetalDrawable> drawable;
    if (!m_headless) {
        const CGSize size{static_cast<CGFloat>(m_width), static_cast<CGFloat>(m_height)};
        m_layer->setDrawableSize(size);
        drawable = keep(m_layer->nextDrawable());
        if (!drawable) return nullptr;
    }

    const std::lock_guard lock(m_mutex);
    m_commands = keep(m_queue->commandBuffer());
    if (!check(m_commands.get(), nullptr, "commandBuffer")) return nullptr;
    m_drawable = drawable;
    m_recording = true;
    m_pipeline = 0;
    m_pipelineMatchesPass = false;
    m_vertexSlots = 0;
    m_indexBuffer = 0;
    m_constants = {};
    resetBindings();
    m_transient[m_frameIndex].reset();
    m_staging[m_frameIndex].reset();
    return this;
}

bool MetalDevice::endFrame() {
    const std::lock_guard lock(m_mutex);
    if (!m_recording) return false;
    const AutoreleasePool pool;
    endRenderPass();
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    if (m_drawable) m_commands->presentDrawable(m_drawable.get());
    watch(m_commands.get(), "frame");
    m_commands->commit();
    m_submitted[m_frameIndex] = m_commands;
    m_commands.reset();
    m_drawable.reset();
    m_recording = false;
    m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
    return true;
}

void MetalDevice::beginRenderPass(const RenderPassDesc& desc) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || m_encoder) return;
    const AutoreleasePool pool;

    PassLayout layout;
    std::array<MTL::Texture*, kMaxColorTargets> views{};
    uint32_t width = 0;
    uint32_t height = 0;
    m_target = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_resolveTarget = 0;

    const auto found = m_textures.find(desc.target.id);
    if (!desc.extraTargets.empty()) {
        bool valid = desc.extraTargets.size() < kMaxColorTargets && found != m_textures.end() &&
                     found->second.renderTarget && !found->second.depth;
        for (size_t i = 0; valid && i < desc.extraTargets.size(); ++i) {
            const auto extra = m_textures.find(desc.extraTargets[i].id);
            valid = extra != m_textures.end() && extra->second.renderTarget &&
                    !extra->second.depth &&
                    extra->second.shape.width == found->second.shape.width &&
                    extra->second.shape.height == found->second.shape.height &&
                    extra->second.shape.samples == found->second.shape.samples &&
                    desc.extraTargets[i].id != desc.target.id;
            for (size_t j = 0; valid && j < i; ++j)
                valid = desc.extraTargets[j].id != desc.extraTargets[i].id;
        }
        if (!valid) {
            logging::error("metal", "color targets must be different render targets of one size");
            return;
        }
    }
    if (found != m_textures.end() && found->second.renderTarget && !found->second.depth) {
        m_target = desc.target.id;
        views[0] = found->second.handle.get();
        width = found->second.shape.width;
        height = found->second.shape.height;
        layout.window = false;
        layout.colors[0] = found->second.shape.format;
        layout.samples = found->second.shape.samples;
        for (const TextureHandle handle : desc.extraTargets) {
            const Texture& extra = m_textures.at(handle.id);
            m_extraTargets[layout.colorCount - 1] = handle.id;
            views[layout.colorCount] = extra.handle.get();
            layout.colors[layout.colorCount++] = extra.shape.format;
        }
    } else if (m_headless) {
        logging::error("metal", "a headless render pass needs a render target");
        return;
    } else {
        if (desc.target)
            logging::error("metal", "render pass target is not a render target, using the window");
        views[0] = m_drawable->texture();
        width = static_cast<uint32_t>(views[0]->width());
        height = static_cast<uint32_t>(views[0]->height());
    }

    MTL::RenderPassDescriptor* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    for (uint32_t i = 0; i < layout.colorCount; ++i) {
        MTL::RenderPassColorAttachmentDescriptor* color = pass->colorAttachments()->object(i);
        color->setTexture(views[i]);
        color->setLoadAction(desc.clear ? MTL::LoadActionClear : MTL::LoadActionLoad);
        color->setStoreAction(MTL::StoreActionStore);
        color->setClearColor(MTL::ClearColor::Make(desc.clearColor.r, desc.clearColor.g,
                                                   desc.clearColor.b, desc.clearColor.a));
    }

    if (desc.resolveTarget) attachResolve(pass->colorAttachments()->object(0), desc.resolveTarget);

    if (desc.depthStencil) {
        const auto depth = m_textures.find(desc.depthStencil.id);
        if (depth == m_textures.end() || !depth->second.depth ||
            depth->second.shape.width != width || depth->second.shape.height != height) {
            logging::error("metal", "depth texture is missing or does not match the target size");
        } else if (depth->second.shape.samples != layout.samples) {
            logging::error("metal", "depth texture has other samples than the target");
        } else {
            const MTL::LoadAction load =
                desc.clearDepthStencil ? MTL::LoadActionClear : MTL::LoadActionLoad;
            MTL::RenderPassDepthAttachmentDescriptor* attachment = pass->depthAttachment();
            attachment->setTexture(depth->second.handle.get());
            attachment->setLoadAction(load);
            attachment->setStoreAction(MTL::StoreActionStore);
            attachment->setClearDepth(desc.clearDepth);
            if (depth->second.shape.format == TextureFormat::DepthStencil) {
                MTL::RenderPassStencilAttachmentDescriptor* stencil = pass->stencilAttachment();
                stencil->setTexture(depth->second.handle.get());
                stencil->setLoadAction(load);
                stencil->setStoreAction(MTL::StoreActionStore);
                stencil->setClearStencil(desc.clearStencil);
            }
            m_depthTarget = desc.depthStencil.id;
            layout.hasDepth = true;
            layout.depth = depth->second.shape.format;
        }
    }

    m_encoder = keep(m_commands->renderCommandEncoder(pass));
    if (!check(m_encoder.get(), nullptr, "renderCommandEncoder")) return;
    m_encoder->setFrontFacingWinding(MTL::WindingCounterClockwise);
    m_passLayout = layout;
    m_passWidth = width;
    m_passHeight = height;
    m_pipeline = 0;
    m_pipelineMatchesPass = false;
    m_emptyScissor = false;
    m_dirty = true;
}

void MetalDevice::attachResolve(MTL::RenderPassColorAttachmentDescriptor* color,
                                TextureHandle target) {
    const auto source = m_textures.find(m_target);
    const auto found = m_textures.find(target.id);
    if (source == m_textures.end() || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("metal", "samples are resolved from one render target into another");
        return;
    }
    if (!canResolve(source->second.shape, found->second.shape, "metal")) return;
    color->setResolveTexture(found->second.handle.get());
    color->setStoreAction(MTL::StoreActionStoreAndMultisampleResolve);
    m_resolveTarget = target.id;
}

void MetalDevice::endRenderPass() {
    const std::lock_guard lock(m_mutex);
    if (!m_encoder) return;
    const AutoreleasePool pool;
    for (; m_groups.inPass > 0; --m_groups.inPass)
        emitPopGroup();
    m_encoder->endEncoding();
    m_encoder.reset();
    m_target = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_resolveTarget = 0;
}

void MetalDevice::setViewport(const Viewport& viewport) {
    const std::lock_guard lock(m_mutex);
    if (!m_encoder || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    m_encoder->setViewport(MTL::Viewport{viewport.x, viewport.y, viewport.width, viewport.height,
                                         viewport.minDepth, viewport.maxDepth});
}

void MetalDevice::setScissor(const Rect& scissor) {
    const std::lock_guard lock(m_mutex);
    if (!m_encoder) return;
    const auto clamp = [](int64_t value, uint32_t limit) {
        return static_cast<NS::UInteger>(std::clamp<int64_t>(value, 0, limit));
    };
    const NS::UInteger left = clamp(scissor.x, m_passWidth);
    const NS::UInteger top = clamp(scissor.y, m_passHeight);
    const NS::UInteger right = clamp(int64_t{scissor.x} + scissor.width, m_passWidth);
    const NS::UInteger bottom = clamp(int64_t{scissor.y} + scissor.height, m_passHeight);
    m_emptyScissor = right == left || bottom == top;
    if (!m_emptyScissor)
        m_encoder->setScissorRect(MTL::ScissorRect{left, top, right - left, bottom - top});
}

void MetalDevice::setStencilReference(uint8_t reference) {
    const std::lock_guard lock(m_mutex);
    if (m_encoder) m_encoder->setStencilReferenceValue(reference);
}

void MetalDevice::setPipeline(PipelineHandle pipeline) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end() || !m_encoder) return;
    const AutoreleasePool pool;
    const Pipeline& state = found->second;
    m_pipeline = pipeline.id;
    m_pipelineMatchesPass = state.layout == m_passLayout;
    if (!m_pipelineMatchesPass) {
        logging::error("metal", "pipeline attachments do not match the render pass");
        return;
    }
    m_encoder->setRenderPipelineState(state.state.get());
    m_encoder->setDepthStencilState(state.depthStencil.get());
    m_encoder->setCullMode(state.cull);
    m_encoder->setTriangleFillMode(state.fill);
    m_encoder->setDepthClipMode(state.depthClip);
    m_encoder->setDepthBias(state.depthBias, state.slopeBias, 0.0f);
}

void MetalDevice::setConstants(std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    std::memcpy(m_constants.data(), data.data(), data.size());
    m_dirty = true;
}

void MetalDevice::setTexture(uint32_t slot, TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxTextureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    m_dirty = true;
}

void MetalDevice::setSampler(uint32_t slot, SamplerHandle sampler) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    m_dirty = true;
}

void MetalDevice::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxBufferSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("metal", "storage buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundBuffers[slot] == buffer.id && m_boundOffsets[slot] == offset) return;
    m_boundBuffers[slot] = buffer.id;
    m_boundOffsets[slot] = offset;
    m_dirty = true;
}

void MetalDevice::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxUniformSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("metal", "uniform buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundUniforms[slot] == buffer.id && m_boundUniformOffsets[slot] == offset) return;
    m_boundUniforms[slot] = buffer.id;
    m_boundUniformOffsets[slot] = offset;
    m_dirty = true;
}

void MetalDevice::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxVertexBuffers) {
        logging::error("metal", "vertex buffer slot is out of range");
        return;
    }
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.usage != BufferUsage::Vertex) {
        logging::error("metal", "that buffer is not a vertex buffer");
        m_vertexSlots &= ~(1u << slot);
        return;
    }
    m_vertexBuffers[slot] = {buffer.id, offset};
    m_vertexSlots |= 1u << slot;
    m_dirty = true;
}

void MetalDevice::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.usage != BufferUsage::Index) {
        logging::error("metal", "that buffer is not an index buffer");
        m_indexBuffer = 0;
        return;
    }
    m_indexBuffer = buffer.id;
    m_indexType = type;
    m_indexOffset = offset;
}

void MetalDevice::resetBindings() {
    m_boundTextures.fill(0);
    m_boundSamplers.fill(0);
    m_boundBuffers.fill(0);
    m_boundOffsets.fill(0);
    m_boundUniforms.fill(0);
    m_boundUniformOffsets.fill(0);
    m_dirty = true;
}

bool MetalDevice::isTarget(uint32_t texture) const {
    return texture != 0 &&
           (texture == m_target || texture == m_depthTarget || texture == m_resolveTarget ||
            std::ranges::find(m_extraTargets, texture) != m_extraTargets.end());
}

void MetalDevice::flushBindings() {
    MTL::RenderCommandEncoder* encoder = m_encoder.get();
    for (uint32_t slot = 0; slot < kMaxTextureSlots; ++slot) {
        auto found = m_textures.find(m_boundTextures[slot]);
        if (found == m_textures.end() || isTarget(m_boundTextures[slot]) ||
            found->second.shape.samples != 1)
            found = m_textures.find(m_defaultTexture.id);
        MTL::Texture* texture = found->second.handle.get();
        encoder->setVertexTexture(texture, slot);
        encoder->setFragmentTexture(texture, slot);
    }
    for (uint32_t slot = 0; slot < kMaxSamplerSlots; ++slot) {
        auto found = m_samplers.find(m_boundSamplers[slot]);
        if (found == m_samplers.end()) found = m_samplers.find(m_defaultSampler.id);
        encoder->setVertexSamplerState(found->second.get(), slot);
        encoder->setFragmentSamplerState(found->second.get(), slot);
    }
    const auto bind = [&](uint32_t id, NS::UInteger offset, BufferUsage usage,
                          BufferHandle fallback, uint32_t index) {
        auto found = m_buffers.find(id);
        if (found == m_buffers.end() || found->second.usage != usage) {
            found = m_buffers.find(fallback.id);
            offset = 0;
        }
        encoder->setVertexBuffer(found->second.handle.get(), offset, index);
        encoder->setFragmentBuffer(found->second.handle.get(), offset, index);
    };
    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot)
        bind(m_boundBuffers[slot], m_boundOffsets[slot], BufferUsage::Storage, m_defaultBuffer,
             kStorageBufferBase + slot);
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot)
        bind(m_boundUniforms[slot], m_boundUniformOffsets[slot], BufferUsage::Uniform,
             m_defaultUniform, kUniformBufferBase + slot);
    for (uint32_t slot = 0; slot < kMaxVertexBuffers; ++slot) {
        const auto found = m_buffers.find(m_vertexBuffers[slot].buffer);
        if ((m_vertexSlots & (1u << slot)) && found != m_buffers.end())
            encoder->setVertexBuffer(found->second.handle.get(), m_vertexBuffers[slot].offset,
                                     kVertexBufferBase + slot);
    }
    encoder->setVertexBytes(m_constants.data(), m_constants.size(), kConstantBufferIndex);
    encoder->setFragmentBytes(m_constants.data(), m_constants.size(), kConstantBufferIndex);
    m_dirty = false;
}

bool MetalDevice::prepareDraw() {
    if (!m_encoder || !m_pipelineMatchesPass || m_emptyScissor) return false;
    const auto pipeline = m_pipelines.find(m_pipeline);
    if (pipeline == m_pipelines.end()) return false;
    if ((pipeline->second.vertexSlots & m_vertexSlots) != pipeline->second.vertexSlots) {
        logging::error("metal", "draw is missing a vertex buffer");
        return false;
    }
    if (m_dirty) flushBindings();
    return true;
}

void MetalDevice::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                       uint32_t firstInstance) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (vertexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    m_encoder->drawPrimitives(m_pipelines.at(m_pipeline).primitive, firstVertex, vertexCount,
                              instanceCount, firstInstance);
}

void MetalDevice::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                              int32_t vertexOffset, uint32_t firstInstance) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto indices = m_buffers.find(m_indexBuffer);
    if (indices == m_buffers.end()) {
        logging::error("metal", "indexed draw without an index buffer");
        return;
    }
    if (indexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    const bool small = m_indexType == IndexType::Uint16;
    const NS::UInteger offset =
        m_indexOffset + NS::UInteger{firstIndex} * (small ? sizeof(uint16_t) : sizeof(uint32_t));
    m_encoder->drawIndexedPrimitives(m_pipelines.at(m_pipeline).primitive, indexCount,
                                     small ? MTL::IndexTypeUInt16 : MTL::IndexTypeUInt32,
                                     indices->second.handle.get(), offset, instanceCount,
                                     vertexOffset, firstInstance);
}

} // namespace stratus::metal
