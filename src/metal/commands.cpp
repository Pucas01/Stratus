#include "metal/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

namespace stratus::metal {
namespace {

template <typename Fn> void forEachBit(uint32_t mask, Fn&& fn) {
    while (mask) {
        fn(static_cast<uint32_t>(std::countr_zero(mask)));
        mask &= mask - 1;
    }
}

} // namespace

MTL::Texture* MetalDevice::acquireWindowTexture() {
    if (m_headless) return nullptr;
    if (!m_drawable) {
        if (m_layerDirty) {
            const CGSize size{static_cast<CGFloat>(m_width), static_cast<CGFloat>(m_height)};
            m_layer->setDrawableSize(size);
            m_layerDirty = false;
        }
        m_drawable = keep(m_layer->nextDrawable());
    }
    return m_drawable ? m_drawable->texture() : nullptr;
}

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

MTL::ComputeCommandEncoder* MetalDevice::ensureComputeEncoder(MTL::ComputePipelineState* pipeline) {
    endBlitPass();
    if (!m_computeEncoder) {
        m_computeEncoder = keep(m_commands->computeCommandEncoder());
        if (!check(m_computeEncoder.get(), nullptr, "computeCommandEncoder")) return nullptr;
        m_computePipelineHandle = nullptr;
        m_encodedComputeBuffers.fill(nullptr);
        m_dirtyCompute.markAll();
        m_dirtyStorageTextures = ~0u;
        m_dirtyScene = true;
    }
    if (m_computePipelineHandle != pipeline) {
        m_computeEncoder->setComputePipelineState(pipeline);
        m_computePipelineHandle = pipeline;
    }
    return m_computeEncoder.get();
}

void MetalDevice::endComputePass() {
    if (!m_computeEncoder) return;
    m_computeEncoder->endEncoding();
    m_computeEncoder.reset();
    m_computePipelineHandle = nullptr;
}

MTL::BlitCommandEncoder* MetalDevice::ensureBlitEncoder() {
    endComputePass();
    if (!m_blitEncoder) {
        m_blitEncoder = keep(m_commands->blitCommandEncoder());
        if (!check(m_blitEncoder.get(), nullptr, "blitCommandEncoder")) return nullptr;
    }
    return m_blitEncoder.get();
}

void MetalDevice::endBlitPass() {
    if (!m_blitEncoder) return;
    m_blitEncoder->endEncoding();
    m_blitEncoder.reset();
}

CommandList* MetalDevice::beginFrame() {
    NS::SharedPtr<MTL::CommandBuffer> previous;
    uint32_t frameIndex = 0;
    {
        const std::lock_guard lock(m_mutex);
        if (m_recording) {
            logging::error("metal", "a frame is already being recorded");
            return nullptr;
        }
        if (isLost() || (!m_headless && (m_width == 0 || m_height == 0))) return nullptr;
        frameIndex = m_frameIndex;
        previous = m_submitted[frameIndex];
    }
    const AutoreleasePool pool;
    if (previous) previous->waitUntilCompleted();
    resolveFrameTimers(frameIndex, previous.get());

    const std::lock_guard lock(m_mutex);
    if (!flushUploads(false)) return nullptr;
    m_commands = keep(m_queue->commandBuffer());
    if (!check(m_commands.get(), nullptr, "commandBuffer")) return nullptr;
    m_drawable.reset();
    m_recording = true;
    ++m_frameNumber;
    clearPipeline();
    m_computePipeline = 0;
    m_vertexSlots = 0;
    m_vertexBuffers.fill({});
    m_indexBuffer = {};
    m_constants = {};
    resetBindings();
    m_transient[m_frameIndex].reset();
    m_staging[m_frameIndex].reset();

    if (m_gpuTimings) {
        m_timerSpans[m_frameIndex].reset();
        if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
            m_device->sampleTimestamps(&m_frameCpuStart[m_frameIndex],
                                       &m_frameGpuStart[m_frameIndex]);
        }
        if (const auto query = m_timerSpans[m_frameIndex].open("frame")) sampleTimestamp(*query);
    }
    return this;
}

bool MetalDevice::endFrame() {
    const std::lock_guard lock(m_mutex);
    if (!m_recording) return false;
    const AutoreleasePool pool;
    endActiveEncoders();
    endRenderPass();
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    if (m_gpuTimings) {
        if (const auto query = m_timerSpans[m_frameIndex].close()) sampleTimestamp(*query);
    }
    if (m_drawable) m_commands->presentDrawable(m_drawable.get());
    watch(m_commands.get(), "frame");
    flushUploads(false);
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
    endActiveEncoders();

    PassLayout layout;
    std::array<MTL::Texture*, kMaxColorTargets> views{};
    uint32_t width = 0;
    uint32_t height = 0;
    m_target = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_resolveTarget = 0;

    Texture* found = m_textures.find(desc.target.id);
    if (!desc.extraTargets.empty()) {
        bool valid = desc.extraTargets.size() < kMaxColorTargets && found && found->renderTarget &&
                     !found->depth;
        for (size_t i = 0; valid && i < desc.extraTargets.size(); ++i) {
            const Texture* extra = m_textures.find(desc.extraTargets[i].id);
            valid = extra && extra->renderTarget && !extra->depth &&
                    extra->shape.width == found->shape.width &&
                    extra->shape.height == found->shape.height &&
                    extra->shape.samples == found->shape.samples &&
                    desc.extraTargets[i].id != desc.target.id;
            for (size_t j = 0; valid && j < i; ++j)
                valid = desc.extraTargets[j].id != desc.extraTargets[i].id;
        }
        if (!valid) {
            logging::error("metal", "color targets must be different render targets of one size");
            return;
        }
    }
    if (found && found->renderTarget && !found->depth) {
        m_target = desc.target.id;
        views[0] = found->handle.get();
        width = found->shape.width;
        height = found->shape.height;
        layout.window = false;
        layout.colors[0] = found->shape.format;
        layout.samples = found->shape.samples;
        for (const TextureHandle handle : desc.extraTargets) {
            const Texture* extra = m_textures.find(handle.id);
            m_extraTargets[layout.colorCount - 1] = handle.id;
            views[layout.colorCount] = extra->handle.get();
            layout.colors[layout.colorCount++] = extra->shape.format;
        }
    } else if (m_headless) {
        logging::error("metal", "a headless render pass needs a render target");
        return;
    } else {
        if (desc.target)
            logging::error("metal", "render pass target is not a render target, using the window");
        views[0] = acquireWindowTexture();
        if (!views[0]) return;
        width = static_cast<uint32_t>(views[0]->width());
        height = static_cast<uint32_t>(views[0]->height());
    }

    MTL::RenderPassDescriptor* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    for (uint32_t i = 0; i < layout.colorCount; ++i) {
        MTL::RenderPassColorAttachmentDescriptor* color = pass->colorAttachments()->object(i);
        color->setTexture(views[i]);
        const bool memoryless = views[i]->storageMode() == MTL::StorageModeMemoryless;
        color->setLoadAction(desc.clear   ? MTL::LoadActionClear
                             : memoryless ? MTL::LoadActionDontCare
                                          : MTL::LoadActionLoad);
        color->setStoreAction(memoryless ? MTL::StoreActionDontCare : MTL::StoreActionStore);
        color->setClearColor(MTL::ClearColor::Make(desc.clearColor.r, desc.clearColor.g,
                                                   desc.clearColor.b, desc.clearColor.a));
    }

    if (desc.resolveTarget)
        attachResolve(pass->colorAttachments()->object(0), desc.resolveTarget,
                      desc.discardMultisample);

    if (desc.depthStencil) {
        const Texture* depth = m_textures.find(desc.depthStencil.id);
        if (!depth || !depth->depth || depth->shape.width != width ||
            depth->shape.height != height) {
            logging::error("metal", "depth texture is missing or does not match the target size");
        } else if (depth->shape.samples != layout.samples) {
            logging::error("metal", "depth texture has other samples than the target");
        } else {
            const MTL::LoadAction load = desc.clearDepthStencil ? MTL::LoadActionClear
                                         : depth->memoryless    ? MTL::LoadActionDontCare
                                                                : MTL::LoadActionLoad;
            const MTL::StoreAction store = desc.discardDepthStencil || depth->memoryless
                                               ? MTL::StoreActionDontCare
                                               : MTL::StoreActionStore;
            MTL::RenderPassDepthAttachmentDescriptor* attachment = pass->depthAttachment();
            attachment->setTexture(depth->handle.get());
            attachment->setLoadAction(load);
            attachment->setStoreAction(store);
            attachment->setClearDepth(desc.clearDepth);
            if (depth->shape.format == TextureFormat::DepthStencil) {
                MTL::RenderPassStencilAttachmentDescriptor* stencil = pass->stencilAttachment();
                stencil->setTexture(depth->handle.get());
                stencil->setLoadAction(load);
                stencil->setStoreAction(store);
                stencil->setClearStencil(desc.clearStencil);
            }
            m_depthTarget = desc.depthStencil.id;
            layout.hasDepth = true;
            layout.depth = depth->shape.format;
        }
    }

    m_encoder = keep(m_commands->renderCommandEncoder(pass));
    if (!check(m_encoder.get(), nullptr, "renderCommandEncoder")) return;
    m_encoder->setFrontFacingWinding(MTL::WindingCounterClockwise);
    m_passLayout = layout;
    m_passWidth = width;
    m_passHeight = height;
    clearPipeline();
    m_emptyScissor = false;
    m_hasViewport = false;
    m_hasScissor = false;
    m_hasStencilReference = false;
    m_encodedVertexBuffers.fill(nullptr);
    m_encodedFragmentBuffers.fill(nullptr);
    m_dirtyVertex.markAll();
    m_dirtyFragment.markAll();
    m_dirtyVertexBuffers = ~0u;
}

void MetalDevice::attachResolve(MTL::RenderPassColorAttachmentDescriptor* color,
                                TextureHandle target, bool discardMultisample) {
    const Texture* source = m_textures.find(m_target);
    const Texture* found = m_textures.find(target.id);
    if (!source || !found || !found->renderTarget) {
        logging::error("metal", "samples are resolved from one render target into another");
        return;
    }
    if (!canResolve(source->shape, found->shape, "metal")) return;
    color->setResolveTexture(found->handle.get());
    color->setStoreAction(discardMultisample || source->memoryless
                              ? MTL::StoreActionMultisampleResolve
                              : MTL::StoreActionStoreAndMultisampleResolve);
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
    clearPipeline();
}

void MetalDevice::setViewport(const Viewport& viewport) {
    if (!m_encoder || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    if (m_hasViewport && m_viewport.x == viewport.x && m_viewport.y == viewport.y &&
        m_viewport.width == viewport.width && m_viewport.height == viewport.height &&
        m_viewport.minDepth == viewport.minDepth && m_viewport.maxDepth == viewport.maxDepth)
        return;
    m_viewport = viewport;
    m_hasViewport = true;
    m_encoder->setViewport(MTL::Viewport{viewport.x, viewport.y, viewport.width, viewport.height,
                                         viewport.minDepth, viewport.maxDepth});
}

void MetalDevice::setScissor(const Rect& scissor) {
    if (!m_encoder) return;
    const auto clamp = [](int64_t value, uint32_t limit) {
        return static_cast<NS::UInteger>(std::clamp<int64_t>(value, 0, limit));
    };
    const NS::UInteger left = clamp(scissor.x, m_passWidth);
    const NS::UInteger top = clamp(scissor.y, m_passHeight);
    const NS::UInteger right = clamp(int64_t{scissor.x} + scissor.width, m_passWidth);
    const NS::UInteger bottom = clamp(int64_t{scissor.y} + scissor.height, m_passHeight);
    m_emptyScissor = right == left || bottom == top;
    if (m_emptyScissor) return;
    const MTL::ScissorRect rect{left, top, right - left, bottom - top};
    if (m_hasScissor && m_scissor.x == rect.x && m_scissor.y == rect.y &&
        m_scissor.width == rect.width && m_scissor.height == rect.height)
        return;
    m_scissor = rect;
    m_hasScissor = true;
    m_encoder->setScissorRect(rect);
}

void MetalDevice::setStencilReference(uint8_t reference) {
    if (!m_encoder) return;
    if (m_hasStencilReference && m_stencilReference == reference) return;
    m_stencilReference = reference;
    m_hasStencilReference = true;
    m_encoder->setStencilReferenceValue(reference);
}

void MetalDevice::setPipeline(PipelineHandle pipeline) {
    if (pipeline.id == m_pipeline && m_activePipeline) return;
    const Pipeline* state = m_pipelines.find(pipeline.id);
    if (!state) return;
    if (state->compute) {
        m_computePipeline = pipeline.id;
        return;
    }
    if (!m_encoder) return;
    const Pipeline* previous = m_pipelineMatchesPass ? m_activePipeline : nullptr;
    m_pipeline = pipeline.id;
    m_activePipeline = state;
    m_pipelineMatchesPass = state->layout == m_passLayout;
    if (!m_pipelineMatchesPass) {
        logging::error("metal", "pipeline attachments do not match the render pass");
        return;
    }
    m_encoder->setRenderPipelineState(state->state.get());
    if (!previous || previous->depthStencil.get() != state->depthStencil.get())
        m_encoder->setDepthStencilState(state->depthStencil.get());
    if (!previous || previous->cull != state->cull) m_encoder->setCullMode(state->cull);
    if (!previous || previous->fill != state->fill) m_encoder->setTriangleFillMode(state->fill);
    if (!previous || previous->depthClip != state->depthClip)
        m_encoder->setDepthClipMode(state->depthClip);
    if (!previous || previous->depthBias != state->depthBias ||
        previous->slopeBias != state->slopeBias)
        m_encoder->setDepthBias(state->depthBias, state->slopeBias, 0.0f);
}

void MetalDevice::setConstants(std::span<const std::byte> data) {
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    std::memcpy(m_constants.data(), data.data(), data.size());
    m_dirtyVertex.boundConstantBytes = 0;
    m_dirtyFragment.boundConstantBytes = 0;
    m_dirtyCompute.boundConstantBytes = 0;
}

void MetalDevice::setTexture(uint32_t slot, TextureHandle texture) {
    if (slot >= m_limits.textureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    markDirty(&DirtyMask::textures, 1u << slot);
}

void MetalDevice::setSampler(uint32_t slot, SamplerHandle sampler) {
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    markDirty(&DirtyMask::samplers, 1u << slot);
}

void MetalDevice::setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel) {
    if (slot >= m_limits.storageTextureSlots) return;
    if (!texture) {
        if (m_boundStorageTextures[slot].texture != 0) {
            m_boundStorageTextures[slot] = {0, 0};
            m_dirtyStorageTextures |= 1u << slot;
        }
        return;
    }
    const Texture* found = m_textures.find(texture.id);
    if (!found || !found->storage || mipLevel >= found->shape.levels) {
        logging::error("metal", "that texture cannot be bound as a storage texture");
        return;
    }
    if (m_boundStorageTextures[slot].texture == texture.id &&
        m_boundStorageTextures[slot].mipLevel == mipLevel)
        return;
    m_boundStorageTextures[slot] = {texture.id, mipLevel};
    m_dirtyStorageTextures |= 1u << slot;
}

bool MetalDevice::setBufferSlot(uint32_t slot, uint32_t alignment, BufferUsage usage,
                                BufferHandle buffer, uint32_t offset,
                                std::span<BufferBinding> bindings, const char* kind) {
    if (slot >= bindings.size()) return false;
    const Buffer* found = m_buffers.find(buffer.id);
    if (offset % alignment != 0 || (found && offset >= found->size)) {
        logging::error("metal", "%s buffer offset is out of range or not aligned", kind);
        return false;
    }
    MTL::Buffer* handle = (found && found->usage == usage) ? found->handle.get() : nullptr;
    if (bindings[slot].id == buffer.id && bindings[slot].offset == offset &&
        bindings[slot].handle == handle)
        return false;
    bindings[slot] = {buffer.id, offset, handle};
    return true;
}

void MetalDevice::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (!setBufferSlot(slot, kStorageOffsetAlignment, BufferUsage::Storage, buffer, offset,
                       m_boundBuffers, "storage"))
        return;
    markDirty(&DirtyMask::storageBuffers, 1u << slot);
}

void MetalDevice::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (!setBufferSlot(slot, kUniformOffsetAlignment, BufferUsage::Uniform, buffer, offset,
                       m_boundUniforms, "uniform"))
        return;
    markDirty(&DirtyMask::uniformBuffers, 1u << slot);
}

void MetalDevice::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxVertexBuffers) {
        logging::error("metal", "vertex buffer slot is out of range");
        return;
    }
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->usage != BufferUsage::Vertex) {
        logging::error("metal", "that buffer is not a vertex buffer");
        m_vertexSlots &= ~(1u << slot);
        m_vertexBuffers[slot] = {};
        return;
    }
    if ((m_vertexSlots & (1u << slot)) && m_vertexBuffers[slot].id == buffer.id &&
        m_vertexBuffers[slot].offset == offset)
        return;
    m_vertexBuffers[slot] = {buffer.id, offset, found->handle.get()};
    m_vertexSlots |= 1u << slot;
    m_dirtyVertexBuffers |= 1u << slot;
}

void MetalDevice::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->usage != BufferUsage::Index) {
        logging::error("metal", "that buffer is not an index buffer");
        m_indexBuffer = {};
        return;
    }
    m_indexBuffer = {buffer.id, offset, found->handle.get()};
    m_indexType = type;
}

void MetalDevice::resetBindings() {
    m_boundTextures.fill(0);
    m_boundSamplers.fill(0);
    m_boundBuffers.fill({});
    m_boundUniforms.fill({});
    m_boundStorageTextures.fill({});
    m_boundScene = 0;
    m_dirtyVertex.markAll();
    m_dirtyFragment.markAll();
    m_dirtyCompute.markAll();
    m_dirtyVertexBuffers = ~0u;
    m_dirtyStorageTextures = ~0u;
    m_dirtyScene = true;
}

bool MetalDevice::isTarget(uint32_t texture) const {
    return texture != 0 &&
           (texture == m_target || texture == m_depthTarget || texture == m_resolveTarget ||
            std::ranges::find(m_extraTargets, texture) != m_extraTargets.end());
}

MTL::Texture* MetalDevice::resolveTextureBinding(uint32_t slot, bool checkTargets) const {
    const uint32_t id = m_boundTextures[slot];
    if (id == 0 || (checkTargets && isTarget(id))) return m_defaultTextureHandle;
    const Texture* found = m_textures.find(id);
    return (found && !found->memoryless && found->shape.samples == 1) ? found->handle.get()
                                                                      : m_defaultTextureHandle;
}

MTL::SamplerState* MetalDevice::resolveSamplerBinding(uint32_t slot) const {
    const NS::SharedPtr<MTL::SamplerState>* found = m_samplers.find(m_boundSamplers[slot]);
    return found ? found->get() : m_defaultSamplerHandle;
}

template <typename SetTexture, typename SetSampler, typename SetBuffer, typename SetBytes>
void MetalDevice::bindResources(const ResourceMask& mask, bool checkTargets,
                                SetTexture&& setTexture, SetSampler&& setSampler,
                                SetBuffer&& setBuffer, SetBytes&& setBytes) {
    forEachBit(mask.textures,
               [&](uint32_t slot) { setTexture(resolveTextureBinding(slot, checkTargets), slot); });
    forEachBit(mask.samplers,
               [&](uint32_t slot) { setSampler(resolveSamplerBinding(slot), slot); });
    forEachBit(mask.storageBuffers, [&](uint32_t slot) {
        const BufferBinding& binding = m_boundBuffers[slot];
        setBuffer(binding.handle ? binding.handle : m_defaultBufferHandle,
                  binding.handle ? binding.offset : 0, kStorageBufferBase + slot);
    });
    forEachBit(mask.uniformBuffers, [&](uint32_t slot) {
        const BufferBinding& binding = m_boundUniforms[slot];
        setBuffer(binding.handle ? binding.handle : m_defaultUniformHandle,
                  binding.handle ? binding.offset : 0, kUniformBufferBase + slot);
    });
    if (mask.constantBytes) setBytes(m_constants.data(), mask.constantBytes, kConstantBufferIndex);
}

void MetalDevice::flushBindings(const Pipeline& pipeline) {
    if (!m_dirtyVertex.anyFor(pipeline.vertexMask) &&
        !m_dirtyFragment.anyFor(pipeline.fragmentMask) &&
        (m_dirtyVertexBuffers & pipeline.vertexSlots) == 0)
        return;

    MTL::RenderCommandEncoder* encoder = m_encoder.get();
    const auto bindVertexBuffer = [&](MTL::Buffer* buffer, NS::UInteger offset, uint32_t index) {
        if (std::exchange(m_encodedVertexBuffers[index], buffer) == buffer)
            encoder->setVertexBufferOffset(offset, index);
        else
            encoder->setVertexBuffer(buffer, offset, index);
    };

    if (m_dirtyVertex.anyFor(pipeline.vertexMask)) {
        bindResources(
            m_dirtyVertex.take(pipeline.vertexMask), true,
            [&](MTL::Texture* texture, uint32_t slot) { encoder->setVertexTexture(texture, slot); },
            [&](MTL::SamplerState* sampler, uint32_t slot) {
                encoder->setVertexSamplerState(sampler, slot);
            },
            bindVertexBuffer,
            [&](const void* bytes, size_t size, uint32_t index) {
                encoder->setVertexBytes(bytes, size, index);
            });
    }

    forEachBit(m_dirtyVertexBuffers & pipeline.vertexSlots, [&](uint32_t slot) {
        const BufferBinding& binding = m_vertexBuffers[slot];
        if ((m_vertexSlots & (1u << slot)) && binding.handle)
            bindVertexBuffer(binding.handle, binding.offset, kVertexBufferBase + slot);
    });
    m_dirtyVertexBuffers &= ~pipeline.vertexSlots;

    if (m_dirtyFragment.anyFor(pipeline.fragmentMask)) {
        bindResources(
            m_dirtyFragment.take(pipeline.fragmentMask), true,
            [&](MTL::Texture* texture, uint32_t slot) {
                encoder->setFragmentTexture(texture, slot);
            },
            [&](MTL::SamplerState* sampler, uint32_t slot) {
                encoder->setFragmentSamplerState(sampler, slot);
            },
            [&](MTL::Buffer* buffer, NS::UInteger offset, uint32_t index) {
                if (std::exchange(m_encodedFragmentBuffers[index], buffer) == buffer)
                    encoder->setFragmentBufferOffset(offset, index);
                else
                    encoder->setFragmentBuffer(buffer, offset, index);
            },
            [&](const void* bytes, size_t size, uint32_t index) {
                encoder->setFragmentBytes(bytes, size, index);
            });
    }
}

bool MetalDevice::prepareDraw() {
    if (!m_encoder || !m_pipelineMatchesPass || m_emptyScissor || !m_activePipeline) return false;
    const Pipeline& pipeline = *m_activePipeline;
    if ((pipeline.vertexSlots & m_vertexSlots) != pipeline.vertexSlots) {
        logging::error("metal", "draw is missing a vertex buffer");
        return false;
    }
    flushBindings(pipeline);
    return true;
}

void MetalDevice::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                       uint32_t firstInstance) {
    if (vertexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    m_encoder->drawPrimitives(m_activePipeline->primitive, firstVertex, vertexCount, instanceCount,
                              firstInstance);
}

void MetalDevice::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                              int32_t vertexOffset, uint32_t firstInstance) {
    if (!m_indexBuffer.handle) {
        logging::error("metal", "indexed draw without an index buffer");
        return;
    }
    if (indexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    const bool small = m_indexType == IndexType::Uint16;
    const NS::UInteger offset =
        m_indexBuffer.offset +
        NS::UInteger{firstIndex} * (small ? sizeof(uint16_t) : sizeof(uint32_t));
    m_encoder->drawIndexedPrimitives(m_activePipeline->primitive, indexCount,
                                     small ? MTL::IndexTypeUInt16 : MTL::IndexTypeUInt32,
                                     m_indexBuffer.handle, offset, instanceCount, vertexOffset,
                                     firstInstance);
}

void MetalDevice::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    const Pipeline* found = m_pipelines.find(m_computePipeline);
    if (!m_recording || m_encoder || !found) {
        logging::error("metal", "dispatch needs a compute pipeline outside a render pass");
        return;
    }
    if (groupsX == 0 || groupsY == 0 || groupsZ == 0) return;

    const Pipeline& pipeline = *found;
    const ResourceMask& used = pipeline.computeMask;

    bool hazard = false;
    forEachBit(used.storageTextures, [&](uint32_t storageSlot) {
        const uint32_t storageId = m_boundStorageTextures[storageSlot].texture;
        if (storageId == 0) return;
        forEachBit(used.textures, [&](uint32_t textureSlot) {
            if (m_boundTextures[textureSlot] == storageId) hazard = true;
        });
    });
    if (hazard) {
        logging::error("metal", "a texture cannot be both sampled and storage in one dispatch");
        return;
    }

    MTL::ComputeCommandEncoder* encoder = ensureComputeEncoder(pipeline.computeState.get());
    if (!encoder) return;

    if (m_dirtyCompute.anyFor(used)) {
        bindResources(
            m_dirtyCompute.take(used), false,
            [&](MTL::Texture* texture, uint32_t slot) { encoder->setTexture(texture, slot); },
            [&](MTL::SamplerState* sampler, uint32_t slot) {
                encoder->setSamplerState(sampler, slot);
            },
            [&](MTL::Buffer* buffer, NS::UInteger offset, uint32_t index) {
                if (std::exchange(m_encodedComputeBuffers[index], buffer) == buffer)
                    encoder->setBufferOffset(offset, index);
                else
                    encoder->setBuffer(buffer, offset, index);
            },
            [&](const void* bytes, size_t size, uint32_t index) {
                encoder->setBytes(bytes, size, index);
            });
    }

    forEachBit(m_dirtyStorageTextures & used.storageTextures, [&](uint32_t slot) {
        const StorageBinding binding = m_boundStorageTextures[slot];
        MTL::Texture* view = m_defaultStorageTextureHandle;
        if (const Texture* found = m_textures.find(binding.texture)) {
            if (found->storage && binding.mipLevel < found->mipViews.size())
                view = found->mipViews[binding.mipLevel].get();
        }
        encoder->setTexture(view, kStorageTextureBase + slot);
    });
    m_dirtyStorageTextures &= ~used.storageTextures;

    if (m_dirtyScene && used.accelerationStructure) {
        if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
            MTL::AccelerationStructure* top = m_emptyScene.get();
            MTL::AccelerationStructure* bottom = nullptr;
            if (const Scene* found = m_scenes.find(m_boundScene)) {
                if (found->builtFrame == m_frameNumber && found->top && found->bottom) {
                    top = found->top.get();
                    bottom = found->bottom.get();
                }
            }
            if (top) encoder->setAccelerationStructure(top, kAccelerationStructureIndex);
            if (bottom) encoder->useResource(bottom, MTL::ResourceUsageRead);
        }
        m_dirtyScene = false;
    }

    encoder->dispatchThreadgroups(MTL::Size::Make(groupsX, groupsY, groupsZ),
                                  pipeline.threadgroupSize);
}

} // namespace stratus::metal
