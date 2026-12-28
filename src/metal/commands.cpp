#include "metal/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

namespace stratus::metal {
namespace {

constexpr uint32_t kMaxPartBuffers = 32;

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

bool MetalDevice::record(uint32_t parts,
                         const std::function<void(CommandList&, uint32_t)>& draw) {
    std::vector<Recorder*> workers;
    const AutoreleasePool pool;
    {
        const std::lock_guard lock(m_mutex);
        if (!m_recording || m_encoder || m_splitting) {
            logging::error("metal", "parts are recorded during a frame, outside a render pass");
            return false;
        }
        const uint32_t buffers = std::min(parts, kMaxPartBuffers);
        for (uint32_t i = 0; i < buffers; ++i) {
            if (m_workersUsed == m_workers.size())
                m_workers.push_back(std::make_unique<Recorder>(*this, false));
            if (!m_workers[m_workersUsed]->beginBuffer()) return false;
            workers.push_back(m_workers[m_workersUsed++].get());
        }
        m_splitting = true;
    }
    const auto count = static_cast<uint32_t>(workers.size());
    m_pool.run(count, [&](uint32_t index) {
        const AutoreleasePool threadPool;
        Recorder& worker = *workers[index];
        const auto first = static_cast<uint32_t>(uint64_t{parts} * index / count);
        const auto last = static_cast<uint32_t>(uint64_t{parts} * (index + 1) / count);
        for (uint32_t part = first; part < last; ++part) {
            if (part != first) worker.resetState();
            draw(worker, part);
            worker.endPart();
        }
    });

    const std::lock_guard lock(m_mutex);
    m_splitting = false;
    std::vector<NS::SharedPtr<MTL::CommandBuffer>> buffers;
    buffers.reserve(count);
    for (Recorder* worker : workers)
        buffers.push_back(worker->takeBuffer());
    return splitSubmit(buffers);
}

bool MetalDevice::splitSubmit(std::span<const NS::SharedPtr<MTL::CommandBuffer>> parts) {
    endActiveEncoders();
    for (size_t i = 0; i < m_openGroups.size(); ++i)
        Recorder::emitPopGroup();
    flushUploads(false);
    watch(m_commands.get(), "frame");
    m_commands->commit();
    if (!m_firstSubmitted[m_frameIndex]) m_firstSubmitted[m_frameIndex] = m_commands;
    for (const NS::SharedPtr<MTL::CommandBuffer>& part : parts) {
        watch(part.get(), "frame part");
        part->commit();
    }
    m_commands = keep(m_queue->commandBuffer());
    if (!check(m_commands.get(), nullptr, "commandBuffer")) return false;
    for (const std::string& name : m_openGroups)
        Recorder::emitPushGroup(name.c_str());
    resetState();
    return true;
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
    m_workersUsed = 0;
    m_splitting = false;
    m_openGroups.clear();
    m_firstSubmitted[m_frameIndex].reset();
    resetState();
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
