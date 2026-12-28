#include "metal/device.h"
#include "texture_format.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace stratus::metal {

BufferHandle MetalDevice::createBuffer(const BufferDesc& desc) {
    const BufferHandle handle = makeBuffer(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        const AutoreleasePool pool;
        m_buffers.find(handle.id)->handle->setLabel(metalString(desc.name));
    }
    return handle;
}

TextureHandle MetalDevice::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        const AutoreleasePool pool;
        m_textures.find(handle.id)->handle->setLabel(metalString(desc.name));
    }
    return handle;
}

void MetalDevice::sampleTimestamp(uint32_t queryIndex) {
    if (!m_counterBuffers[m_frameIndex] || queryIndex >= kTimerQueries) return;
    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        MTL::CounterSampleBuffer* buffer = m_counterBuffers[m_frameIndex].get();
        if (m_encoder) {
            if (m_supportsDrawTimers) m_encoder->sampleCountersInBuffer(buffer, queryIndex, true);
            return;
        }
        if (m_supportsStageTimers && m_commands) {
            endActiveEncoders();
            MTL::BlitPassDescriptor* pass = MTL::BlitPassDescriptor::blitPassDescriptor();
            MTL::BlitPassSampleBufferAttachmentDescriptor* attachment =
                pass->sampleBufferAttachments()->object(0);
            attachment->setSampleBuffer(buffer);
            attachment->setStartOfEncoderSampleIndex(queryIndex);
            attachment->setEndOfEncoderSampleIndex(MTL::CounterDontSample);
            if (MTL::BlitCommandEncoder* blit = m_commands->blitCommandEncoder(pass))
                blit->endEncoding();
        }
    }
}

void MetalDevice::resolveFrameTimers(uint32_t frameIndex, MTL::CommandBuffer* previous) {
    if (!m_gpuTimings || !previous || previous->status() != MTL::CommandBufferStatusCompleted)
        return;

    const double start = previous->GPUStartTime();
    const double end = previous->GPUEndTime();
    if (!(start > 0 && end > start)) return;
    const double frameMilliseconds = (end - start) * 1e3;
    const TimerSpans& spans = m_timerSpans[frameIndex];
    const uint32_t count = spans.queries();
    if (!m_counterBuffers[frameIndex] || count <= 2 || count > kTimerQueries) {
        const std::lock_guard lock(m_mutex);
        m_timings = {{"frame", 0, frameMilliseconds}};
        return;
    }

    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        MTL::Timestamp cpuEnd = 0;
        MTL::Timestamp gpuEnd = 0;
        m_device->sampleTimestamps(&cpuEnd, &gpuEnd);
        const uint64_t cpuDelta = cpuEnd > m_frameCpuStart[frameIndex]
                                      ? cpuEnd - m_frameCpuStart[frameIndex]
                                      : 0;
        const uint64_t gpuDelta = gpuEnd > m_frameGpuStart[frameIndex]
                                      ? gpuEnd - m_frameGpuStart[frameIndex]
                                      : 0;
        const double millisecondsPerTick =
            gpuDelta > 0 ? (static_cast<double>(cpuDelta) * 1e-6) / static_cast<double>(gpuDelta)
                         : 0.0;

        NS::Data* data =
            m_counterBuffers[frameIndex]->resolveCounterRange(NS::Range::Make(0, count));
        if (data && data->length() >= count * sizeof(uint64_t) && millisecondsPerTick > 0.0) {
            std::array<uint64_t, kTimerQueries> ticks{};
            std::memcpy(ticks.data(), data->mutableBytes(), count * sizeof(uint64_t));
            for (uint32_t i = 0; i < count; ++i)
                if (ticks[i] == MTL::CounterErrorValue) ticks[i] = 0;
            std::vector<GpuTiming> resolved =
                spans.read(std::span<const uint64_t>(ticks.data(), count), millisecondsPerTick);
            if (!resolved.empty() && resolved[0].name == "frame") {
                double maxChild = 0.0;
                for (size_t i = 1; i < resolved.size(); ++i)
                    maxChild = std::max(maxChild, resolved[i].milliseconds);
                resolved[0].milliseconds =
                    std::max({resolved[0].milliseconds, frameMilliseconds, maxChild});
            }
            const std::lock_guard lock(m_mutex);
            m_timings = std::move(resolved);
            return;
        }
    }

    const std::lock_guard lock(m_mutex);
    m_timings = {{"frame", 0, frameMilliseconds}};
}

void MetalDevice::emitPushGroup(const char* name) {
    const AutoreleasePool pool;
    if (m_encoder) {
        m_encoder->pushDebugGroup(metalString(name));
    } else {
        endActiveEncoders();
        m_commands->pushDebugGroup(metalString(name));
    }
    if (m_gpuTimings) {
        TimerSpans& spans = m_timerSpans[m_frameIndex];
        if (!canSample())
            spans.skip();
        else if (const auto query = spans.open(name))
            sampleTimestamp(*query);
    }
}

void MetalDevice::emitPopGroup() {
    if (m_gpuTimings) {
        if (const auto query = m_timerSpans[m_frameIndex].close()) sampleTimestamp(*query);
    }
    if (m_encoder) {
        m_encoder->popDebugGroup();
    } else {
        endActiveEncoders();
        m_commands->popDebugGroup();
    }
}

void MetalDevice::pushGroup(const char* name) {
    if (!m_recording || !name) return;
    m_groups.open(static_cast<bool>(m_encoder));
    emitPushGroup(name);
}

void MetalDevice::popGroup() {
    if (m_recording && m_groups.close(static_cast<bool>(m_encoder), "metal")) emitPopGroup();
}

MemoryStats MetalDevice::memoryStats() {
    const std::lock_guard lock(m_mutex);
    MemoryStats stats;
    m_buffers.forEach([&](const Buffer& buffer) { stats.bufferBytes += buffer.size; });
    m_textures.forEach([&](const Texture& texture) {
        if (!texture.memoryless)
            stats.textureBytes +=
                textureDataBytes(texture.shape, texture.shape.levels) * texture.shape.samples;
    });
    stats.usedBytes = m_device->currentAllocatedSize();
#if TARGET_OS_OSX
    stats.budgetBytes = m_device->recommendedMaxWorkingSetSize();
#endif
    return stats;
}

std::vector<GpuTiming> MetalDevice::timings() {
    const std::lock_guard lock(m_mutex);
    return m_timings;
}

} // namespace stratus::metal
