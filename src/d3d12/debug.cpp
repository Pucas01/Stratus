#include "d3d12/device.h"
#include "texture_format.h"

#include <cstring>
#include <string>

namespace stratus::d3d12 {
namespace {

void setName(ID3D12Object* object, const char* name) {
    const int length = MultiByteToWideChar(CP_UTF8, 0, name, -1, nullptr, 0);
    if (!object || length <= 0) return;
    std::wstring wide(static_cast<size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, name, -1, wide.data(), length);
    object->SetName(wide.c_str());
}

} // namespace

BufferHandle D3D12Device::createBuffer(const BufferDesc& desc) {
    const BufferHandle handle = makeBuffer(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        if (const Buffer* buffer = m_buffers.find(handle.id))
            setName(buffer->resource.Get(), desc.name);
    }
    return handle;
}

TextureHandle D3D12Device::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        if (const Texture* texture = m_textures.find(handle.id))
            setName(texture->resource.Get(), desc.name);
    }
    return handle;
}

PipelineHandle D3D12Device::createPipeline(const PipelineDesc& desc) {
    const PipelineHandle handle = makePipeline(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        if (const Pipeline* pipeline = m_pipelines.find(handle.id))
            setName(pipeline->state.Get(), desc.name);
    }
    return handle;
}

PipelineHandle D3D12Device::createComputePipeline(const ComputePipelineDesc& desc) {
    const PipelineHandle handle = makeComputePipeline(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        if (const Pipeline* pipeline = m_pipelines.find(handle.id))
            setName(pipeline->state.Get(), desc.name);
    }
    return handle;
}

void D3D12Device::writeTimestamp(std::optional<uint32_t> query) {
    if (query && m_queryHeaps[m_frameIndex])
        m_list->EndQuery(m_queryHeaps[m_frameIndex].Get(), D3D12_QUERY_TYPE_TIMESTAMP, *query);
}

bool D3D12Device::createTimers() {
    if (!m_gpuTimings) return true;
    UINT64 frequency = 0;
    if (FAILED(m_queue->GetTimestampFrequency(&frequency)) || frequency == 0) {
        logging::info("d3d12", "this adapter cannot time the GPU");
        return true;
    }
    m_millisecondsPerTick = 1e3 / static_cast<double>(frequency);
    D3D12_QUERY_HEAP_DESC info{};
    info.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    info.Count = kTimerQueries;
    for (uint32_t frame = 0; frame < kFramesInFlight; ++frame) {
        if (!check(m_device->CreateQueryHeap(&info, IID_PPV_ARGS(&m_queryHeaps[frame])),
                   "CreateQueryHeap"))
            return false;
        m_queryResults[frame] = allocate(D3D12_HEAP_TYPE_READBACK, kTimerQueries * sizeof(uint64_t),
                                         D3D12_RESOURCE_STATE_COPY_DEST);
        if (!m_queryResults[frame]) return false;
    }
    return true;
}

void D3D12Device::beginTiming() {
    if (!m_queryHeaps[m_frameIndex]) return;
    TimerSpans& spans = m_spans[m_frameIndex];
    const uint32_t count = spans.queries();
    const D3D12_RANGE range{0, count * sizeof(uint64_t)};
    void* mapped = nullptr;
    if (count && SUCCEEDED(m_queryResults[m_frameIndex]->Map(0, &range, &mapped))) {
        m_timings =
            spans.read({static_cast<const uint64_t*>(mapped), count}, m_millisecondsPerTick);
        const D3D12_RANGE none{0, 0};
        m_queryResults[m_frameIndex]->Unmap(0, &none);
    }
    spans.reset();
    writeTimestamp(spans.open("frame"));
}

void D3D12Device::endTiming() {
    if (!m_queryHeaps[m_frameIndex]) return;
    writeTimestamp(m_spans[m_frameIndex].close());
    m_list->ResolveQueryData(m_queryHeaps[m_frameIndex].Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                             m_spans[m_frameIndex].queries(), m_queryResults[m_frameIndex].Get(),
                             0);
}

void D3D12Device::emitPushGroup(const char* name) {
    writeTimestamp(m_spans[m_frameIndex].open(name));
    Recorder::emitPushGroup(name);
}

void D3D12Device::emitPopGroup() {
    writeTimestamp(m_spans[m_frameIndex].close());
    Recorder::emitPopGroup();
}

void D3D12Device::pushGroup(const char* name) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || !name) return;
    m_groups.open(m_inPass);
    if (!m_inPass) m_openGroups.emplace_back(name);
    emitPushGroup(name);
}

void D3D12Device::popGroup() {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || !m_groups.close(m_inPass, "d3d12")) return;
    if (!m_inPass && !m_openGroups.empty()) m_openGroups.pop_back();
    emitPopGroup();
}

MemoryStats D3D12Device::memoryStats() {
    const std::lock_guard lock(m_mutex);
    MemoryStats stats;
    m_buffers.forEach([&](const Buffer& buffer) { stats.bufferBytes += buffer.size; });
    m_textures.forEach([&](const Texture& texture) {
        stats.textureBytes +=
            textureDataBytes(texture.shape, texture.shape.levels) * texture.shape.samples;
    });
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (m_adapter &&
        SUCCEEDED(m_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        stats.usedBytes = info.CurrentUsage;
        stats.budgetBytes = info.Budget;
    }
    return stats;
}

std::vector<GpuTiming> D3D12Device::timings() {
    const std::lock_guard lock(m_mutex);
    return m_timings;
}

} // namespace stratus::d3d12
