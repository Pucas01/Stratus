#include "d3d12/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <cstring>

namespace stratus::d3d12 {

bool D3D12Device::record(uint32_t parts,
                         const std::function<void(CommandList&, uint32_t)>& draw) {
    std::vector<Recorder*> workers;
    {
        const std::lock_guard lock(m_mutex);
        if (!m_recording || m_inPass || m_splitting) {
            logging::error("d3d12", "parts are recorded during a frame, outside a render pass");
            return false;
        }
        for (uint32_t part = 0; part < parts; ++part) {
            if (m_workersUsed == m_workers.size()) {
                auto worker = std::make_unique<Recorder>(*this, false);
                if (!worker->createList()) return false;
                m_workers.push_back(std::move(worker));
            }
            if (!m_workers[m_workersUsed]->beginList()) return false;
            workers.push_back(m_workers[m_workersUsed++].get());
        }
        m_splitting = true;
    }
    m_pool.run(parts, [&](uint32_t part) { draw(*workers[part], part); });

    const std::lock_guard lock(m_mutex);
    m_splitting = false;
    std::vector<ID3D12CommandList*> lists;
    lists.reserve(parts);
    for (Recorder* worker : workers)
        if (ID3D12CommandList* list = worker->finishList()) lists.push_back(list);
    return splitSubmit(lists) && lists.size() == parts;
}

bool D3D12Device::splitSubmit(const std::vector<ID3D12CommandList*>& parts) {
    for (size_t i = 0; i < m_openGroups.size(); ++i)
        Recorder::emitPopGroup();
    if (!check(m_list->Close(), "Close")) return false;
    flushUploads(false);
    ID3D12CommandList* before[] = {m_list.Get()};
    m_queue->ExecuteCommandLists(1, before);
    if (!parts.empty())
        m_queue->ExecuteCommandLists(static_cast<UINT>(parts.size()), parts.data());
    ++m_epoch;
    if (!check(m_list->Reset(m_frames[m_frameIndex].allocator.Get(), nullptr), "Reset"))
        return false;
    for (const std::string& name : m_openGroups)
        Recorder::emitPushGroup(name.c_str());
    resetState();
    return true;
}

CommandList* D3D12Device::beginFrame() {
    const std::lock_guard lock(m_mutex);
    if (m_recording) {
        logging::error("d3d12", "a frame is already being recorded");
        return nullptr;
    }
    if (isLost() || (!m_headless && (m_width == 0 || m_height == 0))) return nullptr;

    Frame& frame = m_frames[m_frameIndex];
    waitFor(m_frameFence.Get(), frame.value);
    collectGarbage();

    if (!m_headless && (m_width != m_swapWidth || m_height != m_swapHeight)) {
        waitIdle();
        for (ComPtr<ID3D12Resource>& buffer : m_backBuffers)
            buffer.Reset();
        if (!check(m_swapchain->ResizeBuffers(kSwapBuffers, m_width, m_height, kWindowFormat,
                                              m_swapFlags),
                   "ResizeBuffers"))
            return nullptr;
        m_swapWidth = m_width;
        m_swapHeight = m_height;
        if (!acquireBackBuffers()) return nullptr;
    }

    if (!check(frame.allocator->Reset(), "Reset") ||
        !check(m_list->Reset(frame.allocator.Get(), nullptr), "Reset"))
        return nullptr;
    if (!m_headless) {
        m_backIndex = m_swapchain->GetCurrentBackBufferIndex();
        transition(m_list.Get(), m_backBuffers[m_backIndex].Get(), D3D12_RESOURCE_STATE_PRESENT,
                   D3D12_RESOURCE_STATE_RENDER_TARGET);
    }

    m_recording = true;
    ++m_epoch;
    m_workersUsed = 0;
    m_splitting = false;
    m_openGroups.clear();
    resetState();
    resetMemory();
    frame.staging.reset();
    beginTiming();
    return this;
}

bool D3D12Device::endFrame() {
    const std::lock_guard lock(m_mutex);
    if (!m_recording) return false;
    endRenderPass();
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    endTiming();
    if (!m_headless)
        transition(m_list.Get(), m_backBuffers[m_backIndex].Get(),
                   D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
    m_recording = false;
    flushUploads(false);
    bool ok = check(m_list->Close(), "Close");
    if (ok) {
        ID3D12CommandList* lists[] = {m_list.Get()};
        m_queue->ExecuteCommandLists(1, lists);
        if (!m_headless) {
            const UINT flags = !m_vsync && m_swapFlags ? DXGI_PRESENT_ALLOW_TEARING : 0;
            ok = check(m_swapchain->Present(m_vsync ? 1 : 0, flags), "Present");
        }
    }
    ok = check(m_queue->Signal(m_frameFence.Get(), ++m_frameValue), "Signal") && ok;
    m_frames[m_frameIndex].value = m_frameValue;
    m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
    reportMessages();
    return ok && !isLost();
}

bool D3D12Device::isStorageBound(uint32_t texture) const {
    return texture != 0 && std::ranges::find(m_boundStorage, texture) != m_boundStorage.end();
}

void D3D12Device::setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel) {
    const std::lock_guard lock(m_mutex);
    if (slot >= m_limits.storageTextureSlots) return;
    const Texture* found = m_textures.find(texture.id);
    if (texture && (!found || mipLevel >= found->uavs.size())) {
        logging::error("d3d12", "that texture has no storage level like this");
        texture = {};
    }
    m_boundStorage[slot] = texture.id;
    m_boundStorageLevels[slot] = texture ? mipLevel : 0;
}

bool D3D12Device::clearTexture(TextureHandle texture, Color value) {
    const std::lock_guard lock(m_mutex);
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found || found->uavs.empty()) {
        logging::error("d3d12", "a storage texture is cleared inside a frame, outside a pass");
        return false;
    }

    Memory& frame = m_memory[m_frameIndex];
    const Texture& target = *found;
    DescriptorTable table;
    if (!frame.views.allocate(static_cast<UINT>(target.uavs.size()), table)) return false;
    ID3D12DescriptorHeap* heaps[] = {frame.views.heap(), frame.samplers.heap()};
    m_list->SetDescriptorHeaps(heaps[1] ? 2 : 1, heaps);

    ID3D12Resource* resource = target.resource.Get();
    transition(m_list.Get(), resource, kSampled, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const UINT increment =
        m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const std::array<float, 4> floats{value.r, value.g, value.b, value.a};
    const std::array<UINT, 4> words{clearWord(value.r), 0, 0, 0};
    for (UINT level = 0; level < target.uavs.size(); ++level) {
        const D3D12_CPU_DESCRIPTOR_HANDLE cpu = frame.views.offset(table.cpu, level);
        const D3D12_GPU_DESCRIPTOR_HANDLE gpu{table.gpu.ptr + UINT64{level} * increment};
        m_device->CopyDescriptorsSimple(1, cpu, target.uavs[level],
                                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        if (target.shape.format == TextureFormat::R32Uint)
            m_list->ClearUnorderedAccessViewUint(gpu, target.uavs[level], resource, words.data(), 0,
                                                 nullptr);
        else
            m_list->ClearUnorderedAccessViewFloat(gpu, target.uavs[level], resource, floats.data(),
                                                  0, nullptr);
    }
    transition(m_list.Get(), resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSampled);
    markAllDirty();
    return true;
}

void D3D12Device::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    const std::lock_guard lock(m_mutex);
    const Pipeline* pipeline = m_pipelines.find(m_computePipeline);
    if (!m_recording || m_inPass || !pipeline) {
        logging::error("d3d12", "dispatch needs a compute pipeline, outside a render pass");
        return;
    }

    Memory& frame = m_memory[m_frameIndex];
    DescriptorTable textures;
    const uint32_t textureSlots = m_limits.textureSlots;
    if (!frame.views.allocate(textureSlots + m_limits.storageTextureSlots, textures)) return;
    copyTextures(textures);
    for (uint32_t slot = 0; slot < textureSlots; ++slot)
        if (isStorageBound(m_boundTextures[slot]))
            m_device->CopyDescriptorsSimple(1, frame.views.offset(textures.cpu, slot),
                                            m_textures.find(m_defaultTexture.id)->srv,
                                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    std::vector<ID3D12Resource*> written;
    for (uint32_t slot = 0; slot < m_limits.storageTextureSlots; ++slot) {
        const Texture* found = m_textures.find(m_boundStorage[slot]);
        const bool bound = found != nullptr;
        m_device->CopyDescriptorsSimple(1, frame.views.offset(textures.cpu, textureSlots + slot),
                                        bound ? found->uavs[m_boundStorageLevels[slot]]
                                              : m_nullStorage,
                                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        if (bound && std::ranges::find(written, found->resource.Get()) == written.end())
            written.push_back(found->resource.Get());
    }
    D3D12_GPU_DESCRIPTOR_HANDLE samplers{};
    if (!samplerTable(samplers)) return;
    const D3D12_GPU_DESCRIPTOR_HANDLE images{
        textures.gpu.ptr + UINT64{textureSlots} * m_device->GetDescriptorHandleIncrementSize(
                                                      D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)};

    ID3D12DescriptorHeap* heaps[] = {frame.views.heap(), frame.samplers.heap()};
    m_list->SetDescriptorHeaps(2, heaps);
    m_list->SetComputeRootSignature(m_computeSignature.Get());
    m_list->SetPipelineState(pipeline->state.Get());
    m_list->SetComputeRootDescriptorTable(kTextureTableRoot, textures.gpu);
    m_list->SetComputeRootDescriptorTable(kSamplerTableRoot, samplers);
    m_list->SetComputeRootDescriptorTable(kImageRoot, images);
    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot) {
        uint32_t offset = m_boundOffsets[slot];
        Buffer& buffer =
            boundBuffer(m_boundBuffers[slot], BufferUsage::Storage, m_defaultBuffer, offset);
        require(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        m_list->SetComputeRootUnorderedAccessView(kStorageRoot + slot, buffer.address + offset);
    }
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
        uint32_t offset = m_boundUniformOffsets[slot];
        const Buffer& buffer =
            boundBuffer(m_boundUniforms[slot], BufferUsage::Uniform, m_defaultUniform, offset);
        m_list->SetComputeRootConstantBufferView(kUniformRoot + slot, buffer.address + offset);
    }
    m_list->SetComputeRoot32BitConstants(kConstantRoot, static_cast<UINT>(m_constants.size()),
                                         m_constants.data(), 0);

    D3D12_RESOURCE_BARRIER ordering{};
    ordering.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    m_list->ResourceBarrier(1, &ordering);
    for (ID3D12Resource* resource : written)
        transition(m_list.Get(), resource, kSampled, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_list->Dispatch(groupsX, groupsY, groupsZ);
    for (ID3D12Resource* resource : written)
        transition(m_list.Get(), resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSampled);
    markAllDirty();
}

} // namespace stratus::d3d12
