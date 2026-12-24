#include "d3d12/descriptors.h"

namespace stratus::d3d12 {
namespace {

constexpr UINT kCpuPageSize = 256;

ComPtr<ID3D12DescriptorHeap> createHeap(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type,
                                        UINT count, D3D12_DESCRIPTOR_HEAP_FLAGS flags) {
    const D3D12_DESCRIPTOR_HEAP_DESC desc{type, count, flags, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    if (FAILED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)))) return nullptr;
    return heap;
}

D3D12_CPU_DESCRIPTOR_HANDLE cpuStart(ID3D12DescriptorHeap* heap) {
#if defined(__MINGW32__)
    D3D12_CPU_DESCRIPTOR_HANDLE handle{};
    heap->GetCPUDescriptorHandleForHeapStart(&handle);
    return handle;
#else
    return heap->GetCPUDescriptorHandleForHeapStart();
#endif
}

D3D12_GPU_DESCRIPTOR_HANDLE gpuStart(ID3D12DescriptorHeap* heap) {
#if defined(__MINGW32__)
    D3D12_GPU_DESCRIPTOR_HANDLE handle{};
    heap->GetGPUDescriptorHandleForHeapStart(&handle);
    return handle;
#else
    return heap->GetGPUDescriptorHandleForHeapStart();
#endif
}

} // namespace

void CpuDescriptors::init(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    m_device = device;
    m_type = type;
}

D3D12_CPU_DESCRIPTOR_HANDLE CpuDescriptors::allocate() {
    if (m_free.empty()) {
        auto heap = createHeap(m_device, m_type, kCpuPageSize, D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
        if (!heap) return {};
        const UINT increment = m_device->GetDescriptorHandleIncrementSize(m_type);
        const D3D12_CPU_DESCRIPTOR_HANDLE start = cpuStart(heap.Get());
        for (UINT i = 0; i < kCpuPageSize; ++i)
            m_free.push_back({start.ptr + SIZE_T{i} * increment});
        m_heaps.push_back(std::move(heap));
    }
    const D3D12_CPU_DESCRIPTOR_HANDLE handle = m_free.back();
    m_free.pop_back();
    return handle;
}

void CpuDescriptors::free(D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    if (handle.ptr) m_free.push_back(handle);
}

void GpuDescriptors::init(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, UINT pageSize) {
    m_device = device;
    m_type = type;
    m_pageSize = pageSize;
    m_increment = device->GetDescriptorHandleIncrementSize(type);
}

void GpuDescriptors::reset() {
    m_page = 0;
    m_used = 0;
}

bool GpuDescriptors::addPage() {
    auto heap =
        createHeap(m_device, m_type, m_pageSize, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE);
    if (!heap) return false;
    m_pages.push_back(std::move(heap));
    return true;
}

bool GpuDescriptors::allocate(UINT count, DescriptorTable& table) {
    if (m_used + count > m_pageSize) {
        ++m_page;
        m_used = 0;
    }
    if (m_page >= m_pages.size() && !addPage()) return false;
    ID3D12DescriptorHeap* current = m_pages[m_page].Get();
    table.cpu = offset(cpuStart(current), m_used);
    table.gpu = {gpuStart(current).ptr + UINT64{m_used} * m_increment};
    m_used += count;
    return true;
}

ID3D12DescriptorHeap* GpuDescriptors::heap() const {
    return m_page < m_pages.size() ? m_pages[m_page].Get() : nullptr;
}

D3D12_CPU_DESCRIPTOR_HANDLE GpuDescriptors::offset(D3D12_CPU_DESCRIPTOR_HANDLE handle,
                                                   UINT index) const {
    return {handle.ptr + SIZE_T{index} * m_increment};
}

} // namespace stratus::d3d12
