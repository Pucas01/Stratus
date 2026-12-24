#pragma once

#if defined(__MINGW32__)
#define WIDL_EXPLICIT_AGGREGATE_RETURNS
#endif

#include <d3d12.h>
#include <wrl/client.h>

#include <vector>

namespace stratus::d3d12 {

template <typename T> using ComPtr = Microsoft::WRL::ComPtr<T>;

class CpuDescriptors {
public:
    void init(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type);
    D3D12_CPU_DESCRIPTOR_HANDLE allocate();
    void free(D3D12_CPU_DESCRIPTOR_HANDLE handle);

private:
    ID3D12Device* m_device = nullptr;
    D3D12_DESCRIPTOR_HEAP_TYPE m_type{};
    std::vector<ComPtr<ID3D12DescriptorHeap>> m_heaps;
    std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> m_free;
};

struct DescriptorTable {
    D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
};

class GpuDescriptors {
public:
    void init(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, UINT pageSize);
    void reset();
    bool allocate(UINT count, DescriptorTable& table);
    ID3D12DescriptorHeap* heap() const;
    size_t page() const { return m_page; }
    D3D12_CPU_DESCRIPTOR_HANDLE offset(D3D12_CPU_DESCRIPTOR_HANDLE handle, UINT index) const;

private:
    bool addPage();

    ID3D12Device* m_device = nullptr;
    D3D12_DESCRIPTOR_HEAP_TYPE m_type{};
    UINT m_pageSize = 0;
    UINT m_increment = 0;
    UINT m_used = 0;
    size_t m_page = 0;
    std::vector<ComPtr<ID3D12DescriptorHeap>> m_pages;
};

} // namespace stratus::d3d12
