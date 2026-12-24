#include "d3d12/device.h"

#include <cstring>
#include <string>

namespace stratus::d3d12 {
namespace {

constexpr UINT kAnsiEvent = 1;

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
        setName(m_buffers.at(handle.id).resource.Get(), desc.name);
    }
    return handle;
}

TextureHandle D3D12Device::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        setName(m_textures.at(handle.id).resource.Get(), desc.name);
    }
    return handle;
}

PipelineHandle D3D12Device::createPipeline(const PipelineDesc& desc) {
    const PipelineHandle handle = makePipeline(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        setName(m_pipelines.at(handle.id).state.Get(), desc.name);
    }
    return handle;
}

void D3D12Device::emitPushGroup(const char* name) {
    m_list->BeginEvent(kAnsiEvent, name, static_cast<UINT>(std::strlen(name) + 1));
}

void D3D12Device::emitPopGroup() {
    m_list->EndEvent();
}

void D3D12Device::pushGroup(const char* name) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || !name) return;
    m_groups.open(m_inPass);
    emitPushGroup(name);
}

void D3D12Device::popGroup() {
    const std::lock_guard lock(m_mutex);
    if (m_recording && m_groups.close(m_inPass, "d3d12")) emitPopGroup();
}

} // namespace stratus::d3d12
