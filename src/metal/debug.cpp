#include "metal/device.h"

namespace stratus::metal {
namespace {

NS::String* label(const char* text) {
    return NS::String::string(text, NS::UTF8StringEncoding);
}

} // namespace

BufferHandle MetalDevice::createBuffer(const BufferDesc& desc) {
    const BufferHandle handle = makeBuffer(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        const AutoreleasePool pool;
        m_buffers.at(handle.id).handle->setLabel(label(desc.name));
    }
    return handle;
}

TextureHandle MetalDevice::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        const AutoreleasePool pool;
        m_textures.at(handle.id).handle->setLabel(label(desc.name));
    }
    return handle;
}

PipelineHandle MetalDevice::createPipeline(const PipelineDesc& desc) {
    return makePipeline(desc);
}

void MetalDevice::emitPushGroup(const char* name) {
    const AutoreleasePool pool;
    if (m_encoder)
        m_encoder->pushDebugGroup(label(name));
    else
        m_commands->pushDebugGroup(label(name));
}

void MetalDevice::emitPopGroup() {
    if (m_encoder)
        m_encoder->popDebugGroup();
    else
        m_commands->popDebugGroup();
}

void MetalDevice::pushGroup(const char* name) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || !name) return;
    m_groups.open(static_cast<bool>(m_encoder));
    emitPushGroup(name);
}

void MetalDevice::popGroup() {
    const std::lock_guard lock(m_mutex);
    if (m_recording && m_groups.close(static_cast<bool>(m_encoder), "metal")) emitPopGroup();
}

} // namespace stratus::metal
