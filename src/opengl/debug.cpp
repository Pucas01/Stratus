#include "opengl/device.h"

#include <algorithm>
#include <cstring>

namespace stratus::opengl {
namespace {

constexpr size_t kMaxLabel = 255;

GLsizei labelLength(const char* text) {
    return static_cast<GLsizei>(std::min(std::strlen(text), kMaxLabel));
}

} // namespace

void OpenGLDevice::setName(GLenum kind, GLuint object, const char* name) {
    if (m_hasDebug && object) m_gl.ObjectLabel(kind, object, labelLength(name), name);
}

BufferHandle OpenGLDevice::createBuffer(const BufferDesc& desc) {
    const BufferHandle handle = makeBuffer(desc);
    if (handle && desc.name) {
        const Scope scope(*this);
        setName(GL_BUFFER, m_buffers.at(handle.id).name, desc.name);
    }
    return handle;
}

TextureHandle OpenGLDevice::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const Scope scope(*this);
        const Texture& texture = m_textures.at(handle.id);
        setName(texture.target == GL_RENDERBUFFER ? GL_RENDERBUFFER : GL_TEXTURE, texture.name,
                desc.name);
    }
    return handle;
}

PipelineHandle OpenGLDevice::createPipeline(const PipelineDesc& desc) {
    const PipelineHandle handle = makePipeline(desc);
    if (handle && desc.name) {
        const Scope scope(*this);
        setName(GL_PROGRAM, m_pipelines.at(handle.id).program, desc.name);
    }
    return handle;
}

void OpenGLDevice::emitPushGroup(const char* name) {
    if (m_hasDebug)
        m_gl.PushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0, labelLength(name), name);
}

void OpenGLDevice::emitPopGroup() {
    if (m_hasDebug) m_gl.PopDebugGroup();
}

void OpenGLDevice::pushGroup(const char* name) {
    const Scope scope(*this);
    if (!m_recording || !name) return;
    m_groups.open(m_inPass);
    emitPushGroup(name);
}

void OpenGLDevice::popGroup() {
    const Scope scope(*this);
    if (m_recording && m_groups.close(m_inPass, "gl")) emitPopGroup();
}

} // namespace stratus::opengl
