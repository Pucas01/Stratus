#include "opengl/device.h"
#include "texture_format.h"

#include <algorithm>
#include <cstring>

namespace stratus::opengl {
namespace {

constexpr size_t kMaxLabel = 255;
constexpr GLenum kGpuDisjoint = 0x8FBB;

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
        if (const Buffer* buffer = m_buffers.find(handle.id))
            setName(GL_BUFFER, buffer->name, desc.name);
    }
    return handle;
}

TextureHandle OpenGLDevice::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const Scope scope(*this);
        if (const Texture* texture = m_textures.find(handle.id))
            setName(texture->target == GL_RENDERBUFFER ? GL_RENDERBUFFER : GL_TEXTURE,
                    texture->name, desc.name);
    }
    return handle;
}

PipelineHandle OpenGLDevice::createPipeline(const PipelineDesc& desc) {
    const PipelineHandle handle = makePipeline(desc);
    if (handle && desc.name) {
        const Scope scope(*this);
        if (const Pipeline* pipeline = m_pipelines.find(handle.id))
            setName(GL_PROGRAM, pipeline->program, desc.name);
    }
    return handle;
}

void OpenGLDevice::writeTimestamp(std::optional<uint32_t> query) {
    if (query && m_hasTimers) m_gl.QueryCounter(m_queries[m_frameIndex][*query], GL_TIMESTAMP);
}

void OpenGLDevice::createTimers() {
    if (!m_gpuTimings) return;
    if (!m_gl.GenQueries || !m_gl.DeleteQueries || !m_gl.QueryCounter ||
        !m_gl.GetQueryObjectui64v) {
        logging::info("gl", "this driver cannot time the GPU");
        return;
    }
    for (auto& queries : m_queries)
        m_gl.GenQueries(kTimerQueries, queries.data());
    m_hasTimers = true;
}

void OpenGLDevice::beginTiming() {
    if (!m_hasTimers) return;
    TimerSpans& spans = m_spans[m_frameIndex];
    std::vector<uint64_t> ticks(spans.queries());
    for (size_t i = 0; i < ticks.size(); ++i) {
        GLuint64 value = 0;
        m_gl.GetQueryObjectui64v(m_queries[m_frameIndex][i], GL_QUERY_RESULT, &value);
        ticks[i] = value;
    }
    GLint disjoint = 0;
    if (m_es) m_gl.GetIntegerv(kGpuDisjoint, &disjoint);
    if (!ticks.empty() && !disjoint) m_timings = spans.read(ticks, 1e-6);
    spans.reset();
    writeTimestamp(spans.open("frame"));
}

void OpenGLDevice::emitPushGroup(const char* name) {
    writeTimestamp(m_spans[m_frameIndex].open(name));
    if (m_hasDebug) m_gl.PushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0, labelLength(name), name);
}

void OpenGLDevice::emitPopGroup() {
    writeTimestamp(m_spans[m_frameIndex].close());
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

MemoryStats OpenGLDevice::memoryStats() {
    const std::lock_guard lock(m_mutex);
    MemoryStats stats;
    m_buffers.forEach([&](const Buffer& buffer) { stats.bufferBytes += buffer.size; });
    m_textures.forEach([&](const Texture& texture) {
        stats.textureBytes +=
            textureDataBytes(texture.shape, texture.shape.levels) * texture.shape.samples;
    });
    return stats;
}

std::vector<GpuTiming> OpenGLDevice::timings() {
    const std::lock_guard lock(m_mutex);
    return m_timings;
}

} // namespace stratus::opengl
