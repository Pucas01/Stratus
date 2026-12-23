#include "opengl/device.h"
#include "stratus/log.h"

#include <cstring>
#include <string>

namespace stratus::opengl {
namespace {

constexpr uint32_t kGroupSize = 8;
constexpr size_t kLogBytes = 1024;

constexpr const char* kDesktopHeader = "#version 430\n";
constexpr const char* kEsHeader = "#version 320 es\n"
                                  "precision highp float;\n"
                                  "precision highp int;\n";

constexpr const char* kSource = R"(
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform highp sampler2D depthTexture;
layout(std430, binding = 0) writeonly buffer Depths {
    float values[];
};

void main() {
    ivec2 size = textureSize(depthTexture, 0);
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (pixel.x < size.x && pixel.y < size.y)
        values[pixel.y * size.x + pixel.x] = texelFetch(depthTexture, pixel, 0).r;
}
)";

} // namespace

bool OpenGLDevice::createDepthReadProgram() {
    if (m_depthReadProgram) return true;

    const std::array<const GLchar*, 2> sources{m_es ? kEsHeader : kDesktopHeader, kSource};
    const GLuint shader = m_gl.CreateShader(GL_COMPUTE_SHADER);
    m_gl.ShaderSource(shader, static_cast<GLsizei>(sources.size()), sources.data(), nullptr);
    m_gl.CompileShader(shader);

    const GLuint program = m_gl.CreateProgram();
    m_gl.AttachShader(program, shader);
    m_gl.LinkProgram(program);
    m_gl.DeleteShader(shader);

    GLint linked = 0;
    m_gl.GetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) {
        std::array<GLchar, kLogBytes> log{};
        m_gl.GetProgramInfoLog(program, static_cast<GLsizei>(log.size()), nullptr, log.data());
        logging::error("gl", "depth readback: %s", log.data());
        m_gl.DeleteProgram(program);
        return false;
    }
    m_depthReadProgram = program;
    return true;
}

bool OpenGLDevice::readDepth(const Texture& texture, std::span<std::byte> pixels) {
    if (!createDepthReadProgram()) return false;
    const auto bytes = static_cast<GLsizeiptr>(pixels.size());

    GLuint buffer = 0;
    m_gl.GenBuffers(1, &buffer);
    m_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    m_gl.BufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, GL_STREAM_READ);
    m_gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);

    m_gl.ActiveTexture(GL_TEXTURE0);
    m_gl.BindTexture(GL_TEXTURE_2D, texture.name);
    m_gl.BindSampler(0, m_samplers.at(m_nearestSampler.id));
    m_gl.UseProgram(m_depthReadProgram);
    m_gl.DispatchCompute((texture.width + kGroupSize - 1) / kGroupSize,
                         (texture.height + kGroupSize - 1) / kGroupSize, 1);
    m_gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    const void* mapped = m_gl.MapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, bytes, GL_MAP_READ_BIT);
    const bool ok = mapped != nullptr;
    if (ok) {
        std::memcpy(pixels.data(), mapped, pixels.size());
        m_gl.UnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    } else {
        logging::error("gl", "depth readback could not map the buffer");
    }
    m_gl.DeleteBuffers(1, &buffer);
    return ok;
}

} // namespace stratus::opengl
