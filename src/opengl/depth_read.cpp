#include "opengl/device.h"
#include "stratus/log.h"

#include <cstring>
#include <string>

namespace stratus::opengl {
namespace {

constexpr uint32_t kGroupSize = 8;
constexpr size_t kLogBytes = 1024;
constexpr GLint kOriginXLocation = 0;
constexpr GLint kOriginYLocation = 1;
constexpr GLint kWidthLocation = 2;
constexpr GLint kHeightLocation = 3;
constexpr GLint kFirstLocation = 4;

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
layout(location = 0) uniform int originX;
layout(location = 1) uniform int originY;
layout(location = 2) uniform int width;
layout(location = 3) uniform int height;
layout(location = 4) uniform int first;

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (pixel.x < width && pixel.y < height)
        values[first + pixel.y * width + pixel.x] =
            texelFetch(depthTexture, ivec2(originX, originY) + pixel, 0).r;
}
)";

} // namespace

bool OpenGLDevice::createDepthReadProgram() {
    if constexpr (kWebGl) {
        logging::error("gl", "WebGL cannot read depth textures back");
        return false;
    }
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

void OpenGLDevice::dispatchDepthRead(const Texture& texture, std::span<const Rect> areas) {
    m_gl.ActiveTexture(GL_TEXTURE0);
    m_gl.BindTexture(GL_TEXTURE_2D, texture.name);
    m_gl.BindSampler(0, *m_samplers.find(m_nearestSampler.id));
    m_gl.UseProgram(m_depthReadProgram);
    uint32_t first = 0;
    for (const Rect& area : areas) {
        m_gl.Uniform1i(kOriginXLocation, area.x);
        m_gl.Uniform1i(kOriginYLocation, area.y);
        m_gl.Uniform1i(kWidthLocation, static_cast<GLint>(area.width));
        m_gl.Uniform1i(kHeightLocation, static_cast<GLint>(area.height));
        m_gl.Uniform1i(kFirstLocation, static_cast<GLint>(first));
        m_gl.DispatchCompute((area.width + kGroupSize - 1) / kGroupSize,
                             (area.height + kGroupSize - 1) / kGroupSize, 1);
        first += area.width * area.height;
    }
    m_gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
}

bool OpenGLDevice::readDepth(const Texture& texture, std::span<std::byte> pixels) {
    if (!createDepthReadProgram()) return false;
    const auto bytes = static_cast<GLsizeiptr>(pixels.size());

    GLuint buffer = 0;
    m_gl.GenBuffers(1, &buffer);
    m_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    m_gl.BufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, GL_STREAM_READ);
    m_gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);

    const Rect whole{0, 0, texture.width, texture.height};
    dispatchDepthRead(texture, std::span(&whole, 1));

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
