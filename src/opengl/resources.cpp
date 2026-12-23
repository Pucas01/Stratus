#include "opengl/device.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <algorithm>

namespace stratus::opengl {
namespace {

constexpr uint32_t kBytesPerPixel = 4;
constexpr size_t kLogBytes = 1024;
constexpr std::array<std::byte, 16> kDefaultBytes{};
constexpr uint32_t kOpaqueWhite = 0xFFFFFFFF;

} // namespace

bool OpenGLDevice::createDefaultResources() {
    const auto white = std::as_bytes(std::span(&kOpaqueWhite, 1));
    m_defaultTexture = createTexture({.width = 1, .height = 1, .data = white});
    m_defaultTextureArray = createTexture(
        {.type = TextureType::Texture2DArray, .width = 1, .height = 1, .data = white});
    m_defaultSampler = createSampler({});
    m_nearestSampler = createSampler({.filter = Filter::Nearest});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    return m_defaultTexture && m_defaultTextureArray && m_defaultSampler && m_nearestSampler &&
           m_defaultBuffer;
}

BufferHandle OpenGLDevice::allocateBuffer(size_t size, BufferUsage usage, const void* data,
                                          bool transient) {
    GLuint buffer = 0;
    m_gl.GenBuffers(1, &buffer);
    m_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    m_gl.BufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(size), data,
                    transient ? GL_STREAM_DRAW : GL_STATIC_DRAW);

    const uint32_t id = m_nextId++;
    m_buffers.emplace(id, Buffer{buffer, usage, size, transient});
    return {id};
}

BufferHandle OpenGLDevice::createBuffer(const BufferDesc& desc) {
    if (desc.data.empty()) {
        logging::error("gl", "buffer is empty");
        return {};
    }
    return allocateBuffer(desc.data.size(), desc.usage, desc.data.data(), false);
}

BufferSlice OpenGLDevice::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    if (!m_recording || data.empty()) {
        logging::error("gl", "transient data needs a frame and at least one byte");
        return {};
    }
    const BufferSlice slice =
        m_transient[m_frameIndex].reserve(usage, data.size(), [&](size_t capacity) {
            return allocateBuffer(capacity, usage, nullptr, true);
        });
    if (!slice) return {};
    m_gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_buffers.at(slice.buffer.id).name);
    m_gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, static_cast<GLintptr>(slice.offset),
                       static_cast<GLsizeiptr>(data.size()), data.data());
    return slice;
}

TextureHandle OpenGLDevice::createTexture(const TextureDesc& desc) {
    const bool array = desc.type == TextureType::Texture2DArray;
    const size_t expected =
        static_cast<size_t>(desc.width) * desc.height * desc.layers * kBytesPerPixel;
    const bool depth = desc.format == TextureFormat::DepthStencil;
    if (depth && (!desc.renderTarget || !desc.data.empty() || array || desc.layers != 1)) {
        logging::error("gl", "a depth texture is a 2D render target without data");
        return {};
    }
    if (depth) {
        Texture texture{0, GL_TEXTURE_2D, 0, desc.width, desc.height, true};
        m_gl.GenTextures(1, &texture.name);
        m_gl.BindTexture(texture.target, texture.name);
        m_gl.TexStorage2D(texture.target, 1, GL_DEPTH24_STENCIL8, static_cast<GLsizei>(desc.width),
                          static_cast<GLsizei>(desc.height));
        const uint32_t id = m_nextId++;
        m_textures.emplace(id, texture);
        return {id};
    }
    const bool empty = desc.renderTarget && desc.data.empty();
    if (expected == 0 || (!empty && desc.data.size() != expected) || (!array && desc.layers != 1) ||
        (desc.renderTarget && array)) {
        logging::error("gl", "texture size, layers and data do not match");
        return {};
    }
    const auto width = static_cast<GLsizei>(desc.width);
    const auto height = static_cast<GLsizei>(desc.height);
    const auto layers = static_cast<GLsizei>(desc.layers);

    const std::vector<std::byte> zeros(empty ? expected : 0);
    const std::byte* data = empty ? zeros.data() : desc.data.data();

    Texture texture{0, static_cast<GLenum>(array ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D), 0,
                    desc.width, desc.height};
    m_gl.GenTextures(1, &texture.name);
    m_gl.BindTexture(texture.target, texture.name);
    if (array) {
        m_gl.TexStorage3D(texture.target, 1, GL_RGBA8, width, height, layers);
        m_gl.TexSubImage3D(texture.target, 0, 0, 0, 0, width, height, layers, GL_RGBA,
                           GL_UNSIGNED_BYTE, data);
    } else {
        m_gl.TexStorage2D(texture.target, 1, GL_RGBA8, width, height);
        m_gl.TexSubImage2D(texture.target, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, data);
    }

    if (desc.renderTarget) {
        m_gl.GenFramebuffers(1, &texture.framebuffer);
        m_gl.BindFramebuffer(GL_FRAMEBUFFER, texture.framebuffer);
        m_gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture.name,
                                  0);
        if (m_gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            logging::error("gl", "render target is incomplete");
            m_gl.DeleteFramebuffers(1, &texture.framebuffer);
            m_gl.DeleteTextures(1, &texture.name);
            return {};
        }
    }

    const uint32_t id = m_nextId++;
    m_textures.emplace(id, texture);
    return {id};
}

bool OpenGLDevice::readTexture(TextureHandle texture, std::span<std::byte> pixels) {
    const auto found = m_textures.find(texture.id);
    if (m_recording || found == m_textures.end() ||
        (!found->second.framebuffer && !found->second.depth)) {
        logging::error("gl", "only render targets can be read, outside a frame");
        return false;
    }
    const Texture& source = found->second;
    if (pixels.size() != static_cast<size_t>(source.width) * source.height * kBytesPerPixel) {
        logging::error("gl", "readback buffer size does not match the texture");
        return false;
    }
    if (source.depth) return readDepth(source, pixels);
    m_gl.BindFramebuffer(GL_FRAMEBUFFER, source.framebuffer);
    m_gl.ReadPixels(0, 0, static_cast<GLsizei>(source.width), static_cast<GLsizei>(source.height),
                    GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    return true;
}

SamplerHandle OpenGLDevice::createSampler(const SamplerDesc& desc) {
    const GLint filter = desc.filter == Filter::Linear ? GL_LINEAR : GL_NEAREST;
    const GLint address = desc.address == AddressMode::Repeat ? GL_REPEAT : GL_CLAMP_TO_EDGE;

    GLuint sampler = 0;
    m_gl.GenSamplers(1, &sampler);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, filter);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, filter);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_S, address);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_T, address);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_R, address);

    const uint32_t id = m_nextId++;
    m_samplers.emplace(id, sampler);
    return {id};
}

ShaderHandle OpenGLDevice::createShader(const ShaderDesc& desc) {
    if (desc.code.empty() || desc.code.size() % sizeof(uint32_t) != 0) {
        logging::error("gl", "shader code is not SPIR-V");
        return {};
    }
    Translation translation;
    if (!translate(desc, m_es, translation)) return {};

    Shader shader{m_gl.CreateShader(desc.stage == ShaderStage::Vertex ? GL_VERTEX_SHADER
                                                                      : GL_FRAGMENT_SHADER),
                  desc.stage, std::move(translation.samplers)};
    const GLchar* source = translation.source.c_str();
    m_gl.ShaderSource(shader.name, 1, &source, nullptr);
    m_gl.CompileShader(shader.name);

    GLint compiled = 0;
    m_gl.GetShaderiv(shader.name, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        std::array<GLchar, kLogBytes> log{};
        m_gl.GetShaderInfoLog(shader.name, static_cast<GLsizei>(log.size()), nullptr, log.data());
        logging::error("gl", "shader compile: %s\n%s", log.data(), translation.source.c_str());
        m_gl.DeleteShader(shader.name);
        return {};
    }

    const uint32_t id = m_nextId++;
    m_shaders.emplace(id, std::move(shader));
    return {id};
}

PipelineHandle OpenGLDevice::createPipeline(const PipelineDesc& desc) {
    auto vertex = m_shaders.find(desc.vertex.id);
    auto fragment = m_shaders.find(desc.fragment.id);
    if (vertex == m_shaders.end() || fragment == m_shaders.end() ||
        vertex->second.stage != ShaderStage::Vertex ||
        fragment->second.stage != ShaderStage::Fragment) {
        logging::error("gl", "pipeline needs a vertex and a fragment shader");
        return {};
    }

    if (m_headless && !desc.colorFormat) {
        logging::error("gl", "a headless pipeline needs a color format");
        return {};
    }

    if (desc.colorFormat == TextureFormat::DepthStencil) {
        logging::error("gl", "depth is not a color format");
        return {};
    }
    if (!validVertexLayout(desc)) {
        logging::error("gl", "pipeline vertex layout is invalid");
        return {};
    }

    Pipeline pipeline{m_gl.CreateProgram(),
                      -1,
                      vertex->second.samplers,
                      desc.colorFormat.has_value(),
                      {desc.vertexBuffers.begin(), desc.vertexBuffers.end()},
                      {desc.attributes.begin(), desc.attributes.end()},
                      desc.depthStencil,
                      desc.blend,
                      desc.depth,
                      desc.stencil,
                      desc.cull,
                      desc.colorWriteMask,
                      desc.topology};
    for (const SamplerBinding& binding : fragment->second.samplers) {
        const auto same = [&binding](const SamplerBinding& other) {
            return other.name == binding.name;
        };
        if (std::none_of(pipeline.samplers.begin(), pipeline.samplers.end(), same))
            pipeline.samplers.push_back(binding);
    }

    m_gl.AttachShader(pipeline.program, vertex->second.name);
    m_gl.AttachShader(pipeline.program, fragment->second.name);
    m_gl.LinkProgram(pipeline.program);

    GLint linked = 0;
    m_gl.GetProgramiv(pipeline.program, GL_LINK_STATUS, &linked);
    if (!linked) {
        std::array<GLchar, kLogBytes> log{};
        m_gl.GetProgramInfoLog(pipeline.program, static_cast<GLsizei>(log.size()), nullptr,
                               log.data());
        logging::error("gl", "pipeline link: %s", log.data());
        m_gl.DeleteProgram(pipeline.program);
        return {};
    }

    m_gl.UseProgram(pipeline.program);
    for (size_t unit = 0; unit < pipeline.samplers.size(); ++unit)
        m_gl.Uniform1i(
            m_gl.GetUniformLocation(pipeline.program, pipeline.samplers[unit].name.c_str()),
            static_cast<GLint>(unit));
    pipeline.baseInstance = m_gl.GetUniformLocation(pipeline.program, "SPIRV_Cross_BaseInstance");

    const uint32_t id = m_nextId++;
    m_pipelines.emplace(id, std::move(pipeline));
    return {id};
}

void OpenGLDevice::destroy(BufferHandle buffer) {
    auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.transient) return;
    m_gl.DeleteBuffers(1, &found->second.name);
    m_buffers.erase(found);
}

void OpenGLDevice::destroy(TextureHandle texture) {
    auto found = m_textures.find(texture.id);
    if (found == m_textures.end()) return;
    m_gl.DeleteFramebuffers(1, &found->second.framebuffer);
    m_gl.DeleteTextures(1, &found->second.name);
    m_textures.erase(found);
}

void OpenGLDevice::destroy(SamplerHandle sampler) {
    auto found = m_samplers.find(sampler.id);
    if (found == m_samplers.end()) return;
    m_gl.DeleteSamplers(1, &found->second);
    m_samplers.erase(found);
}

void OpenGLDevice::destroy(ShaderHandle shader) {
    auto found = m_shaders.find(shader.id);
    if (found == m_shaders.end()) return;
    m_gl.DeleteShader(found->second.name);
    m_shaders.erase(found);
}

void OpenGLDevice::destroy(PipelineHandle pipeline) {
    auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    m_gl.DeleteProgram(found->second.program);
    m_pipelines.erase(found);
}

} // namespace stratus::opengl
