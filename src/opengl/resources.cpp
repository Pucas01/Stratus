#include "opengl/device.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace stratus::opengl {
namespace {

constexpr uint32_t kBytesPerPixel = 4;
constexpr GLenum kCompressedBc1 = 0x83F1;
constexpr GLenum kCompressedBc3 = 0x83F3;
constexpr GLenum kCompressedBc7 = 0x8E8C;
constexpr GLenum kCompressedAstc4x4 = 0x93B0;
constexpr GLenum kCompressedBc1Srgb = 0x8C4D;
constexpr GLenum kCompressedBc2 = 0x83F2;
constexpr GLenum kCompressedBc2Srgb = 0x8C4E;
constexpr GLenum kCompressedBc3Srgb = 0x8C4F;
constexpr GLenum kCompressedBc7Srgb = 0x8E8D;
constexpr GLenum kCompressedAstc4x4Srgb = 0x93D0;
constexpr GLenum kTextureLodBias = 0x8501;
constexpr GLenum kTextureMaxAnisotropy = 0x84FE;
constexpr size_t kLogBytes = 1024;
constexpr std::array<std::byte, 16> kDefaultBytes{};
constexpr uint32_t kOpaqueWhite = 0xFFFFFFFF;

uint16_t toHalf(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000;
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 112;
    const uint32_t mantissa = bits & 0x7FFFFF;
    if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7C00);
    if (exponent <= 0) return static_cast<uint16_t>(sign);
    const uint32_t rounded =
        (static_cast<uint32_t>(exponent) << 10 | mantissa >> 13) + ((mantissa >> 12) & 1);
    return static_cast<uint16_t>(sign | rounded);
}

GlFormat glFormat(TextureFormat format) {
    switch (format) {
        case TextureFormat::RGBA8: return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
        case TextureFormat::R8: return {GL_R8, GL_RED, GL_UNSIGNED_BYTE};
        case TextureFormat::RG8: return {GL_RG8, GL_RG, GL_UNSIGNED_BYTE};
        case TextureFormat::RGB565: return {GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5};
        case TextureFormat::R16F: return {GL_R16F, GL_RED, GL_HALF_FLOAT};
        case TextureFormat::RGBA16F: return {GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT};
        case TextureFormat::BC1: return {kCompressedBc1};
        case TextureFormat::BC3: return {kCompressedBc3};
        case TextureFormat::BC7: return {kCompressedBc7};
        case TextureFormat::ASTC4x4: return {kCompressedAstc4x4};
        case TextureFormat::DepthStencil: return {GL_DEPTH24_STENCIL8};
        case TextureFormat::Depth32F: return {GL_DEPTH_COMPONENT32F};
        case TextureFormat::RGBA8Srgb: return {GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE};
        case TextureFormat::R32F: return {GL_R32F, GL_RED, GL_FLOAT};
        case TextureFormat::RG16F: return {GL_RG16F, GL_RG, GL_HALF_FLOAT};
        case TextureFormat::BC1Srgb: return {kCompressedBc1Srgb};
        case TextureFormat::BC2: return {kCompressedBc2};
        case TextureFormat::BC2Srgb: return {kCompressedBc2Srgb};
        case TextureFormat::BC3Srgb: return {kCompressedBc3Srgb};
        case TextureFormat::BC7Srgb: return {kCompressedBc7Srgb};
        case TextureFormat::ASTC4x4Srgb: return {kCompressedAstc4x4Srgb};
    }
    return {};
}

GLint componentSwizzle(Swizzle swizzle, GLint identity) {
    switch (swizzle) {
        case Swizzle::Identity: return identity;
        case Swizzle::Zero: return GL_ZERO;
        case Swizzle::One: return GL_ONE;
        case Swizzle::Red: return GL_RED;
        case Swizzle::Green: return GL_GREEN;
        case Swizzle::Blue: return GL_BLUE;
        case Swizzle::Alpha: return GL_ALPHA;
    }
    return identity;
}

GLint minFilter(const SamplerDesc& desc) {
    if (desc.filter == Filter::Linear)
        return desc.mipFilter == Filter::Linear ? GL_LINEAR_MIPMAP_LINEAR
                                                : GL_LINEAR_MIPMAP_NEAREST;
    return desc.mipFilter == Filter::Linear ? GL_NEAREST_MIPMAP_LINEAR : GL_NEAREST_MIPMAP_NEAREST;
}

} // namespace

bool OpenGLDevice::createDefaultResources() {
    const auto white = std::as_bytes(std::span(&kOpaqueWhite, 1));
    m_defaultTexture = createTexture({.width = 1, .height = 1, .data = white});
    m_defaultTextureArray = createTexture(
        {.type = TextureType::Texture2DArray, .width = 1, .height = 1, .data = white});
    m_defaultSampler = createSampler({});
    m_nearestSampler = createSampler({.filter = Filter::Nearest, .mipFilter = Filter::Nearest});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});
    return m_defaultTexture && m_defaultTextureArray && m_defaultSampler && m_nearestSampler &&
           m_defaultBuffer && m_defaultUniform;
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
    TextureShape shape;
    if (!resolveTexture(desc, "gl", shape)) return {};
    if (isDepth(shape.format)) {
        Texture texture{0, GL_TEXTURE_2D, 0, desc.width, desc.height, true, shape};
        m_gl.GenTextures(1, &texture.name);
        m_gl.BindTexture(texture.target, texture.name);
        m_gl.TexStorage2D(texture.target, 1, glFormat(shape.format).internal,
                          static_cast<GLsizei>(desc.width), static_cast<GLsizei>(desc.height));
        const uint32_t id = m_nextId++;
        m_textures.emplace(id, texture);
        return {id};
    }
    if (!supportsFormat(shape.format)) {
        logging::error("gl", "texture format is not supported by this adapter");
        return {};
    }
    const bool array = desc.type == TextureType::Texture2DArray;
    const GlFormat format = glFormat(shape.format);
    const auto levels = static_cast<GLsizei>(shape.levels);
    const auto width = static_cast<GLsizei>(desc.width);
    const auto height = static_cast<GLsizei>(desc.height);

    Texture texture{0,           static_cast<GLenum>(array ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D),
                    0,           desc.width,
                    desc.height, false,
                    shape};
    m_gl.GenTextures(1, &texture.name);
    m_gl.BindTexture(texture.target, texture.name);
    if (array)
        m_gl.TexStorage3D(texture.target, levels, format.internal, width, height,
                          static_cast<GLsizei>(desc.layers));
    else
        m_gl.TexStorage2D(texture.target, levels, format.internal, width, height);

    m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_R,
                       componentSwizzle(desc.swizzle.r, GL_RED));
    m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_G,
                       componentSwizzle(desc.swizzle.g, GL_GREEN));
    m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_B,
                       componentSwizzle(desc.swizzle.b, GL_BLUE));
    m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_A,
                       componentSwizzle(desc.swizzle.a, GL_ALPHA));

    const uint32_t uploaded = desc.generateMipmaps ? 1 : shape.levels;
    const std::vector<std::byte> zeros(desc.data.empty() ? textureDataBytes(shape, uploaded) : 0);
    const std::byte* data = desc.data.empty() ? zeros.data() : desc.data.data();
    for (uint32_t level = 0; level < uploaded; ++level) {
        const size_t layerBytes = levelBytes(shape, level) / shape.layers;
        for (uint32_t layer = 0; layer < shape.layers; ++layer) {
            writeRegion(
                texture,
                {0, 0, mipSize(shape.width, level), mipSize(shape.height, level), layer, level},
                {data, layerBytes});
            data += layerBytes;
        }
    }
    if (desc.generateMipmaps) m_gl.GenerateMipmap(texture.target);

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
    if (pixels.size() != levelBytes(source.shape, 0)) {
        logging::error("gl", "readback buffer size does not match the texture");
        return false;
    }
    if (source.depth) return readDepth(source, pixels);
    return readColor(source, pixels);
}

bool OpenGLDevice::readColor(const Texture& texture, std::span<std::byte> pixels) {
    const TextureFormat format = texture.shape.format;
    const auto width = static_cast<GLsizei>(texture.width);
    const auto height = static_cast<GLsizei>(texture.height);
    const size_t count = static_cast<size_t>(texture.width) * texture.height;
    const size_t stride = formatBlock(format).bytes;
    m_gl.BindFramebuffer(GL_FRAMEBUFFER, texture.framebuffer);

    if (format == TextureFormat::RGBA8 || format == TextureFormat::RGBA8Srgb) {
        m_gl.ReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        return true;
    }
    if (format == TextureFormat::R8 || format == TextureFormat::RG8 ||
        format == TextureFormat::RGB565) {
        std::vector<std::array<uint8_t, 4>> source(count);
        m_gl.ReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, source.data());
        for (size_t i = 0; i < count; ++i) {
            if (format != TextureFormat::RGB565) {
                std::memcpy(&pixels[i * stride], source[i].data(), stride);
                continue;
            }
            const auto scale = [](uint8_t value, int top) { return (value * top + 127) / 255; };
            const auto packed =
                static_cast<uint16_t>(scale(source[i][0], 31) << 11 | scale(source[i][1], 63) << 5 |
                                      scale(source[i][2], 31));
            std::memcpy(&pixels[i * stride], &packed, stride);
        }
        return true;
    }

    std::vector<std::array<float, 4>> source(count);
    m_gl.ReadPixels(0, 0, width, height, GL_RGBA, GL_FLOAT, source.data());
    for (size_t i = 0; i < count; ++i) {
        if (format == TextureFormat::R32F) {
            std::memcpy(&pixels[i * stride], source[i].data(), stride);
            continue;
        }
        std::array<uint16_t, 4> half{};
        std::ranges::transform(source[i], half.begin(), toHalf);
        std::memcpy(&pixels[i * stride], half.data(), stride);
    }
    return true;
}

void OpenGLDevice::writeRegion(const Texture& texture, const TextureRegion& region,
                               std::span<const std::byte> data) {
    const GlFormat format = glFormat(texture.shape.format);
    const auto level = static_cast<GLint>(region.mipLevel);
    const auto x = static_cast<GLint>(region.x);
    const auto y = static_cast<GLint>(region.y);
    const auto layer = static_cast<GLint>(region.layer);
    const auto width = static_cast<GLsizei>(region.width);
    const auto height = static_cast<GLsizei>(region.height);
    const auto size = static_cast<GLsizei>(data.size());
    const bool array = texture.target == GL_TEXTURE_2D_ARRAY;
    const bool compressed = isCompressed(texture.shape.format);

    if (array && compressed)
        m_gl.CompressedTexSubImage3D(texture.target, level, x, y, layer, width, height, 1,
                                     format.internal, size, data.data());
    else if (array)
        m_gl.TexSubImage3D(texture.target, level, x, y, layer, width, height, 1, format.layout,
                           format.type, data.data());
    else if (compressed)
        m_gl.CompressedTexSubImage2D(texture.target, level, x, y, width, height, format.internal,
                                     size, data.data());
    else
        m_gl.TexSubImage2D(texture.target, level, x, y, width, height, format.layout, format.type,
                           data.data());
}

bool OpenGLDevice::updateTexture(TextureHandle texture, const TextureRegion& region,
                                 std::span<const std::byte> data) {
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || found == m_textures.end()) {
        logging::error("gl", "textures are updated inside a frame, outside a render pass");
        return false;
    }
    if (!validRegion(found->second.shape, region, data.size(), "gl")) return false;
    m_gl.BindTexture(found->second.target, found->second.name);
    writeRegion(found->second, region, data);
    return true;
}

bool OpenGLDevice::supportsFormat(TextureFormat format) const {
    switch (format) {
        case TextureFormat::BC1:
        case TextureFormat::BC2:
        case TextureFormat::BC3: return m_hasS3tc;
        case TextureFormat::BC1Srgb:
        case TextureFormat::BC2Srgb:
        case TextureFormat::BC3Srgb: return m_hasS3tc && m_hasS3tcSrgb;
        case TextureFormat::BC7:
        case TextureFormat::BC7Srgb: return m_hasBptc;
        case TextureFormat::ASTC4x4:
        case TextureFormat::ASTC4x4Srgb: return m_hasAstc;
        default: return true;
    }
}

SamplerHandle OpenGLDevice::createSampler(const SamplerDesc& desc) {
    const GLint filter = desc.filter == Filter::Linear ? GL_LINEAR : GL_NEAREST;
    const GLint address = desc.address == AddressMode::Repeat ? GL_REPEAT : GL_CLAMP_TO_EDGE;

    GLuint sampler = 0;
    m_gl.GenSamplers(1, &sampler);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, minFilter(desc));
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, filter);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_S, address);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_T, address);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_R, address);
    m_gl.SamplerParameterf(sampler, GL_TEXTURE_MIN_LOD, desc.minLod);
    m_gl.SamplerParameterf(sampler, GL_TEXTURE_MAX_LOD, desc.maxLod);
    if (!m_es) m_gl.SamplerParameterf(sampler, kTextureLodBias, desc.lodBias);
    if (m_maxAnisotropy > 1.0f)
        m_gl.SamplerParameterf(sampler, kTextureMaxAnisotropy,
                               std::clamp(desc.maxAnisotropy, 1.0f, m_maxAnisotropy));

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

    PassLayout layout;
    if (!resolvePipelineLayout(desc, "gl", layout)) return {};
    if (!validVertexLayout(desc)) {
        logging::error("gl", "pipeline vertex layout is invalid");
        return {};
    }

    Pipeline pipeline{m_gl.CreateProgram(),
                      -1,
                      vertex->second.samplers,
                      layout,
                      {desc.vertexBuffers.begin(), desc.vertexBuffers.end()},
                      {desc.attributes.begin(), desc.attributes.end()},
                      desc.depth,
                      desc.stencil,
                      desc.cull,
                      {{layout.colors[0], desc.blend, desc.colorWriteMask}},
                      desc.topology};
    pipeline.targets.insert(pipeline.targets.end(), desc.extraTargets.begin(),
                            desc.extraTargets.end());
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
