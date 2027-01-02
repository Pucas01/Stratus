#include "opengl/device.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <algorithm>
#include <bit>
#include <cstring>

#if defined(__EMSCRIPTEN__)
#include <webgl/webgl2.h>
#endif

namespace stratus::opengl {
namespace {

constexpr GLbitfield kMapPersistent = 0x0040;
constexpr GLbitfield kMapCoherent = 0x0080;
constexpr GLbitfield kClientStorage = 0x0200;
constexpr GLbitfield kPersistentWrite = GL_MAP_WRITE_BIT | kMapPersistent | kMapCoherent;
constexpr GLbitfield kCachedWrite = kPersistentWrite | GL_MAP_READ_BIT;

constexpr GLenum kR16Snorm = 0x8F98;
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

struct ColorRead {
    GLenum type = GL_UNSIGNED_BYTE;
    size_t bytes = 4;
    bool convert = false;
};

ColorRead colorRead(TextureFormat format) {
    switch (format) {
        case TextureFormat::RGBA8:
        case TextureFormat::RGBA8Srgb: return {GL_UNSIGNED_BYTE, 4, false};
        case TextureFormat::R8:
        case TextureFormat::RG8:
        case TextureFormat::RGB565: return {GL_UNSIGNED_BYTE, 4, true};
        default: return {GL_FLOAT, 4 * sizeof(float), true};
    }
}

void convertTexels(TextureFormat format, std::span<const std::byte> source,
                   std::span<std::byte> pixels) {
    const size_t stride = formatBlock(format).bytes;
    const size_t step = colorRead(format).bytes;
    for (size_t i = 0; i < pixels.size() / stride; ++i) {
        const std::byte* texel = &source[i * step];
        std::byte* out = &pixels[i * stride];
        if (format == TextureFormat::R8 || format == TextureFormat::RG8 ||
            format == TextureFormat::R32F || format == TextureFormat::RG32F ||
            format == TextureFormat::RGBA32F) {
            std::memcpy(out, texel, stride);
        } else if (format == TextureFormat::RGB565) {
            const auto scale = [texel](size_t channel, int top) {
                return (std::to_integer<int>(texel[channel]) * top + 127) / 255;
            };
            const auto packed =
                static_cast<uint16_t>(scale(0, 31) << 11 | scale(1, 63) << 5 | scale(2, 31));
            std::memcpy(out, &packed, stride);
        } else {
            std::array<float, 4> values{};
            std::memcpy(values.data(), texel, sizeof(values));
            std::array<uint16_t, 4> half{};
            std::ranges::transform(values, half.begin(), toHalf);
            std::memcpy(out, half.data(), stride);
        }
    }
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
        case TextureFormat::R32Uint: return {GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT};
        case TextureFormat::RG32F: return {GL_RG32F, GL_RG, GL_FLOAT};
        case TextureFormat::RGBA32F: return {GL_RGBA32F, GL_RGBA, GL_FLOAT};
        case TextureFormat::R16Snorm: return {kR16Snorm, GL_RED, GL_SHORT};
        case TextureFormat::BC1Srgb: return {kCompressedBc1Srgb};
        case TextureFormat::BC2: return {kCompressedBc2};
        case TextureFormat::BC2Srgb: return {kCompressedBc2Srgb};
        case TextureFormat::BC3Srgb: return {kCompressedBc3Srgb};
        case TextureFormat::BC7Srgb: return {kCompressedBc7Srgb};
        case TextureFormat::ASTC4x4Srgb: return {kCompressedAstc4x4Srgb};
    }
    return {};
}

[[maybe_unused]] GLint componentSwizzle(Swizzle swizzle, GLint identity) {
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
    if (desc.minFilter == Filter::Linear)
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
    const std::array<uint32_t, 6> faces{kOpaqueWhite, kOpaqueWhite, kOpaqueWhite,
                                        kOpaqueWhite, kOpaqueWhite, kOpaqueWhite};
    m_defaultTextureCube = createTexture({.type = TextureType::Cube,
                                          .width = 1,
                                          .height = 1,
                                          .layers = 6,
                                          .data = std::as_bytes(std::span(faces))});
    m_defaultSampler = createSampler({});
    m_nearestSampler = createSampler(
        {.minFilter = Filter::Nearest, .magFilter = Filter::Nearest, .mipFilter = Filter::Nearest});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});
    return m_defaultTexture && m_defaultTextureArray && m_defaultTextureCube && m_defaultSampler &&
           m_nearestSampler && m_defaultBuffer && m_defaultUniform;
}

GLenum OpenGLDevice::uploadTarget(BufferUsage usage) const {
    if constexpr (!kWebGl) return GL_SHADER_STORAGE_BUFFER;
    return usage == BufferUsage::Index ? GL_ELEMENT_ARRAY_BUFFER : GL_COPY_WRITE_BUFFER;
}

void OpenGLDevice::bindForUpload(BufferUsage usage, GLuint buffer) {
    m_gl.BindBuffer(uploadTarget(usage), buffer);
    if (kWebGl && usage == BufferUsage::Index) m_applied.indexBuffer = buffer;
}

BufferHandle OpenGLDevice::allocateBuffer(size_t size, BufferUsage usage, const void* data,
                                          bool transient) {
    GLuint buffer = 0;
    m_gl.GenBuffers(1, &buffer);
    bindForUpload(usage, buffer);
    std::byte* mapped = nullptr;
    if (transient && m_hasBufferStorage) {
        m_gl.BufferStorage(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(size), data,
                           kCachedWrite | kClientStorage);
        mapped = static_cast<std::byte*>(m_gl.MapBufferRange(
            GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(size), kCachedWrite));
        if (!mapped) {
            logging::error("gl", "could not map a transient buffer");
            m_gl.DeleteBuffers(1, &buffer);
            return {};
        }
    } else {
        m_gl.BufferData(uploadTarget(usage), static_cast<GLsizeiptr>(size), data,
                        transient ? GL_STREAM_DRAW : GL_STATIC_DRAW);
    }

    return {m_buffers.insert(Buffer{buffer, usage, size, transient, mapped})};
}

BufferHandle OpenGLDevice::makeBuffer(const BufferDesc& desc) {
    const Scope scope(*this);
    if (desc.data.empty()) {
        logging::error("gl", "buffer is empty");
        return {};
    }
    return allocateBuffer(desc.data.size(), desc.usage, desc.data.data(), false);
}

bool OpenGLDevice::updateBuffer(BufferHandle buffer, uint32_t offset,
                                std::span<const std::byte> data) {
    const Scope scope(*this);
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->transient || data.empty() || offset > found->size ||
        data.size() > found->size - offset) {
        logging::error("gl", "buffer update is out of range");
        return false;
    }
    bindForUpload(found->usage, found->name);
    m_gl.BufferSubData(uploadTarget(found->usage), static_cast<GLintptr>(offset),
                       static_cast<GLsizeiptr>(data.size()), data.data());
    return true;
}

BufferSlice OpenGLDevice::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    const Scope scope(*this);
    if (!m_recording || data.empty()) {
        logging::error("gl", "transient data needs a frame and at least one byte");
        return {};
    }
    const BufferSlice slice =
        m_transient[m_frameIndex].reserve(usage, data.size(), [&](size_t capacity) {
            return allocateBuffer(capacity, usage, nullptr, true);
        });
    if (!slice) return {};
    const Buffer& target = *m_buffers.find(slice.buffer.id);
    if (target.mapped) {
        std::memcpy(target.mapped + slice.offset, data.data(), data.size());
    } else {
        bindForUpload(target.usage, target.name);
        m_gl.BufferSubData(uploadTarget(target.usage), static_cast<GLintptr>(slice.offset),
                           static_cast<GLsizeiptr>(data.size()), data.data());
    }
    return slice;
}

TextureHandle OpenGLDevice::makeTexture(const TextureDesc& desc) {
    const Scope scope(*this);
    m_applied = {};
    TextureShape shape;
    if (!resolveTexture(desc, "gl", shape) || !validSize(shape, desc.type, m_limits, "gl"))
        return {};
    if (!validSamples(shape.samples, sampleCounts(), "gl")) return {};
    if (shape.samples > 1) return createMultisampled(shape);
    if (isDepth(shape.format)) {
        Texture texture{0, GL_TEXTURE_2D, 0, desc.width, desc.height, true, shape};
        m_gl.GenTextures(1, &texture.name);
        m_gl.BindTexture(texture.target, texture.name);
        m_gl.TexStorage2D(texture.target, 1, glFormat(shape.format).internal,
                          static_cast<GLsizei>(desc.width), static_cast<GLsizei>(desc.height));
        return {m_textures.insert(texture)};
    }
    if (!supportsFormat(shape.format)) {
        logging::error("gl", "texture format is not supported by this adapter");
        return {};
    }
    const bool array = desc.type == TextureType::Texture2DArray;
    const bool swizzled =
        desc.swizzle.r != Swizzle::Identity || desc.swizzle.g != Swizzle::Identity ||
        desc.swizzle.b != Swizzle::Identity || desc.swizzle.a != Swizzle::Identity;
    if (kWebGl && swizzled) {
        logging::error("gl", "WebGL cannot swizzle texture channels");
        return {};
    }
    const GlFormat format = glFormat(shape.format);
    const auto levels = static_cast<GLsizei>(shape.levels);
    const auto width = static_cast<GLsizei>(desc.width);
    const auto height = static_cast<GLsizei>(desc.height);

    const GLenum target = desc.type == TextureType::Cube ? GL_TEXTURE_CUBE_MAP
                          : array                        ? GL_TEXTURE_2D_ARRAY
                                                         : GL_TEXTURE_2D;
    Texture texture{0, target, 0, desc.width, desc.height, false, shape};
    m_gl.GenTextures(1, &texture.name);
    m_gl.BindTexture(texture.target, texture.name);
    if (array)
        m_gl.TexStorage3D(texture.target, levels, format.internal, width, height,
                          static_cast<GLsizei>(desc.layers));
    else
        m_gl.TexStorage2D(texture.target, levels, format.internal, width, height);

    if constexpr (!kWebGl) {
        m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_R,
                           componentSwizzle(desc.swizzle.r, GL_RED));
        m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_G,
                           componentSwizzle(desc.swizzle.g, GL_GREEN));
        m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_B,
                           componentSwizzle(desc.swizzle.b, GL_BLUE));
        m_gl.TexParameteri(texture.target, GL_TEXTURE_SWIZZLE_A,
                           componentSwizzle(desc.swizzle.a, GL_ALPHA));
    }

    if (desc.generateMipmaps && m_es && !isFilterable(shape.format)) {
        logging::error("gl", "mipmaps cannot be generated for this format");
        return {};
    }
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

    if (desc.renderTarget && !m_usingShared && !attachFramebuffer(texture)) {
        m_gl.DeleteTextures(1, &texture.name);
        return {};
    }

    const uint32_t id = m_textures.insert(texture);
    if (desc.renderTarget && m_usingShared) m_pendingFramebuffers.push_back(id);
    return {id};
}

bool OpenGLDevice::attachFramebuffer(Texture& texture) {
    m_gl.GenFramebuffers(1, &texture.framebuffer);
    m_gl.BindFramebuffer(GL_FRAMEBUFFER, texture.framebuffer);
    attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, texture.target, texture.name);
    if (m_gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        logging::error("gl", "render target is incomplete");
        m_gl.DeleteFramebuffers(1, &texture.framebuffer);
        texture.framebuffer = 0;
        return false;
    }
    if (texture.shape.samples > 1) {
        constexpr std::array<GLfloat, 4> kClear{};
        m_gl.Disable(GL_SCISSOR_TEST);
        m_gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        m_gl.ClearBufferfv(GL_COLOR, 0, kClear.data());
    }
    return true;
}

TextureHandle OpenGLDevice::createMultisampled(const TextureShape& shape) {
    const GLenum internal = glFormat(shape.format).internal;
    const auto samples = static_cast<GLsizei>(shape.samples);
    const GLenum target = kWebGl ? GL_RENDERBUFFER : GL_TEXTURE_2D_MULTISAMPLE;
    GLint most = 0;
    m_gl.GetInternalformativ(target, internal, GL_SAMPLES, 1, &most);
    if (most < samples) {
        logging::error("gl", "this adapter cannot multisample that format");
        return {};
    }

    Texture texture{0, target, 0, shape.width, shape.height, isDepth(shape.format), shape};
    if constexpr (kWebGl) {
        m_gl.GenRenderbuffers(1, &texture.name);
        m_gl.BindRenderbuffer(GL_RENDERBUFFER, texture.name);
        m_gl.RenderbufferStorageMultisample(GL_RENDERBUFFER, samples, internal,
                                            static_cast<GLsizei>(shape.width),
                                            static_cast<GLsizei>(shape.height));
    } else {
        m_gl.GenTextures(1, &texture.name);
        m_gl.BindTexture(texture.target, texture.name);
        m_gl.TexStorage2DMultisample(texture.target, samples, internal,
                                     static_cast<GLsizei>(shape.width),
                                     static_cast<GLsizei>(shape.height), GL_TRUE);
    }
    if (!texture.depth && !m_usingShared && !attachFramebuffer(texture)) {
        deleteStorage(texture);
        return {};
    }

    const uint32_t id = m_textures.insert(texture);
    if (!texture.depth && m_usingShared) m_pendingFramebuffers.push_back(id);
    return {id};
}

GLuint OpenGLDevice::resolveSamples(Texture& texture) {
    if (texture.shape.samples == 1) return texture.name;
    if (!texture.resolved) {
        m_applied = {};
        m_gl.GenTextures(1, &texture.resolved);
        m_gl.BindTexture(GL_TEXTURE_2D, texture.resolved);
        m_gl.TexStorage2D(GL_TEXTURE_2D, 1, glFormat(texture.shape.format).internal,
                          static_cast<GLsizei>(texture.width),
                          static_cast<GLsizei>(texture.height));
    }
    copySamples(texture, texture.resolved);
    return texture.resolved;
}

bool OpenGLDevice::readTexture(TextureHandle texture, std::span<std::byte> pixels) {
    const Scope scope(*this);
    m_applied = {};
    const Texture* found = m_textures.find(texture.id);
    if (m_recording || !found || (!found->framebuffer && !found->depth)) {
        logging::error("gl", "only render targets can be read, outside a frame");
        return false;
    }
    const Texture& source = *found;
    if (source.shape.samples != 1) {
        logging::error("gl", "a multisampled texture is resolved before it is read");
        return false;
    }
    if (pixels.size() != levelBytes(source.shape, 0)) {
        logging::error("gl", "readback buffer size does not match the texture");
        return false;
    }
    if (source.depth) return readDepth(source, pixels);
    return readColor(source, pixels);
}

bool OpenGLDevice::readColor(const Texture& texture, std::span<std::byte> pixels) {
    const TextureFormat format = texture.shape.format;
    const ColorRead read = colorRead(format);
    const auto width = static_cast<GLsizei>(texture.width);
    const auto height = static_cast<GLsizei>(texture.height);
    m_gl.BindFramebuffer(GL_FRAMEBUFFER, texture.framebuffer);
    if (!read.convert) {
        m_gl.ReadPixels(0, 0, width, height, GL_RGBA, read.type, pixels.data());
        return true;
    }
    std::vector<std::byte> source(size_t{texture.width} * texture.height * read.bytes);
    m_gl.ReadPixels(0, 0, width, height, GL_RGBA, read.type, source.data());
    convertTexels(format, source, pixels);
    return true;
}

ReadbackHandle OpenGLDevice::readback(TextureHandle texture, std::span<const Rect> areas) {
    const Scope scope(*this);
    m_applied = {};
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found || (!found->framebuffer && !found->depth)) {
        logging::error("gl", "a readback takes a render target, inside a frame and outside a pass");
        return {};
    }
    const Texture& source = *found;
    std::vector<Rect> resolved;
    Readback readback;
    if (!resolveReadback(source.shape, areas, "gl", resolved, readback.size)) return {};
    readback.format = source.shape.format;
    readback.depth = source.depth;
    readback.serial = m_frameSerial;
    if (source.depth && !createDepthReadProgram()) return {};

    const ColorRead read = colorRead(readback.format);
    const size_t texels = readback.size / formatBlock(readback.format).bytes;
    readback.sourceSize = source.depth ? readback.size : texels * read.bytes;
    const GLenum target = source.depth ? GL_SHADER_STORAGE_BUFFER : GL_PIXEL_PACK_BUFFER;
    m_gl.GenBuffers(1, &readback.buffer);
    m_gl.BindBuffer(target, readback.buffer);
    m_gl.BufferData(target, static_cast<GLsizeiptr>(readback.sourceSize), nullptr, GL_STREAM_READ);
    if (source.depth) {
        m_gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, readback.buffer);
        dispatchDepthRead(source, resolved);
    } else {
        m_gl.BindFramebuffer(GL_FRAMEBUFFER, source.framebuffer);
        size_t offset = 0;
        for (const Rect& area : resolved) {
            m_gl.ReadPixels(area.x, area.y, static_cast<GLsizei>(area.width),
                            static_cast<GLsizei>(area.height), GL_RGBA, read.type,
                            reinterpret_cast<void*>(offset));
            offset += size_t{area.width} * area.height * read.bytes;
        }
    }
    m_gl.BindBuffer(target, 0);
    readback.fence = m_gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);

    return {m_readbacks.insert(readback)};
}

ReadbackStatus OpenGLDevice::collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) {
    const Scope scope(*this);
    const Readback* found = m_readbacks.find(readback.id);
    if (!found || pixels.size() != found->size) {
        logging::error("gl", "unknown readback, or its buffer has the wrong size");
        return ReadbackStatus::Failed;
    }
    const Readback& pending = *found;
    if (m_recording && pending.serial == m_frameSerial) return ReadbackStatus::Pending;
    const GLenum state = m_gl.ClientWaitSync(pending.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
    if (state == GL_TIMEOUT_EXPIRED) return ReadbackStatus::Pending;

    bool ok = state != GL_WAIT_FAILED;
    if (ok) {
        m_gl.BindBuffer(GL_COPY_READ_BUFFER, pending.buffer);
#if defined(__EMSCRIPTEN__)
        std::vector<std::byte> copied(pending.sourceSize);
        glGetBufferSubData(GL_COPY_READ_BUFFER, 0, static_cast<GLsizeiptr>(copied.size()),
                           copied.data());
        const void* mapped = copied.data();
#else
        const void* mapped = m_gl.MapBufferRange(
            GL_COPY_READ_BUFFER, 0, static_cast<GLsizeiptr>(pending.sourceSize), GL_MAP_READ_BIT);
#endif
        ok = mapped != nullptr;
        if (ok) {
            const std::span source(static_cast<const std::byte*>(mapped), pending.sourceSize);
            if (pending.depth || !colorRead(pending.format).convert)
                std::memcpy(pixels.data(), source.data(), pixels.size());
            else
                convertTexels(pending.format, source, pixels);
            if (!kWebGl) m_gl.UnmapBuffer(GL_COPY_READ_BUFFER);
        }
        m_gl.BindBuffer(GL_COPY_READ_BUFFER, 0);
    }
    if (!ok) logging::error("gl", "could not collect the readback");
    deleteReadback(pending);
    m_readbacks.erase(readback.id);
    return ok ? ReadbackStatus::Ready : ReadbackStatus::Failed;
}

void OpenGLDevice::deleteReadback(const Readback& readback) {
    m_gl.DeleteSync(readback.fence);
    m_gl.DeleteBuffers(1, &readback.buffer);
}

void OpenGLDevice::destroy(ReadbackHandle readback) {
    const Scope scope(*this);
    const Readback* found = m_readbacks.find(readback.id);
    if (!found) return;
    deleteReadback(*found);
    m_readbacks.erase(readback.id);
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
    const GLenum target = texture.target == GL_TEXTURE_CUBE_MAP
                              ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + region.layer
                              : texture.target;

    if (array && compressed)
        m_gl.CompressedTexSubImage3D(texture.target, level, x, y, layer, width, height, 1,
                                     format.internal, size, data.data());
    else if (array)
        m_gl.TexSubImage3D(texture.target, level, x, y, layer, width, height, 1, format.layout,
                           format.type, data.data());
    else if (compressed)
        m_gl.CompressedTexSubImage2D(target, level, x, y, width, height, format.internal, size,
                                     data.data());
    else
        m_gl.TexSubImage2D(target, level, x, y, width, height, format.layout, format.type,
                           data.data());
}

bool OpenGLDevice::updateTexture(TextureHandle texture, const TextureRegion& region,
                                 std::span<const std::byte> data) {
    const Scope scope(*this);
    m_applied = {};
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found) {
        logging::error("gl", "textures are updated inside a frame, outside a render pass");
        return false;
    }
    if (!validRegion(found->shape, region, data.size(), "gl")) return false;
    m_gl.BindTexture(found->target, found->name);
    writeRegion(*found, region, data);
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
        case TextureFormat::R16Snorm: return !m_es || m_hasNorm16;
        default: return true;
    }
}

namespace {

GLint addressMode(AddressMode mode) {
    switch (mode) {
        case AddressMode::Repeat: return GL_REPEAT;
        case AddressMode::MirroredRepeat: return GL_MIRRORED_REPEAT;
        default: return GL_CLAMP_TO_EDGE;
    }
}

} // namespace

SamplerHandle OpenGLDevice::createSampler(const SamplerDesc& desc) {
    const Scope scope(*this);
    const GLint filter = desc.magFilter == Filter::Linear ? GL_LINEAR : GL_NEAREST;

    GLuint sampler = 0;
    m_gl.GenSamplers(1, &sampler);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, minFilter(desc));
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, filter);
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_S, addressMode(desc.addressU));
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_T, addressMode(desc.addressV));
    m_gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    m_gl.SamplerParameterf(sampler, GL_TEXTURE_MIN_LOD, desc.minLod);
    m_gl.SamplerParameterf(sampler, GL_TEXTURE_MAX_LOD, desc.maxLod);
    if (!m_es) m_gl.SamplerParameterf(sampler, kTextureLodBias, desc.lodBias);
    if (m_maxAnisotropy > 1.0f)
        m_gl.SamplerParameterf(sampler, kTextureMaxAnisotropy,
                               std::clamp(desc.maxAnisotropy, 1.0f, m_maxAnisotropy));

    return {m_samplers.insert(sampler)};
}

ShaderHandle OpenGLDevice::createShader(const ShaderDesc& desc) {
    if (desc.code.empty() || desc.code.size() % sizeof(uint32_t) != 0) {
        logging::error("gl", "shader code is not SPIR-V");
        return {};
    }
    Translation translation;
    if (!translate(desc, m_es, m_limits.textureSlots, translation)) return {};

    Shader shader{0, desc.stage, std::move(translation.samplers), std::move(translation.source)};
    if (!m_programCache.enabled()) {
        const Scope scope(*this);
        if (!compileShader(shader)) return {};
        return {m_shaders.insert(std::move(shader))};
    }
    const std::lock_guard lock(m_mutex);
    return {m_shaders.insert(std::move(shader))};
}

bool OpenGLDevice::compileShader(Shader& shader) {
    if (shader.name) return true;
    const GLuint name = m_gl.CreateShader(shader.stage == ShaderStage::Vertex ? GL_VERTEX_SHADER
                                                                              : GL_FRAGMENT_SHADER);
    const GLchar* source = shader.source.c_str();
    m_gl.ShaderSource(name, 1, &source, nullptr);
    m_gl.CompileShader(name);

    GLint compiled = 0;
    m_gl.GetShaderiv(name, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        std::array<GLchar, kLogBytes> log{};
        m_gl.GetShaderInfoLog(name, static_cast<GLsizei>(log.size()), nullptr, log.data());
        logging::error("gl", "shader compile: %s\n%s", log.data(), shader.source.c_str());
        m_gl.DeleteShader(name);
        return false;
    }
    shader.name = name;
    if (!m_programCache.enabled()) shader.source = {};
    return true;
}

GLuint OpenGLDevice::linkProgram(Shader& vertex, Shader& fragment) {
    if (m_programCache.enabled()) {
        if (const GLuint cached = m_programCache.load(vertex.source, fragment.source))
            return cached;
    }
    if (!compileShader(vertex) || !compileShader(fragment)) return 0;

    const GLuint program = m_gl.CreateProgram();
    if (m_programCache.enabled())
        m_gl.ProgramParameteri(program, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
    m_gl.AttachShader(program, vertex.name);
    m_gl.AttachShader(program, fragment.name);
    m_gl.LinkProgram(program);

    GLint linked = 0;
    m_gl.GetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked) {
        if (m_programCache.enabled())
            m_programCache.store(program, vertex.source, fragment.source);
        return program;
    }
    std::array<GLchar, kLogBytes> log{};
    m_gl.GetProgramInfoLog(program, static_cast<GLsizei>(log.size()), nullptr, log.data());
    logging::error("gl", "pipeline link: %s", log.data());
    m_gl.DeleteProgram(program);
    return 0;
}

void OpenGLDevice::bindBlocks(GLuint program) {
    const auto bind = [this, program](const std::string& name, uint32_t binding) {
        const GLuint block = m_gl.GetUniformBlockIndex(program, name.c_str());
        if (block != GL_INVALID_INDEX) m_gl.UniformBlockBinding(program, block, binding);
    };
    for (const std::string stage : {"Vertex", "Fragment"}) {
        bind("Stratus" + stage + "Constants", kConstantBinding);
        for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot)
            bind("Stratus" + stage + "Uniform" + std::to_string(slot), kUniformBindingBase + slot);
    }
}

void OpenGLDevice::releaseProgram(GLuint name) {
    const auto found = std::ranges::find(m_programs, name, &Program::name);
    if (found == m_programs.end() || --found->uses > 0) return;
    m_gl.DeleteProgram(name);
    m_programs.erase(found);
}

PipelineHandle OpenGLDevice::makePipeline(const PipelineDesc& desc) {
    std::unique_lock lock(m_mutex);
    Shader* vertex = m_shaders.find(desc.vertex.id);
    Shader* fragment = m_shaders.find(desc.fragment.id);
    if (!vertex || !fragment || vertex->stage != ShaderStage::Vertex ||
        fragment->stage != ShaderStage::Fragment) {
        logging::error("gl", "pipeline needs a vertex and a fragment shader");
        return {};
    }

    if (m_headless && !desc.colorFormat) {
        logging::error("gl", "a headless pipeline needs a color format");
        return {};
    }

    if (desc.fill == FillMode::Wireframe && m_es) {
        logging::error("gl", "OpenGL ES cannot draw wireframes");
        return {};
    }
    if constexpr (kWebGl) {
        for (const ColorTarget& target : desc.extraTargets) {
            const BlendState& a = target.blend;
            const BlendState& b = desc.blend;
            if (target.writeMask != desc.colorWriteMask || a.enabled != b.enabled ||
                a.srcColor != b.srcColor || a.dstColor != b.dstColor || a.colorOp != b.colorOp ||
                a.srcAlpha != b.srcAlpha || a.dstAlpha != b.dstAlpha || a.alphaOp != b.alphaOp) {
                logging::error("gl", "WebGL blends every color target the same way");
                return {};
            }
        }
    }
    PassLayout layout;
    if (!resolvePipelineLayout(desc, "gl", layout)) return {};
    if (!validSamples(desc.samples, sampleCounts(), "gl")) return {};
    if (!validVertexLayout(desc)) {
        logging::error("gl", "pipeline vertex layout is invalid");
        return {};
    }

    Pipeline pipeline{0,
                      -1,
                      vertex->samplers,
                      layout,
                      {desc.vertexBuffers.begin(), desc.vertexBuffers.end()},
                      {desc.attributes.begin(), desc.attributes.end()},
                      desc.depth,
                      desc.stencil,
                      desc.cull,
                      {{layout.colors[0], desc.blend, desc.colorWriteMask}},
                      desc.topology};
    pipeline.fill = desc.fill;
    pipeline.depthClip = desc.depthClip;
    pipeline.targets.insert(pipeline.targets.end(), desc.extraTargets.begin(),
                            desc.extraTargets.end());
    for (const SamplerBinding& binding : fragment->samplers) {
        const auto same = [&binding](const SamplerBinding& other) {
            return other.name == binding.name;
        };
        if (std::none_of(pipeline.samplers.begin(), pipeline.samplers.end(), same))
            pipeline.samplers.push_back(binding);
    }

    const uint64_t shaders = uint64_t{desc.vertex.id} << 32 | desc.fragment.id;
    auto shared = std::ranges::find(m_programs, shaders, &Program::shaders);
    if (shared == m_programs.end()) {
        Shader vertexCopy = *vertex;
        Shader fragmentCopy = *fragment;
        const bool recording = recordingHere();
        lock.unlock();

        const CompileScope compile(*this, recording);
        const GLuint program = linkProgram(vertexCopy, fragmentCopy);
        GLint baseInstance = -1;
        if (program) {
            if constexpr (kWebGl) bindBlocks(program);
            m_gl.UseProgram(program);
            for (size_t unit = 0; unit < pipeline.samplers.size(); ++unit)
                m_gl.Uniform1i(
                    m_gl.GetUniformLocation(program, pipeline.samplers[unit].name.c_str()),
                    static_cast<GLint>(unit));
            baseInstance = m_gl.GetUniformLocation(program, "SPIRV_Cross_BaseInstance");
            m_gl.UseProgram(0);
        }
        if (m_programCache.enabled()) {
            if (vertexCopy.name) m_gl.DeleteShader(vertexCopy.name);
            if (fragmentCopy.name) m_gl.DeleteShader(fragmentCopy.name);
        }
        if (compile.separate()) m_gl.Finish();

        lock.lock();
        if (!compile.separate()) m_applied = {};
        if (!program) return {};
        shared = std::ranges::find(m_programs, shaders, &Program::shaders);
        if (shared == m_programs.end()) {
            m_programs.push_back({shaders, program, 0, baseInstance});
            shared = m_programs.end() - 1;
        } else {
            m_gl.DeleteProgram(program);
        }
        pipeline.program = shared->name;
        pipeline.baseInstance = shared->baseInstance;
        ++shared->uses;
        return {m_pipelines.insert(std::move(pipeline))};
    }
    pipeline.program = shared->name;
    pipeline.baseInstance = shared->baseInstance;
    ++shared->uses;

    return {m_pipelines.insert(std::move(pipeline))};
}

void OpenGLDevice::destroy(BufferHandle buffer) {
    const Scope scope(*this);
    m_applied = {};
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->transient) return;
    m_gl.DeleteBuffers(1, &found->name);
    m_buffers.erase(buffer.id);
}

void OpenGLDevice::deleteStorage(const Texture& texture) {
    if (texture.target == GL_RENDERBUFFER)
        m_gl.DeleteRenderbuffers(1, &texture.name);
    else
        m_gl.DeleteTextures(1, &texture.name);
    m_gl.DeleteTextures(1, &texture.resolved);
}

void OpenGLDevice::destroy(TextureHandle texture) {
    const Scope scope(*this);
    m_applied = {};
    const Texture* found = m_textures.find(texture.id);
    if (!found) return;
    if (m_usingShared && found->framebuffer)
        m_deadFramebuffers.push_back(found->framebuffer);
    else
        m_gl.DeleteFramebuffers(1, &found->framebuffer);
    deleteStorage(*found);
    m_textures.erase(texture.id);
}

void OpenGLDevice::destroy(SamplerHandle sampler) {
    const Scope scope(*this);
    m_applied = {};
    const GLuint* found = m_samplers.find(sampler.id);
    if (!found) return;
    m_gl.DeleteSamplers(1, found);
    m_samplers.erase(sampler.id);
}

void OpenGLDevice::destroy(ShaderHandle shader) {
    const Scope scope(*this);
    const Shader* found = m_shaders.find(shader.id);
    if (!found) return;
    m_gl.DeleteShader(found->name);
    m_shaders.erase(shader.id);
}

void OpenGLDevice::destroy(PipelineHandle pipeline) {
    const Scope scope(*this);
    m_applied = {};
    const Pipeline* found = m_pipelines.find(pipeline.id);
    if (!found) return;
    releaseProgram(found->program);
    m_pipelines.erase(pipeline.id);
}

} // namespace stratus::opengl
