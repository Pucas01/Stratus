#include "opengl/device.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <algorithm>
#include <cstring>

namespace stratus::opengl {
namespace {

constexpr GLuint64 kFenceWaitNanoseconds = 100'000'000;

GLenum drawMode(PrimitiveTopology topology) {
    switch (topology) {
        case PrimitiveTopology::Triangles: return GL_TRIANGLES;
        case PrimitiveTopology::TriangleStrip: return GL_TRIANGLE_STRIP;
        case PrimitiveTopology::Lines: return GL_LINES;
        case PrimitiveTopology::LineStrip: return GL_LINE_STRIP;
        case PrimitiveTopology::Points: return GL_POINTS;
    }
    return GL_TRIANGLES;
}

} // namespace

void OpenGLDevice::attach(GLenum framebuffer, GLenum attachment, GLenum target, GLuint name) {
    if (target == GL_RENDERBUFFER)
        m_gl.FramebufferRenderbuffer(framebuffer, attachment, target, name);
    else
        m_gl.FramebufferTexture2D(framebuffer, attachment, target, name, 0);
}

void OpenGLDevice::resize(uint32_t width, uint32_t height) {
    const std::lock_guard lock(m_mutex);
    if (m_headless) return;
    m_nextWidth = width;
    m_nextHeight = height;
}

bool OpenGLDevice::setWindow(const NativeWindow& window) {
    const std::lock_guard lock(m_mutex);
    if (m_headless) return false;
    acquire();
    const bool replaced = !m_recording && m_context->setWindow(window);
    if (replaced) m_windowless = !window.window;
    release();
    return replaced;
}

bool OpenGLDevice::resizeBackbuffer() {
    const auto width = static_cast<GLsizei>(m_width);
    const auto height = static_cast<GLsizei>(m_height);
    m_context->resize(width, height);

    m_gl.BindRenderbuffer(GL_RENDERBUFFER, m_colorBuffer);
    m_gl.RenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width, height);
    m_gl.BindFramebuffer(GL_FRAMEBUFFER, m_framebuffer);
    m_gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER,
                                 m_colorBuffer);
    if (m_gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        logging::error("gl", "backbuffer is incomplete");
        return false;
    }
    m_backbufferDirty = false;
    return true;
}

bool OpenGLDevice::record(uint32_t parts,
    const std::function<void(CommandList&, uint32_t)>& draw) {
    if (!m_recording || m_inPass) {
        logging::error("gl", "parts are recorded during a frame, outside a render pass");
        return false;
    }
    for (uint32_t part = 0; part < parts; ++part)
        draw(*this, part);
    return true;
}

CommandList* OpenGLDevice::beginFrame() {
    acquire();
    if (m_recording) {
        logging::error("gl", "a frame is already being recorded");
        release();
        return nullptr;
    }
    if (!m_headless && (m_width != m_nextWidth || m_height != m_nextHeight)) {
        m_width = m_nextWidth;
        m_height = m_nextHeight;
        m_backbufferDirty = true;
    }
    if (!m_headless &&
        (m_windowless || m_width == 0 || m_height == 0 || (m_backbufferDirty && !resizeBackbuffer()))) {
        release();
        return nullptr;
    }

    if (GLsync& fence = m_frameFences[m_frameIndex]; fence) {
        while (m_gl.ClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, kFenceWaitNanoseconds) ==
               GL_TIMEOUT_EXPIRED) {
        }
        m_gl.DeleteSync(fence);
        fence = nullptr;
    }

    m_recording = true;
    m_recorder = std::this_thread::get_id();
    ++m_frameSerial;
    beginTiming();
    m_target = 0;
    m_depthTarget = 0;
    m_pipeline = 0;
    m_boundTextures.fill(0);
    m_boundSamplers.fill(0);
    m_boundBuffers.fill(0);
    m_boundOffsets.fill(0);
    m_boundUniforms.fill(0);
    m_boundUniformOffsets.fill(0);
    m_transient[m_frameIndex].reset();
    m_constantName = m_constantBuffer;
    m_constantOffset = 0;
    m_vertexBindings.fill({});
    m_indexBinding = {};
    release();
    return this;
}

void OpenGLDevice::beginRenderPass(const RenderPassDesc& desc) {
    const Scope scope(*this);
    GLuint framebuffer = m_framebuffer;
    uint32_t width = m_width;
    uint32_t height = m_height;
    m_target = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    PassLayout layout;

    const Texture* found = m_textures.find(desc.target.id);
    if (!desc.extraTargets.empty()) {
        bool valid = desc.extraTargets.size() < kMaxColorTargets && found && found->framebuffer;
        for (size_t i = 0; valid && i < desc.extraTargets.size(); ++i) {
            const Texture* extra = m_textures.find(desc.extraTargets[i].id);
            valid = extra && extra->framebuffer && extra->width == found->width &&
                    extra->height == found->height &&
                    extra->shape.samples == found->shape.samples &&
                    desc.extraTargets[i].id != desc.target.id;
            for (size_t j = 0; valid && j < i; ++j)
                valid = desc.extraTargets[j].id != desc.extraTargets[i].id;
        }
        if (!valid) {
            logging::error("gl", "color targets must be different render targets of one size");
            return;
        }
    }
    if (found && found->framebuffer) {
        m_target = desc.target.id;
        framebuffer = found->framebuffer;
        width = found->width;
        height = found->height;
        layout.window = false;
        layout.colors[0] = found->shape.format;
        layout.samples = found->shape.samples;
        for (const TextureHandle handle : desc.extraTargets) {
            const Texture& extra = *m_textures.find(handle.id);
            m_extraTargets[layout.colorCount - 1] = handle.id;
            layout.colors[layout.colorCount++] = extra.shape.format;
        }
    } else if (m_headless) {
        logging::error("gl", "a headless render pass needs a render target");
        return;
    } else if (desc.target) {
        logging::error("gl", "render pass target is not a render target, using the window");
    }
    m_inPass = true;
    m_pipeline = 0;
    m_applied = {};

    m_gl.BindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    m_gl.Disable(GL_SCISSOR_TEST);
    if (m_target) {
        std::array<GLenum, kMaxColorTargets> buffers{};
        for (uint32_t i = 0; i < kMaxColorTargets; ++i) {
            const bool used = i < layout.colorCount;
            if (used) buffers[i] = GL_COLOR_ATTACHMENT0 + i;
            if (i == 0) continue;
            const GLuint name = used ? m_textures.find(m_extraTargets[i - 1])->name : 0;
            attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, found->target, name);
        }
        m_gl.DrawBuffers(static_cast<GLsizei>(layout.colorCount), buffers.data());
    }
    if (!m_es) {
        if (m_target)
            m_gl.Enable(GL_FRAMEBUFFER_SRGB);
        else
            m_gl.Disable(GL_FRAMEBUFFER_SRGB);
    }
    attachDepthStencil(desc.depthStencil, width, height);
    attachResolve(desc.resolveTarget);
    if (m_passHasDepth) {
        layout.hasDepth = true;
        layout.depth = m_textures.find(m_depthTarget)->shape.format;
    }
    m_passLayout = layout;
    m_stencilReference = 0;
    m_gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    m_gl.DepthMask(GL_TRUE);
    m_gl.StencilMask(0xFF);
    if (m_passHasDepth && desc.clearDepthStencil) {
        if (layout.depth == TextureFormat::Depth32F)
            m_gl.ClearBufferfv(GL_DEPTH, 0, &desc.clearDepth);
        else
            m_gl.ClearBufferfi(GL_DEPTH_STENCIL, 0, desc.clearDepth, desc.clearStencil);
    }
    if (desc.clear) {
        const Color& clear = desc.clearColor;
        const std::array<GLfloat, 4> color{clear.r, clear.g, clear.b, clear.a};
        for (uint32_t i = 0; i < layout.colorCount; ++i)
            m_gl.ClearBufferfv(GL_COLOR, static_cast<GLint>(i), color.data());
    }
    setViewport({.width = static_cast<float>(width), .height = static_cast<float>(height)});
    m_gl.Enable(GL_SCISSOR_TEST);
    setScissor({0, 0, width, height});
}

void OpenGLDevice::attachResolve(TextureHandle texture) {
    if (!texture) return;
    const Texture* source = m_textures.find(m_target);
    const Texture* target = m_textures.find(texture.id);
    if (!source || !target || !target->framebuffer) {
        logging::error("gl", "samples are resolved from one render target into another");
        return;
    }
    if (canResolve(source->shape, target->shape, "gl")) m_resolveTarget = texture.id;
}

void OpenGLDevice::copySamples(const Texture& source, GLuint target) {
    const auto width = static_cast<GLint>(source.width);
    const auto height = static_cast<GLint>(source.height);
    m_gl.BindFramebuffer(GL_READ_FRAMEBUFFER, m_copyFramebuffers[0]);
    attach(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, source.target, source.name);
    m_gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, m_copyFramebuffers[1]);
    m_gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);

    m_gl.Disable(GL_SCISSOR_TEST);
    if (!m_es) m_gl.Enable(GL_FRAMEBUFFER_SRGB);
    m_gl.BlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    if (!m_es) m_gl.Disable(GL_FRAMEBUFFER_SRGB);

    m_gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    m_gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
}

bool OpenGLDevice::generateMipmaps(TextureHandle texture) {
    const Scope scope(*this);
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found) {
        logging::error("gl", "mipmaps are generated inside a frame, outside a pass");
        return false;
    }
    const TextureShape& shape = found->shape;
    if (shape.levels < 2 || isCompressed(shape.format) || shape.format == TextureFormat::R32Uint ||
        shape.format == TextureFormat::R16Snorm || (m_es && !isFilterable(shape.format))) {
        logging::error("gl", "mipmaps cannot be generated for this texture");
        return false;
    }
    m_gl.BindTexture(found->target, found->name);
    m_gl.GenerateMipmap(found->target);
    return true;
}

bool OpenGLDevice::blit(const BlitDesc& desc) {
    const Scope scope(*this);
    Texture* source = m_textures.find(desc.source.id);
    const Texture* target = m_textures.find(desc.target.id);
    const bool window = !desc.target;
    if (!m_recording || m_inPass || !source ||
        (window ? m_headless
                : !target || (!target->framebuffer && !target->depth) ||
                      desc.target.id == desc.source.id)) {
        logging::error("gl", "a blit copies a texture into another render target, outside a pass");
        return false;
    }
    const TextureShape windowShape{TextureFormat::RGBA8, m_width, m_height};
    const Texture& input = *source;
    const TextureShape& outputShape = window ? windowShape : target->shape;
    Rect from;
    Rect to;
    if (!resolveBlit(desc, input.shape, outputShape, "gl", from, to)) return false;
    const GLuint pixels = resolveSamples(*source);

    const GLenum attachment = !input.depth ? GL_COLOR_ATTACHMENT0
                              : input.shape.format == TextureFormat::Depth32F
                                  ? GL_DEPTH_ATTACHMENT
                                  : GL_DEPTH_STENCIL_ATTACHMENT;
    const GLbitfield bits = !input.depth ? GL_COLOR_BUFFER_BIT
                            : input.shape.format == TextureFormat::Depth32F
                                ? GL_DEPTH_BUFFER_BIT
                                : GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;

    if (m_gl.CopyImageSubData && !window && !input.depth && !desc.flipX && !desc.flipY &&
        from.width == to.width && from.height == to.height &&
        input.shape.format == outputShape.format && outputShape.samples == 1) {
        m_gl.CopyImageSubData(
            pixels, GL_TEXTURE_2D, 0, static_cast<GLint>(from.x), static_cast<GLint>(from.y), 0,
            target->name, GL_TEXTURE_2D, 0, static_cast<GLint>(to.x), static_cast<GLint>(to.y), 0,
            static_cast<GLsizei>(from.width), static_cast<GLsizei>(from.height), 1);
        return true;
    }

    m_gl.BindFramebuffer(GL_READ_FRAMEBUFFER, m_copyFramebuffers[0]);
    m_gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER, attachment, GL_TEXTURE_2D, pixels, 0);
    m_gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, window ? m_framebuffer : m_copyFramebuffers[1]);
    if (!window)
        m_gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, attachment, GL_TEXTURE_2D, target->name, 0);

    m_gl.Disable(GL_SCISSOR_TEST);
    if (!m_es) m_gl.Enable(GL_FRAMEBUFFER_SRGB);
    const auto right = static_cast<GLint>(to.x + to.width);
    const auto bottom = static_cast<GLint>(to.y + to.height);
    const bool linear = !input.depth && desc.filter == Filter::Linear &&
                        !(m_es && !isFilterable(input.shape.format));
    m_gl.BlitFramebuffer(from.x, from.y, static_cast<GLint>(from.x + from.width),
                         static_cast<GLint>(from.y + from.height), desc.flipX ? right : to.x,
                         desc.flipY ? bottom : to.y, desc.flipX ? to.x : right,
                         desc.flipY ? to.y : bottom, bits, linear ? GL_LINEAR : GL_NEAREST);
    if (!m_es) m_gl.Disable(GL_FRAMEBUFFER_SRGB);

    m_gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER, attachment, GL_TEXTURE_2D, 0, 0);
    if (!window) m_gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, attachment, GL_TEXTURE_2D, 0, 0);
    return true;
}

void OpenGLDevice::setViewport(const Viewport& viewport) {
    const Scope scope(*this);
    if (!m_inPass || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    if (m_gl.ViewportIndexedf)
        m_gl.ViewportIndexedf(0, viewport.x, viewport.y, viewport.width, viewport.height);
    else
        m_gl.Viewport(static_cast<GLint>(viewport.x), static_cast<GLint>(viewport.y),
                      static_cast<GLsizei>(viewport.width), static_cast<GLsizei>(viewport.height));
    m_gl.DepthRangef(viewport.minDepth, viewport.maxDepth);
}

void OpenGLDevice::setScissor(const Rect& scissor) {
    const Scope scope(*this);
    if (!m_inPass) return;
    m_gl.Scissor(scissor.x, scissor.y, static_cast<GLsizei>(scissor.width),
                 static_cast<GLsizei>(scissor.height));
}

void OpenGLDevice::endRenderPass() {
    const Scope scope(*this);
    for (; m_groups.inPass > 0; --m_groups.inPass)
        emitPopGroup();
    m_inPass = false;
    const Texture* source = m_textures.find(m_target);
    const Texture* resolved = m_textures.find(m_resolveTarget);
    if (source && resolved) copySamples(*source, resolved->name);
    if (!m_es) m_gl.Disable(GL_FRAMEBUFFER_SRGB);
    m_target = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
}

void OpenGLDevice::setPipeline(PipelineHandle pipeline) {
    const Scope scope(*this);
    const Pipeline* found = m_pipelines.find(pipeline.id);
    if (!found) return;
    if (!(found->layout == m_passLayout)) {
        logging::error("gl", "pipeline attachments do not match the render pass");
        m_pipeline = 0;
        return;
    }
    m_pipeline = pipeline.id;
}

void OpenGLDevice::setTexture(uint32_t slot, TextureHandle texture) {
    const Scope scope(*this);
    if (slot >= m_limits.textureSlots) return;
    m_boundTextures[slot] = texture.id;
    m_applied.samplersCurrent = false;
}

void OpenGLDevice::setSampler(uint32_t slot, SamplerHandle sampler) {
    const Scope scope(*this);
    if (slot >= kMaxSamplerSlots) return;
    m_boundSamplers[slot] = sampler.id;
    m_applied.samplersCurrent = false;
}

void OpenGLDevice::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const Scope scope(*this);
    if (slot >= kMaxBufferSlots) return;
    const Buffer* found = m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("gl", "storage buffer offset is out of range or not aligned");
        return;
    }
    m_boundBuffers[slot] = buffer.id;
    m_boundOffsets[slot] = offset;
    m_applied.buffersCurrent = false;
}

void OpenGLDevice::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const Scope scope(*this);
    if (slot >= kMaxUniformSlots) return;
    const Buffer* found = m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("gl", "uniform buffer offset is out of range or not aligned");
        return;
    }
    m_boundUniforms[slot] = buffer.id;
    m_boundUniformOffsets[slot] = offset;
    m_applied.buffersCurrent = false;
}

void OpenGLDevice::setConstants(std::span<const std::byte> data) {
    const Scope scope(*this);
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    std::memcpy(m_constantData.data(), data.data(), data.size());
    if (m_recording && m_hasBufferStorage) {
        const BufferSlice slice = writeTransient(m_constantData, BufferUsage::Uniform);
        if (!slice) return;
        m_constantName = m_buffers.find(slice.buffer.id)->name;
        m_constantOffset = slice.offset;
        m_applied.constants = false;
        m_applied.buffersCurrent = false;
        return;
    }
    m_gl.BindBuffer(GL_UNIFORM_BUFFER, m_constantBuffer);
    m_gl.BufferSubData(GL_UNIFORM_BUFFER, 0, static_cast<GLsizeiptr>(data.size()), data.data());
}

bool OpenGLDevice::isTarget(uint32_t texture) const {
    return texture != 0 && (texture == m_target || texture == m_resolveTarget ||
                            std::ranges::find(m_extraTargets, texture) != m_extraTargets.end());
}

void OpenGLDevice::bindSamplers(const Pipeline& pipeline) {
    for (size_t unit = 0; unit < pipeline.samplers.size(); ++unit) {
        const SamplerBinding& binding = pipeline.samplers[unit];
        const uint32_t textureId = m_boundTextures[binding.textureSlot];
        const Texture* texture = m_textures.find(textureId);
        if (!texture || isTarget(textureId) || textureId == m_depthTarget ||
            texture->shape.samples != 1)
            texture = m_textures.find(binding.cube    ? m_defaultTextureCube.id
                                      : binding.array ? m_defaultTextureArray.id
                                                      : m_defaultTexture.id);
        const GLuint* sampler = m_samplers.find(m_boundSamplers[binding.samplerSlot]);
        if (!sampler) sampler = m_samplers.find(m_defaultSampler.id);
        const TextureFormat format = texture->shape.format;
        if (texture->depth || format == TextureFormat::R32Uint || (m_es && !isFilterable(format)))
            sampler = m_samplers.find(m_nearestSampler.id);

        BoundUnit uncached;
        BoundUnit& bound = unit < m_applied.units.size() ? m_applied.units[unit] : uncached;
        if (bound.texture != texture->name) {
            m_gl.ActiveTexture(GL_TEXTURE0 + static_cast<GLenum>(unit));
            m_gl.BindTexture(texture->target, texture->name);
            bound.texture = texture->name;
        }
        if (bound.sampler != *sampler) {
            m_gl.BindSampler(static_cast<GLuint>(unit), *sampler);
            bound.sampler = *sampler;
        }
    }
}

void OpenGLDevice::bindBuffers() {
    if (!m_applied.constants) {
        m_gl.BindBufferRange(GL_UNIFORM_BUFFER, kConstantBinding, m_constantName,
                             static_cast<GLintptr>(m_constantOffset), kMaxConstantBytes);
        m_applied.constants = true;
    }
    for (uint32_t slot = 0; !kWebGl && slot < kMaxBufferSlots; ++slot) {
        const Buffer* buffer = m_buffers.find(m_boundBuffers[slot]);
        size_t offset = m_boundOffsets[slot];
        if (!buffer || buffer->usage != BufferUsage::Storage) {
            buffer = m_buffers.find(m_defaultBuffer.id);
            offset = 0;
        }
        const BoundRange range{buffer->name, offset, buffer->size - offset};
        if (m_applied.storage[slot] == range) continue;
        m_applied.storage[slot] = range;
        m_gl.BindBufferRange(GL_SHADER_STORAGE_BUFFER, slot, range.buffer,
                             static_cast<GLintptr>(range.offset),
                             static_cast<GLsizeiptr>(range.size));
    }
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
        const Buffer* buffer = m_buffers.find(m_boundUniforms[slot]);
        size_t offset = m_boundUniformOffsets[slot];
        if (!buffer || buffer->usage != BufferUsage::Uniform) {
            buffer = m_buffers.find(m_defaultUniform.id);
            offset = 0;
        }
        const BoundRange range{buffer->name, offset,
                               std::min(buffer->size - offset, m_maxUniformRange)};
        if (m_applied.uniforms[slot] == range) continue;
        m_applied.uniforms[slot] = range;
        m_gl.BindBufferRange(GL_UNIFORM_BUFFER, kUniformBindingBase + slot, range.buffer,
                             static_cast<GLintptr>(range.offset),
                             static_cast<GLsizeiptr>(range.size));
    }
}

void OpenGLDevice::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const Scope scope(*this);
    if (slot >= kMaxVertexBuffers) {
        logging::error("gl", "vertex buffer slot is out of range");
        return;
    }
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->usage != BufferUsage::Vertex) {
        logging::error("gl", "that buffer is not a vertex buffer");
        m_vertexBindings[slot] = {};
        m_applied.verticesCurrent = false;
        return;
    }
    m_vertexBindings[slot] = {buffer.id, offset};
    m_applied.verticesCurrent = false;
}

void OpenGLDevice::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const Scope scope(*this);
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->usage != BufferUsage::Index) {
        logging::error("gl", "that buffer is not an index buffer");
        m_indexBinding = {};
        return;
    }
    m_indexBinding = {buffer.id, offset};
    m_indexType = type;
}

bool OpenGLDevice::bindVertexBuffers(const Pipeline& pipeline, uint32_t firstInstance,
                                     int32_t baseVertex) {
    uint32_t enabled = 0;
    for (const VertexAttribute& attribute : pipeline.attributes) {
        const VertexBinding& binding = m_vertexBindings[attribute.buffer];
        const Buffer* buffer = m_buffers.find(binding.buffer);
        if (!buffer) {
            logging::error("gl", "draw is missing a vertex buffer");
            return false;
        }
        const VertexBufferLayout& layout = pipeline.vertexBuffers[attribute.buffer];
        size_t offset = static_cast<size_t>(binding.offset) + attribute.offset;
        if (layout.perInstance) {
            offset += static_cast<size_t>(firstInstance) * layout.stride;
        } else if (baseVertex != 0) {
            const int64_t moved =
                static_cast<int64_t>(offset) + int64_t{baseVertex} * int64_t{layout.stride};
            if (moved < 0) {
                logging::error("gl", "vertex offset points before the vertex buffer");
                return false;
            }
            offset = static_cast<size_t>(moved);
        }

        const uint32_t location = attribute.location;
        enabled |= 1u << location;
        const BoundAttribute wanted{buffer->name, offset, layout.stride, attribute.format,
                                    layout.perInstance};
        if (m_applied.attributes[location] == wanted) continue;
        m_applied.attributes[location] = wanted;

        const bool isSigned = attribute.format == VertexFormat::Byte4Norm;
        const bool bytes = isSigned || attribute.format == VertexFormat::UByte4Norm;
        const GLenum type = isSigned ? GL_BYTE : bytes ? GL_UNSIGNED_BYTE : GL_FLOAT;
        m_gl.BindBuffer(GL_ARRAY_BUFFER, wanted.buffer);
        if (attribute.format == VertexFormat::UInt)
            m_gl.VertexAttribIPointer(location, 1, GL_UNSIGNED_INT,
                                      static_cast<GLsizei>(layout.stride),
                                      reinterpret_cast<const void*>(offset));
        else
            m_gl.VertexAttribPointer(
                location, componentCount(attribute.format), type, bytes ? GL_TRUE : GL_FALSE,
                static_cast<GLsizei>(layout.stride), reinterpret_cast<const void*>(offset));
        m_gl.VertexAttribDivisor(location, layout.perInstance ? 1 : 0);
    }

    for (uint32_t location = 0; location < kMaxVertexAttributes; ++location) {
        const uint32_t bit = 1u << location;
        const bool wanted = enabled & bit;
        const bool current = m_applied.enabledAttributes & bit;
        if (m_applied.attributesKnown && wanted == current) continue;
        if (wanted)
            m_gl.EnableVertexAttribArray(location);
        else
            m_gl.DisableVertexAttribArray(location);
    }
    m_applied.enabledAttributes = enabled;
    m_applied.attributesKnown = true;
    return true;
}

const OpenGLDevice::Pipeline* OpenGLDevice::prepareDraw(uint32_t firstInstance,
                                                        int32_t baseVertex) {
    const Pipeline* found = m_pipelines.find(m_pipeline);
    if (!m_inPass || !found) return nullptr;
    const Pipeline& pipeline = *found;

    if (m_applied.pipeline != m_pipeline) {
        const Pipeline* previous = m_pipelines.find(m_applied.pipeline);
        if (!previous || previous->program != pipeline.program) {
            m_gl.UseProgram(pipeline.program);
            m_applied.samplersCurrent = false;
        }
        applyState(pipeline, previous);
        m_applied.pipeline = m_pipeline;
        m_applied.baseInstance = -1;
        m_applied.verticesCurrent = false;
    }
    if (!m_applied.samplersCurrent) {
        bindSamplers(pipeline);
        m_applied.samplersCurrent = true;
    }
    if (!m_applied.buffersCurrent) {
        bindBuffers();
        m_applied.buffersCurrent = true;
    }
    if (!m_applied.verticesCurrent || m_applied.firstInstance != firstInstance ||
        m_applied.baseVertex != baseVertex) {
        if (!bindVertexBuffers(pipeline, firstInstance, baseVertex)) return nullptr;
        m_applied.baseVertex = baseVertex;
        m_applied.verticesCurrent = true;
        m_applied.firstInstance = firstInstance;
    }
    if (pipeline.baseInstance >= 0 && m_applied.baseInstance != firstInstance) {
        m_gl.Uniform1i(pipeline.baseInstance, static_cast<GLint>(firstInstance));
        m_applied.baseInstance = firstInstance;
    }
    return &pipeline;
}

void OpenGLDevice::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance) {
    const Scope scope(*this);
    const Pipeline* pipeline = prepareDraw(firstInstance, 0);
    if (!pipeline) return;
    m_gl.DrawArraysInstanced(drawMode(pipeline->topology), static_cast<GLint>(firstVertex),
                             static_cast<GLsizei>(vertexCount),
                             static_cast<GLsizei>(instanceCount));
}

void OpenGLDevice::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                               int32_t vertexOffset, uint32_t firstInstance) {
    const Scope scope(*this);
    const Buffer* indices = m_buffers.find(m_indexBinding.buffer);
    if (!indices) {
        logging::error("gl", "indexed draw without an index buffer");
        return;
    }
    const Pipeline* pipeline = prepareDraw(firstInstance, kWebGl ? vertexOffset : 0);
    if (!pipeline) return;

    const bool small = m_indexType == IndexType::Uint16;
    const size_t indexSize = small ? sizeof(uint16_t) : sizeof(uint32_t);
    const size_t offset = m_indexBinding.offset + static_cast<size_t>(firstIndex) * indexSize;
    if (m_applied.indexBuffer != indices->name) {
        m_gl.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, indices->name);
        m_applied.indexBuffer = indices->name;
    }
    if constexpr (kWebGl) {
        m_gl.DrawElementsInstanced(drawMode(pipeline->topology), static_cast<GLsizei>(indexCount),
                                   small ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT,
                                   reinterpret_cast<const void*>(offset),
                                   static_cast<GLsizei>(instanceCount));
        return;
    }
    m_gl.DrawElementsInstancedBaseVertex(
        drawMode(pipeline->topology), static_cast<GLsizei>(indexCount),
        small ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT, reinterpret_cast<const void*>(offset),
        static_cast<GLsizei>(instanceCount), vertexOffset);
}

bool OpenGLDevice::isLost() const {
    return false;
}

bool OpenGLDevice::endFrame() {
    const Scope scope(*this);
    if (!m_recording) return false;
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    writeTimestamp(m_spans[m_frameIndex].close());
    m_recording = false;
    const uint32_t finished = m_frameIndex;
    m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
    if (m_headless) {
        if (!kWebGl) m_frameFences[finished] = m_gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        m_gl.Flush();
        m_frameEnded.notify_all();
        return true;
    }
    const auto width = static_cast<GLint>(m_width);
    const auto height = static_cast<GLint>(m_height);
    m_gl.BindFramebuffer(GL_READ_FRAMEBUFFER, m_framebuffer);
    m_gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    m_gl.Disable(GL_SCISSOR_TEST);
    m_gl.BlitFramebuffer(0, 0, width, height, 0, height, width, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    if (!kWebGl) m_frameFences[finished] = m_gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    m_context->swapBuffers();
    if (m_pendingVsync) {
        m_context->setVsync(*m_pendingVsync);
        m_pendingVsync.reset();
    }
    m_frameEnded.notify_all();
    return true;
}

} // namespace stratus::opengl
