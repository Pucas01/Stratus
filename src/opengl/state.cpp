#include "opengl/device.h"
#include "stratus/log.h"

namespace stratus::opengl {
namespace {

constexpr GLenum kDepthClamp = 0x864F;

constexpr std::array<GLenum, 10> kBlendFactors{GL_ZERO,      GL_ONE,
                                               GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR,
                                               GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
                                               GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR,
                                               GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA};

constexpr std::array<GLenum, 5> kBlendOps{GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT,
                                          GL_MIN, GL_MAX};

constexpr std::array<GLenum, 8> kCompareOps{GL_NEVER,   GL_LESS,     GL_EQUAL,  GL_LEQUAL,
                                            GL_GREATER, GL_NOTEQUAL, GL_GEQUAL, GL_ALWAYS};

constexpr std::array<GLenum, 6> kStencilOps{GL_KEEP, GL_ZERO, GL_REPLACE,
                                            GL_INCR, GL_DECR, GL_INVERT};

template <typename Table, typename Value> GLenum lookup(const Table& table, Value value) {
    return table[static_cast<size_t>(value)];
}

GLboolean writes(uint8_t mask, uint8_t channel) {
    return mask & channel ? GL_TRUE : GL_FALSE;
}

} // namespace

void OpenGLDevice::applyState(const Pipeline& pipeline, const Pipeline* previous) {
    const auto toggle = [this](GLenum capability, bool enabled) {
        if (enabled)
            m_gl.Enable(capability);
        else
            m_gl.Disable(capability);
    };

#if !defined(__ANDROID__) && !defined(__EMSCRIPTEN__)
    if (!m_es && (!previous || previous->fill != pipeline.fill))
        m_gl.PolygonMode(GL_FRONT_AND_BACK,
                         pipeline.fill == FillMode::Wireframe ? GL_LINE : GL_FILL);
#endif
    const size_t blendTargets = kWebGl ? 1 : pipeline.targets.size();
    for (GLuint i = 0; i < blendTargets; ++i) {
        const BlendState& blend = pipeline.targets[i].blend;
        const uint8_t mask = pipeline.targets[i].writeMask;
        const ColorTarget* old =
            previous && i < previous->targets.size() ? &previous->targets[i] : nullptr;
        if (!old || old->blend.enabled != blend.enabled) {
            if constexpr (kWebGl)
                toggle(GL_BLEND, blend.enabled);
            else if (blend.enabled)
                m_gl.Enablei(GL_BLEND, i);
            else
                m_gl.Disablei(GL_BLEND, i);
        }
        if (!old || old->blend.srcColor != blend.srcColor ||
            old->blend.dstColor != blend.dstColor || old->blend.srcAlpha != blend.srcAlpha ||
            old->blend.dstAlpha != blend.dstAlpha) {
            const GLenum srcColor = lookup(kBlendFactors, blend.srcColor);
            const GLenum dstColor = lookup(kBlendFactors, blend.dstColor);
            const GLenum srcAlpha = lookup(kBlendFactors, blend.srcAlpha);
            const GLenum dstAlpha = lookup(kBlendFactors, blend.dstAlpha);
            if constexpr (kWebGl)
                m_gl.BlendFuncSeparate(srcColor, dstColor, srcAlpha, dstAlpha);
            else
                m_gl.BlendFuncSeparatei(i, srcColor, dstColor, srcAlpha, dstAlpha);
        }
        if (!old || old->blend.colorOp != blend.colorOp || old->blend.alphaOp != blend.alphaOp) {
            const GLenum colorOp = lookup(kBlendOps, blend.colorOp);
            const GLenum alphaOp = lookup(kBlendOps, blend.alphaOp);
            if constexpr (kWebGl)
                m_gl.BlendEquationSeparate(colorOp, alphaOp);
            else
                m_gl.BlendEquationSeparatei(i, colorOp, alphaOp);
        }
        if (!old || old->writeMask != mask) {
            const GLboolean red = writes(mask, kColorRed);
            const GLboolean green = writes(mask, kColorGreen);
            const GLboolean blue = writes(mask, kColorBlue);
            const GLboolean alpha = writes(mask, kColorAlpha);
            if constexpr (kWebGl)
                m_gl.ColorMask(red, green, blue, alpha);
            else
                m_gl.ColorMaski(i, red, green, blue, alpha);
        }
    }

    if (m_hasDepthClamp && (!previous || previous->depthClip != pipeline.depthClip))
        toggle(kDepthClamp, !pipeline.depthClip);
    const DepthState& depth = pipeline.depth;
    if (!previous || previous->depth.test != depth.test) toggle(GL_DEPTH_TEST, depth.test);
    if (!previous || previous->depth.compare != depth.compare)
        m_gl.DepthFunc(lookup(kCompareOps, depth.compare));
    if (!previous || previous->depth.write != depth.write)
        m_gl.DepthMask(depth.write ? GL_TRUE : GL_FALSE);

    if (!previous || previous->depth.bias != depth.bias ||
        previous->depth.slopeBias != depth.slopeBias) {
        const bool biased = depth.bias != 0.0f || depth.slopeBias != 0.0f;
        toggle(GL_POLYGON_OFFSET_FILL, biased);
#if defined(GL_POLYGON_OFFSET_LINE)
        if (!m_es) toggle(GL_POLYGON_OFFSET_LINE, biased);
#endif
        m_gl.PolygonOffset(depth.slopeBias, depth.bias);
    }

    const StencilState& stencil = pipeline.stencil;
    const StencilState* old = previous ? &previous->stencil : nullptr;
    if (!old || old->enabled != stencil.enabled) toggle(GL_STENCIL_TEST, stencil.enabled);
    if (!old || old->compare != stencil.compare || old->readMask != stencil.readMask)
        m_gl.StencilFunc(lookup(kCompareOps, stencil.compare), m_stencilReference,
                         stencil.readMask);
    if (!old || old->fail != stencil.fail || old->depthFail != stencil.depthFail ||
        old->pass != stencil.pass)
        m_gl.StencilOp(lookup(kStencilOps, stencil.fail), lookup(kStencilOps, stencil.depthFail),
                       lookup(kStencilOps, stencil.pass));
    if (!old || old->writeMask != stencil.writeMask) m_gl.StencilMask(stencil.writeMask);

    if (!previous || previous->cull != pipeline.cull) {
        toggle(GL_CULL_FACE, pipeline.cull != CullMode::None);
        m_gl.CullFace(pipeline.cull == CullMode::Front ? GL_FRONT : GL_BACK);
    }
    if (!previous) m_gl.FrontFace(GL_CW);
}

void OpenGLDevice::attachDepthStencil(TextureHandle texture, uint32_t width, uint32_t height) {
    GLuint name = 0;
    const Texture* found = m_textures.find(texture.id);
    if (found && found->depth && found->width == width && found->height == height)
        name = found->name;
    else if (texture)
        logging::error("gl", "depth texture is missing or does not match the target size");

    const Texture* colorTarget = m_target ? m_textures.find(m_target) : nullptr;
    const uint32_t samples = colorTarget ? colorTarget->shape.samples : 1;
    if (name && found->shape.samples != samples) {
        logging::error("gl", "depth texture has other samples than the target");
        name = 0;
    }

    m_gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
    if (name) {
        const GLenum attachment = found->shape.format == TextureFormat::Depth32F
                                      ? GL_DEPTH_ATTACHMENT
                                      : GL_DEPTH_STENCIL_ATTACHMENT;
        attach(GL_FRAMEBUFFER, attachment, found->target, name);
    }
    m_passHasDepth = name != 0;
    m_depthTarget = name ? texture.id : 0;
}

void OpenGLDevice::setStencilReference(uint8_t reference) {
    const Scope scope(*this);
    if (m_stencilReference != reference) m_applied.pipeline = 0;
    m_stencilReference = reference;
}

} // namespace stratus::opengl
