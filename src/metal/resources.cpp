#include "metal/device.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <algorithm>
#include <cstring>

namespace stratus::metal {
namespace {

constexpr float kMaxAnisotropy = 16.0f;

constexpr std::array<MTL::BlendFactor, 10> kBlendFactors{MTL::BlendFactorZero,
                                                         MTL::BlendFactorOne,
                                                         MTL::BlendFactorSourceColor,
                                                         MTL::BlendFactorOneMinusSourceColor,
                                                         MTL::BlendFactorSourceAlpha,
                                                         MTL::BlendFactorOneMinusSourceAlpha,
                                                         MTL::BlendFactorDestinationColor,
                                                         MTL::BlendFactorOneMinusDestinationColor,
                                                         MTL::BlendFactorDestinationAlpha,
                                                         MTL::BlendFactorOneMinusDestinationAlpha};

constexpr std::array<MTL::BlendOperation, 5> kBlendOps{
    MTL::BlendOperationAdd, MTL::BlendOperationSubtract, MTL::BlendOperationReverseSubtract,
    MTL::BlendOperationMin, MTL::BlendOperationMax};

constexpr std::array<MTL::CompareFunction, 8> kCompareOps{
    MTL::CompareFunctionNever,        MTL::CompareFunctionLess,    MTL::CompareFunctionEqual,
    MTL::CompareFunctionLessEqual,    MTL::CompareFunctionGreater, MTL::CompareFunctionNotEqual,
    MTL::CompareFunctionGreaterEqual, MTL::CompareFunctionAlways};

constexpr std::array<MTL::StencilOperation, 6> kStencilOps{
    MTL::StencilOperationKeep,           MTL::StencilOperationZero,
    MTL::StencilOperationReplace,        MTL::StencilOperationIncrementClamp,
    MTL::StencilOperationDecrementClamp, MTL::StencilOperationInvert};

constexpr std::array<MTL::PrimitiveType, 5> kPrimitives{
    MTL::PrimitiveTypeTriangle, MTL::PrimitiveTypeTriangleStrip, MTL::PrimitiveTypeLine,
    MTL::PrimitiveTypeLineStrip, MTL::PrimitiveTypePoint};

constexpr std::array<MTL::CullMode, 3> kCullModes{MTL::CullModeNone, MTL::CullModeFront,
                                                  MTL::CullModeBack};

template <typename Table, typename Value> auto lookup(const Table& table, Value value) {
    return table[static_cast<size_t>(value)];
}

MTL::ColorWriteMask writeMask(uint8_t mask) {
    MTL::ColorWriteMask result = MTL::ColorWriteMaskNone;
    if (mask & kColorRed) result |= MTL::ColorWriteMaskRed;
    if (mask & kColorGreen) result |= MTL::ColorWriteMaskGreen;
    if (mask & kColorBlue) result |= MTL::ColorWriteMaskBlue;
    if (mask & kColorAlpha) result |= MTL::ColorWriteMaskAlpha;
    return result;
}

MTL::VertexFormat vertexFormat(VertexFormat format) {
    switch (format) {
        case VertexFormat::Float: return MTL::VertexFormatFloat;
        case VertexFormat::Float2: return MTL::VertexFormatFloat2;
        case VertexFormat::Float3: return MTL::VertexFormatFloat3;
        case VertexFormat::Float4: return MTL::VertexFormatFloat4;
        case VertexFormat::UByte4Norm: return MTL::VertexFormatUChar4Normalized;
        case VertexFormat::UInt: return MTL::VertexFormatUInt;
        case VertexFormat::Byte4Norm: return MTL::VertexFormatChar4Normalized;
    }
    return MTL::VertexFormatInvalid;
}

MTL::SamplerAddressMode addressMode(AddressMode mode) {
    switch (mode) {
        case AddressMode::Repeat: return MTL::SamplerAddressModeRepeat;
        case AddressMode::MirroredRepeat: return MTL::SamplerAddressModeMirrorRepeat;
        default: return MTL::SamplerAddressModeClampToEdge;
    }
}

MTL::SamplerMinMagFilter filter(Filter value) {
    return value == Filter::Linear ? MTL::SamplerMinMagFilterLinear
                                   : MTL::SamplerMinMagFilterNearest;
}

NS::String* string(const char* text) {
    return NS::String::string(text, NS::UTF8StringEncoding);
}

} // namespace

BufferHandle MetalDevice::allocateBuffer(size_t size, BufferUsage usage, bool transient) {
    Buffer buffer;
    buffer.handle = own(m_device->newBuffer(size, MTL::ResourceStorageModeShared));
    if (!check(buffer.handle.get(), nullptr, "newBuffer")) return {};
    buffer.usage = usage;
    buffer.size = size;
    buffer.transient = transient;

    const uint32_t id = m_nextId++;
    m_buffers.emplace(id, std::move(buffer));
    return {id};
}

BufferHandle MetalDevice::makeBuffer(const BufferDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (desc.data.empty()) {
        logging::error("metal", "buffer is empty");
        return {};
    }
    const BufferHandle handle = allocateBuffer(desc.data.size(), desc.usage, false);
    if (!handle) return {};
    std::memcpy(m_buffers.at(handle.id).handle->contents(), desc.data.data(), desc.data.size());
    return handle;
}

bool MetalDevice::updateBuffer(BufferHandle buffer, uint32_t offset,
                               std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.transient || data.empty() ||
        offset > found->second.size || data.size() > found->second.size - offset) {
        logging::error("metal", "buffer update is out of range");
        return false;
    }
    std::memcpy(static_cast<std::byte*>(found->second.handle->contents()) + offset, data.data(),
                data.size());
    return true;
}

BufferSlice MetalDevice::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (!m_recording || data.empty()) {
        logging::error("metal", "transient data needs a frame and at least one byte");
        return {};
    }
    const size_t padding = usage == BufferUsage::Uniform ? kMaxUniformBytes : 0;
    const BufferSlice slice =
        m_transient[m_frameIndex].reserve(usage, data.size(), [&](size_t capacity) {
            return allocateBuffer(capacity + padding, usage, true);
        });
    if (!slice) return {};
    auto* contents = static_cast<std::byte*>(m_buffers.at(slice.buffer.id).handle->contents());
    std::memcpy(contents + slice.offset, data.data(), data.size());
    return slice;
}

SamplerHandle MetalDevice::createSampler(const SamplerDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto info = own(MTL::SamplerDescriptor::alloc()->init());
    info->setMinFilter(filter(desc.minFilter));
    info->setMagFilter(filter(desc.magFilter));
    info->setMipFilter(desc.mipFilter == Filter::Linear ? MTL::SamplerMipFilterLinear
                                                        : MTL::SamplerMipFilterNearest);
    info->setSAddressMode(addressMode(desc.addressU));
    info->setTAddressMode(addressMode(desc.addressV));
    info->setRAddressMode(MTL::SamplerAddressModeClampToEdge);
    info->setMaxAnisotropy(
        static_cast<NS::UInteger>(std::clamp(desc.maxAnisotropy, 1.0f, kMaxAnisotropy)));
    info->setLodMinClamp(desc.minLod);
    info->setLodMaxClamp(desc.maxLod);
    if (__builtin_available(macOS 26.0, iOS 26.0, *)) info->setLodBias(desc.lodBias);

    auto sampler = own(m_device->newSamplerState(info.get()));
    if (!check(sampler.get(), nullptr, "newSamplerState")) return {};
    const uint32_t id = m_nextId++;
    m_samplers.emplace(id, std::move(sampler));
    return {id};
}

ShaderHandle MetalDevice::createShader(const ShaderDesc& desc) {
    const AutoreleasePool pool;
    if (desc.code.empty() || desc.code.size() % sizeof(uint32_t) != 0) {
        logging::error("metal", "shader code is not SPIR-V");
        return {};
    }
    Translation translation;
    if (!translate(desc, TARGET_OS_IPHONE != 0, m_limits.textureSlots, translation)) return {};

    NS::Error* error = nullptr;
    const auto options = own(MTL::CompileOptions::alloc()->init());
    const auto library =
        own(m_device->newLibrary(string(translation.source.c_str()), options.get(), &error));
    if (!check(library.get(), error, "shader compile")) return {};
    auto function = own(library->newFunction(string(translation.entryPoint.c_str())));
    if (!check(function.get(), nullptr, "the shader has no such entry point")) return {};

    const std::lock_guard lock(m_mutex);
    const uint32_t id = m_nextId++;
    m_shaders.emplace(id, Shader{std::move(function), desc.stage});
    return {id};
}

PipelineHandle MetalDevice::makePipeline(const PipelineDesc& desc) {
    const AutoreleasePool pool;
    NS::SharedPtr<MTL::Function> vertex;
    NS::SharedPtr<MTL::Function> fragment;
    {
        const std::lock_guard lock(m_mutex);
        const auto first = m_shaders.find(desc.vertex.id);
        const auto second = m_shaders.find(desc.fragment.id);
        if (first == m_shaders.end() || second == m_shaders.end() ||
            first->second.stage != ShaderStage::Vertex ||
            second->second.stage != ShaderStage::Fragment) {
            logging::error("metal", "pipeline needs a vertex and a fragment shader");
            return {};
        }
        vertex = first->second.function;
        fragment = second->second.function;
    }
    if (m_headless && !desc.colorFormat) {
        logging::error("metal", "a headless pipeline needs a color format");
        return {};
    }

    Pipeline pipeline;
    if (!resolvePipelineLayout(desc, "metal", pipeline.layout)) return {};
    if (!validSamples(desc.samples, sampleCounts(), "metal")) return {};
    if (!validVertexLayout(desc)) {
        logging::error("metal", "pipeline vertex layout is invalid");
        return {};
    }

    const auto info = own(MTL::RenderPipelineDescriptor::alloc()->init());
    info->setVertexFunction(vertex.get());
    if (desc.name) info->setLabel(NS::String::string(desc.name, NS::UTF8StringEncoding));
    info->setFragmentFunction(fragment.get());
    info->setRasterSampleCount(desc.samples);

    MTL::VertexDescriptor* vertices = MTL::VertexDescriptor::vertexDescriptor();
    for (const VertexAttribute& attribute : desc.attributes) {
        MTL::VertexAttributeDescriptor* out = vertices->attributes()->object(attribute.location);
        out->setFormat(vertexFormat(attribute.format));
        out->setOffset(attribute.offset);
        out->setBufferIndex(kVertexBufferBase + attribute.buffer);

        const VertexBufferLayout& source = desc.vertexBuffers[attribute.buffer];
        MTL::VertexBufferLayoutDescriptor* layout =
            vertices->layouts()->object(kVertexBufferBase + attribute.buffer);
        layout->setStride(source.stride);
        layout->setStepFunction(source.perInstance ? MTL::VertexStepFunctionPerInstance
                                                   : MTL::VertexStepFunctionPerVertex);
    }
    info->setVertexDescriptor(vertices);

    for (uint32_t i = 0; i < pipeline.layout.colorCount; ++i) {
        const BlendState& blend = i == 0 ? desc.blend : desc.extraTargets[i - 1].blend;
        const uint8_t mask = i == 0 ? desc.colorWriteMask : desc.extraTargets[i - 1].writeMask;
        MTL::RenderPipelineColorAttachmentDescriptor* color = info->colorAttachments()->object(i);
        color->setPixelFormat(pipeline.layout.window ? kWindowFormat
                                                     : pixelFormat(pipeline.layout.colors[i]));
        color->setBlendingEnabled(blend.enabled);
        color->setSourceRGBBlendFactor(lookup(kBlendFactors, blend.srcColor));
        color->setDestinationRGBBlendFactor(lookup(kBlendFactors, blend.dstColor));
        color->setRgbBlendOperation(lookup(kBlendOps, blend.colorOp));
        color->setSourceAlphaBlendFactor(lookup(kBlendFactors, blend.srcAlpha));
        color->setDestinationAlphaBlendFactor(lookup(kBlendFactors, blend.dstAlpha));
        color->setAlphaBlendOperation(lookup(kBlendOps, blend.alphaOp));
        color->setWriteMask(writeMask(mask));
    }
    if (pipeline.layout.hasDepth) {
        info->setDepthAttachmentPixelFormat(pixelFormat(pipeline.layout.depth));
        if (pipeline.layout.depth == TextureFormat::DepthStencil)
            info->setStencilAttachmentPixelFormat(pixelFormat(pipeline.layout.depth));
    }

    NS::Error* error = nullptr;
    pipeline.state = own(m_device->newRenderPipelineState(info.get(), &error));
    if (!check(pipeline.state.get(), error, "newRenderPipelineState")) return {};

    const auto depth = own(MTL::DepthStencilDescriptor::alloc()->init());
    depth->setDepthCompareFunction(desc.depth.test ? lookup(kCompareOps, desc.depth.compare)
                                                   : MTL::CompareFunctionAlways);
    depth->setDepthWriteEnabled(desc.depth.test && desc.depth.write);
    if (desc.stencil.enabled) {
        const auto stencil = own(MTL::StencilDescriptor::alloc()->init());
        stencil->setStencilFailureOperation(lookup(kStencilOps, desc.stencil.fail));
        stencil->setDepthFailureOperation(lookup(kStencilOps, desc.stencil.depthFail));
        stencil->setDepthStencilPassOperation(lookup(kStencilOps, desc.stencil.pass));
        stencil->setStencilCompareFunction(lookup(kCompareOps, desc.stencil.compare));
        stencil->setReadMask(desc.stencil.readMask);
        stencil->setWriteMask(desc.stencil.writeMask);
        depth->setFrontFaceStencil(stencil.get());
        depth->setBackFaceStencil(stencil.get());
    }
    pipeline.depthStencil = own(m_device->newDepthStencilState(depth.get()));
    if (!check(pipeline.depthStencil.get(), nullptr, "newDepthStencilState")) return {};

    pipeline.vertexSlots = vertexSlots(desc);
    pipeline.primitive = lookup(kPrimitives, desc.topology);
    pipeline.cull = lookup(kCullModes, desc.cull);
    pipeline.fill =
        desc.fill == FillMode::Wireframe ? MTL::TriangleFillModeLines : MTL::TriangleFillModeFill;
    pipeline.depthClip = desc.depthClip ? MTL::DepthClipModeClip : MTL::DepthClipModeClamp;
    pipeline.depthBias = desc.depth.bias;
    pipeline.slopeBias = desc.depth.slopeBias;

    const std::lock_guard lock(m_mutex);
    const uint32_t id = m_nextId++;
    m_pipelines.emplace(id, std::move(pipeline));
    return {id};
}

void MetalDevice::destroy(BufferHandle buffer) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.transient) return;
    m_buffers.erase(found);
    m_dirty = true;
}

void MetalDevice::destroy(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    m_textures.erase(texture.id);
    m_dirty = true;
}

void MetalDevice::destroy(SamplerHandle sampler) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    m_samplers.erase(sampler.id);
    m_dirty = true;
}

void MetalDevice::destroy(ShaderHandle shader) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    m_shaders.erase(shader.id);
}

void MetalDevice::destroy(PipelineHandle pipeline) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    m_pipelines.erase(pipeline.id);
}

void MetalDevice::destroy(ReadbackHandle readback) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    m_readbacks.erase(readback.id);
}

} // namespace stratus::metal
