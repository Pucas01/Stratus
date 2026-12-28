#include "metal/device.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <algorithm>
#include <array>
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

template <typename Descriptor>
void attachArchive(Descriptor* descriptor, MTL::BinaryArchive* archive) {
    if (!archive) return;
    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        NS::Object* object = archive;
        descriptor->setBinaryArchives(NS::Array::array(&object, 1));
    }
}

} // namespace

BufferHandle MetalDevice::allocateBuffer(size_t size, BufferUsage usage, bool transient,
                                         MTL::ResourceOptions options) {
    Buffer buffer;
    buffer.handle = own(m_device->newBuffer(size, options));
    if (!check(buffer.handle.get(), nullptr, "newBuffer")) return {};
    buffer.usage = usage;
    buffer.size = size;
    buffer.transient = transient;

    return {m_buffers.insert(std::move(buffer))};
}

MetalDevice::BufferBinding MetalDevice::stageUpload(std::span<const std::byte> data,
                                                    size_t zeroBytes) {
    const size_t size = data.empty() ? zeroBytes : data.size();
    const BufferSlice slice =
        m_staging[m_frameIndex].reserve(BufferUsage::Storage, size, [&](size_t capacity) {
            return allocateBuffer(capacity, BufferUsage::Storage, true,
                                  MTL::ResourceStorageModeShared);
        });
    if (!slice) return {};
    MTL::Buffer* staging = m_buffers.find(slice.buffer.id)->handle.get();
    std::byte* dst = static_cast<std::byte*>(staging->contents()) + slice.offset;
    if (data.empty())
        std::memset(dst, 0, size);
    else
        std::memcpy(dst, data.data(), size);
    return {slice.buffer.id, slice.offset, staging};
}

bool MetalDevice::uploadBuffer(MTL::Buffer* dest, uint32_t offset,
                               std::span<const std::byte> data) {
    const bool aligned = offset % 4 == 0 && data.size() % 4 == 0;
    const auto recordCopyBytes = [&](MTL::ComputeCommandEncoder* encoder, MTL::Buffer* src,
                                     NS::UInteger srcOffset) {
        const std::array<uint32_t, 2> range{offset, static_cast<uint32_t>(data.size())};
        encoder->setBuffer(src, srcOffset, 0);
        encoder->setBuffer(dest, 0, 1);
        encoder->setBytes(range.data(), sizeof(range), 2);
        encoder->dispatchThreadgroups(MTL::Size::Make((data.size() + 63) / 64, 1, 1),
                                      MTL::Size::Make(64, 1, 1));
    };

    if (m_recording && !m_encoder) {
        const BufferBinding staging = stageUpload(data);
        if (!staging.handle) return false;
        if (aligned) {
            MTL::BlitCommandEncoder* encoder = ensureBlitEncoder();
            if (!encoder) return false;
            encoder->copyFromBuffer(staging.handle, staging.offset, dest, offset, data.size());
            return true;
        }
        MTL::ComputeCommandEncoder* encoder = ensureComputeEncoder(m_copyBytes.get());
        if (!encoder) return false;
        recordCopyBytes(encoder, staging.handle, staging.offset);
        m_encodedComputeBuffers[0] = nullptr;
        m_encodedComputeBuffers[1] = nullptr;
        m_dirtyCompute.markAll();
        return true;
    }

    const auto staging =
        own(m_device->newBuffer(data.data(), data.size(), MTL::ResourceStorageModeShared));
    if (!check(staging.get(), nullptr, "newBuffer")) return false;
    if (aligned) {
        return submitOnce(
            [&](MTL::BlitCommandEncoder* encoder) {
                encoder->copyFromBuffer(staging.get(), 0, dest, offset, data.size());
            },
            false, data.size());
    }

    if (!flushUploads(false)) return false;
    MTL::CommandBuffer* commands = m_queue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = commands->computeCommandEncoder();
    if (!check(encoder, nullptr, "computeCommandEncoder")) return false;
    encoder->setComputePipelineState(m_copyBytes.get());
    recordCopyBytes(encoder, staging.get(), 0);
    encoder->endEncoding();
    watch(commands, "upload");
    commands->commit();
    return true;
}

template <typename Descriptor> void MetalDevice::recordArchive(Descriptor* descriptor) {
    if (!m_binaryArchive) return;
    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        const std::lock_guard lock(m_mutex);
        NS::Error* error = nullptr;
        bool added = false;
        if constexpr (std::is_same_v<Descriptor, MTL::RenderPipelineDescriptor>)
            added = m_binaryArchive->addRenderPipelineFunctions(descriptor, &error);
        else
            added = m_binaryArchive->addComputePipelineFunctions(descriptor, &error);
        if (added) m_archiveDirty = true;
    }
}

BufferHandle MetalDevice::makeBuffer(const BufferDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (desc.data.empty()) {
        logging::error("metal", "buffer is empty");
        return {};
    }
    const BufferHandle handle =
        allocateBuffer(desc.data.size(), desc.usage, false, MTL::ResourceStorageModePrivate);
    if (!handle) return {};
    if (!uploadBuffer(m_buffers.find(handle.id)->handle.get(), 0, desc.data)) {
        m_buffers.erase(handle.id);
        return {};
    }
    return handle;
}

bool MetalDevice::updateBuffer(BufferHandle buffer, uint32_t offset,
                               std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->transient || data.empty() || offset > found->size ||
        data.size() > found->size - offset) {
        logging::error("metal", "buffer update is out of range");
        return false;
    }
    return uploadBuffer(found->handle.get(), offset, data);
}

BufferSlice MetalDevice::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || data.empty()) {
        logging::error("metal", "transient data needs a frame and at least one byte");
        return {};
    }
    const size_t padding = usage == BufferUsage::Uniform ? kMaxUniformBytes : 0;
    const BufferSlice slice =
        m_transient[m_frameIndex].reserve(usage, data.size(), [&](size_t capacity) {
            const AutoreleasePool pool;
            return allocateBuffer(capacity + padding, usage, true, MTL::ResourceStorageModeShared);
        });
    if (!slice) return {};
    auto* contents = static_cast<std::byte*>(m_buffers.find(slice.buffer.id)->handle->contents());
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
    return {m_samplers.insert(std::move(sampler))};
}

ShaderHandle MetalDevice::createShader(const ShaderDesc& desc) {
    const AutoreleasePool pool;
    if (desc.code.empty() || desc.code.size() % sizeof(uint32_t) != 0) {
        logging::error("metal", "shader code is not SPIR-V");
        return {};
    }
    Translation translation;
    if (!translate(desc, TARGET_OS_IPHONE != 0, m_limits.textureSlots,
                   m_limits.storageTextureSlots, m_limits.rayQuery, translation))
        return {};

    NS::Error* error = nullptr;
    const auto options = own(MTL::CompileOptions::alloc()->init());
    if (__builtin_available(macOS 13.0, iOS 16.0, *))
        options->setLanguageVersion(MTL::LanguageVersion3_0);
    else if (__builtin_available(macOS 12.0, iOS 15.0, *))
        options->setLanguageVersion(MTL::LanguageVersion2_4);
    const auto library =
        own(m_device->newLibrary(metalString(translation.source.c_str()), options.get(), &error));
    if (!check(library.get(), error, "shader compile")) return {};
    auto function = own(library->newFunction(metalString(translation.entryPoint.c_str())));
    if (!check(function.get(), nullptr, "the shader has no such entry point")) return {};

    const std::lock_guard lock(m_mutex);
    return {m_shaders.insert(Shader{std::move(function), desc.stage, translation.used,
                                    translation.localSizeX, translation.localSizeY,
                                    translation.localSizeZ})};
}

PipelineHandle MetalDevice::createPipeline(const PipelineDesc& desc) {
    const AutoreleasePool pool;
    NS::SharedPtr<MTL::Function> vertex;
    NS::SharedPtr<MTL::Function> fragment;
    ResourceMask vertexMask{};
    ResourceMask fragmentMask{};
    {
        const std::lock_guard lock(m_mutex);
        const Shader* first = m_shaders.find(desc.vertex.id);
        const Shader* second = m_shaders.find(desc.fragment.id);
        if (!first || !second || first->stage != ShaderStage::Vertex ||
            second->stage != ShaderStage::Fragment) {
            logging::error("metal", "pipeline needs a vertex and a fragment shader");
            return {};
        }
        vertex = first->function;
        fragment = second->function;
        vertexMask = first->used;
        fragmentMask = second->used;
    }
    if (m_headless && !desc.colorFormat) {
        logging::error("metal", "a headless pipeline needs a color format");
        return {};
    }

    Pipeline pipeline;
    if (!resolvePipelineLayout(desc, "metal", pipeline.layout)) return {};
    if (!validSamples(desc.samples, m_sampleCounts, "metal")) return {};
    if (!validVertexLayout(desc)) {
        logging::error("metal", "pipeline vertex layout is invalid");
        return {};
    }

    const auto info = own(MTL::RenderPipelineDescriptor::alloc()->init());
    info->setVertexFunction(vertex.get());
    if (desc.name) info->setLabel(metalString(desc.name));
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

    bool hasColorWrite = false;
    for (uint32_t i = 0; i < pipeline.layout.colorCount; ++i) {
        const BlendState& blend = i == 0 ? desc.blend : desc.extraTargets[i - 1].blend;
        const uint8_t mask = i == 0 ? desc.colorWriteMask : desc.extraTargets[i - 1].writeMask;
        if (mask != 0) hasColorWrite = true;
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
    attachArchive(info.get(), m_binaryArchive.get());

    NS::Error* error = nullptr;
    pipeline.state = own(m_device->newRenderPipelineState(info.get(), &error));
    if (!check(pipeline.state.get(), error, "newRenderPipelineState")) return {};
    if (hasColorWrite) recordArchive(info.get());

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

    pipeline.vertexMask = vertexMask;
    pipeline.fragmentMask = fragmentMask;
    pipeline.vertexSlots = vertexSlots(desc);
    pipeline.primitive = lookup(kPrimitives, desc.topology);
    pipeline.cull = lookup(kCullModes, desc.cull);
    pipeline.fill =
        desc.fill == FillMode::Wireframe ? MTL::TriangleFillModeLines : MTL::TriangleFillModeFill;
    pipeline.depthClip = desc.depthClip ? MTL::DepthClipModeClip : MTL::DepthClipModeClamp;
    pipeline.depthBias = desc.depth.bias;
    pipeline.slopeBias = desc.depth.slopeBias;

    const std::lock_guard lock(m_mutex);
    return {m_pipelines.insert(std::move(pipeline))};
}

PipelineHandle MetalDevice::createComputePipeline(const ComputePipelineDesc& desc) {
    const AutoreleasePool pool;
    NS::SharedPtr<MTL::Function> function;
    ResourceMask used{};
    MTL::Size threadgroupSize{1, 1, 1};
    {
        const std::lock_guard lock(m_mutex);
        const Shader* found = m_shaders.find(desc.shader.id);
        if (!found || found->stage != ShaderStage::Compute) {
            logging::error("metal", "compute pipeline needs a compute shader");
            return {};
        }
        function = found->function;
        used = found->used;
        threadgroupSize =
            MTL::Size::Make(found->localSizeX, found->localSizeY, found->localSizeZ);
    }

    const auto info = own(MTL::ComputePipelineDescriptor::alloc()->init());
    info->setComputeFunction(function.get());
    if (desc.name) info->setLabel(metalString(desc.name));
    attachArchive(info.get(), m_binaryArchive.get());

    NS::Error* error = nullptr;
    Pipeline pipeline;
    pipeline.compute = true;
    pipeline.computeMask = used;
    pipeline.threadgroupSize = threadgroupSize;
    pipeline.computeState =
        own(m_device->newComputePipelineState(info.get(), MTL::PipelineOptionNone, nullptr, &error));
    if (!check(pipeline.computeState.get(), error, "newComputePipelineState")) return {};
    recordArchive(info.get());

    const std::lock_guard lock(m_mutex);
    return {m_pipelines.insert(std::move(pipeline))};
}

void MetalDevice::destroy(BufferHandle buffer) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const Buffer* found = m_buffers.find(buffer.id);
    if (!found || found->transient) return;
    if (m_indexBuffer.id == buffer.id) m_indexBuffer = {};
    uint32_t dirtyVertex = 0;
    uint32_t dirtyStorage = 0;
    uint32_t dirtyUniform = 0;
    for (uint32_t slot = 0; slot < kMaxVertexBuffers; ++slot) {
        if (m_vertexBuffers[slot].id == buffer.id) {
            m_vertexBuffers[slot] = {};
            m_vertexSlots &= ~(1u << slot);
            dirtyVertex |= 1u << slot;
        }
    }
    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot) {
        if (m_boundBuffers[slot].id == buffer.id) {
            m_boundBuffers[slot] = {};
            dirtyStorage |= 1u << slot;
        }
    }
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
        if (m_boundUniforms[slot].id == buffer.id) {
            m_boundUniforms[slot] = {};
            dirtyUniform |= 1u << slot;
        }
    }
    m_buffers.erase(buffer.id);
    if (dirtyStorage) markDirty(&DirtyMask::storageBuffers, dirtyStorage);
    if (dirtyUniform) markDirty(&DirtyMask::uniformBuffers, dirtyUniform);
    m_dirtyVertexBuffers |= dirtyVertex;
}

void MetalDevice::destroy(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    uint32_t dirtyTex = 0;
    for (uint32_t slot = 0; slot < kMaxTextureSlots; ++slot) {
        if (m_boundTextures[slot] == texture.id) {
            m_boundTextures[slot] = 0;
            dirtyTex |= 1u << slot;
        }
    }
    uint32_t dirtyStorage = 0;
    for (uint32_t slot = 0; slot < kMaxStorageTextureSlots; ++slot) {
        if (m_boundStorageTextures[slot].texture == texture.id) {
            m_boundStorageTextures[slot] = {0, 0};
            dirtyStorage |= 1u << slot;
        }
    }
    m_textures.erase(texture.id);
    if (dirtyTex) markDirty(&DirtyMask::textures, dirtyTex);
    m_dirtyStorageTextures |= dirtyStorage;
}

void MetalDevice::destroy(SamplerHandle sampler) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    uint32_t dirty = 0;
    for (uint32_t slot = 0; slot < kMaxSamplerSlots; ++slot) {
        if (m_boundSamplers[slot] == sampler.id) {
            m_boundSamplers[slot] = 0;
            dirty |= 1u << slot;
        }
    }
    m_samplers.erase(sampler.id);
    if (dirty) markDirty(&DirtyMask::samplers, dirty);
}

void MetalDevice::destroy(ShaderHandle shader) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    m_shaders.erase(shader.id);
}

void MetalDevice::destroy(PipelineHandle pipeline) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (m_pipeline == pipeline.id) clearPipeline();
    if (m_computePipeline == pipeline.id) m_computePipeline = 0;
    m_pipelines.erase(pipeline.id);
}

void MetalDevice::destroy(ReadbackHandle readback) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    m_readbacks.erase(readback.id);
}

} // namespace stratus::metal
