#include "stratus/log.h"
#include "webgpu/device.h"

#include <algorithm>
#include <cstring>

namespace stratus::webgpu {
namespace {

constexpr uint32_t kOpaqueWhite = 0xFFFFFFFF;

size_t padded(size_t size) {
    return (size + 3) & ~size_t{3};
}

WGPUBufferUsage bufferUsage(BufferUsage usage) {
    switch (usage) {
        case BufferUsage::Storage: return WGPUBufferUsage_Storage;
        case BufferUsage::Vertex: return WGPUBufferUsage_Vertex;
        case BufferUsage::Index: return WGPUBufferUsage_Index;
        case BufferUsage::Uniform: return WGPUBufferUsage_Uniform;
    }
    return WGPUBufferUsage_Storage;
}

WGPUAddressMode addressMode(AddressMode mode) {
    switch (mode) {
        case AddressMode::Repeat: return WGPUAddressMode_Repeat;
        case AddressMode::MirroredRepeat: return WGPUAddressMode_MirrorRepeat;
        case AddressMode::ClampToEdge: return WGPUAddressMode_ClampToEdge;
    }
    return WGPUAddressMode_ClampToEdge;
}

WGPUFilterMode filterMode(Filter filter) {
    return filter == Filter::Linear ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
}

WGPUCompareFunction compare(CompareOp op) {
    switch (op) {
        case CompareOp::Never: return WGPUCompareFunction_Never;
        case CompareOp::Less: return WGPUCompareFunction_Less;
        case CompareOp::Equal: return WGPUCompareFunction_Equal;
        case CompareOp::LessEqual: return WGPUCompareFunction_LessEqual;
        case CompareOp::Greater: return WGPUCompareFunction_Greater;
        case CompareOp::NotEqual: return WGPUCompareFunction_NotEqual;
        case CompareOp::GreaterEqual: return WGPUCompareFunction_GreaterEqual;
        case CompareOp::Always: return WGPUCompareFunction_Always;
    }
    return WGPUCompareFunction_Always;
}

WGPUStencilOperation stencilOp(StencilOp op) {
    switch (op) {
        case StencilOp::Keep: return WGPUStencilOperation_Keep;
        case StencilOp::Zero: return WGPUStencilOperation_Zero;
        case StencilOp::Replace: return WGPUStencilOperation_Replace;
        case StencilOp::IncrementClamp: return WGPUStencilOperation_IncrementClamp;
        case StencilOp::DecrementClamp: return WGPUStencilOperation_DecrementClamp;
        case StencilOp::Invert: return WGPUStencilOperation_Invert;
    }
    return WGPUStencilOperation_Keep;
}

WGPUBlendFactor blendFactor(BlendFactor factor) {
    switch (factor) {
        case BlendFactor::Zero: return WGPUBlendFactor_Zero;
        case BlendFactor::One: return WGPUBlendFactor_One;
        case BlendFactor::SrcColor: return WGPUBlendFactor_Src;
        case BlendFactor::InvSrcColor: return WGPUBlendFactor_OneMinusSrc;
        case BlendFactor::SrcAlpha: return WGPUBlendFactor_SrcAlpha;
        case BlendFactor::InvSrcAlpha: return WGPUBlendFactor_OneMinusSrcAlpha;
        case BlendFactor::DstColor: return WGPUBlendFactor_Dst;
        case BlendFactor::InvDstColor: return WGPUBlendFactor_OneMinusDst;
        case BlendFactor::DstAlpha: return WGPUBlendFactor_DstAlpha;
        case BlendFactor::InvDstAlpha: return WGPUBlendFactor_OneMinusDstAlpha;
    }
    return WGPUBlendFactor_One;
}

WGPUBlendOperation blendOp(BlendOp op) {
    switch (op) {
        case BlendOp::Add: return WGPUBlendOperation_Add;
        case BlendOp::Subtract: return WGPUBlendOperation_Subtract;
        case BlendOp::ReverseSubtract: return WGPUBlendOperation_ReverseSubtract;
        case BlendOp::Min: return WGPUBlendOperation_Min;
        case BlendOp::Max: return WGPUBlendOperation_Max;
    }
    return WGPUBlendOperation_Add;
}

WGPUBlendComponent blendComponent(BlendOp op, BlendFactor source, BlendFactor target) {
    if (op == BlendOp::Min || op == BlendOp::Max)
        return {blendOp(op), WGPUBlendFactor_One, WGPUBlendFactor_One};
    return {blendOp(op), blendFactor(source), blendFactor(target)};
}

WGPUVertexFormat vertexFormat(VertexFormat format) {
    switch (format) {
        case VertexFormat::Float: return WGPUVertexFormat_Float32;
        case VertexFormat::Float2: return WGPUVertexFormat_Float32x2;
        case VertexFormat::Float3: return WGPUVertexFormat_Float32x3;
        case VertexFormat::Float4: return WGPUVertexFormat_Float32x4;
        case VertexFormat::UByte4Norm: return WGPUVertexFormat_Unorm8x4;
        case VertexFormat::UInt: return WGPUVertexFormat_Uint32;
        case VertexFormat::Byte4Norm: return WGPUVertexFormat_Snorm8x4;
    }
    return WGPUVertexFormat_Float32x4;
}

WGPUPrimitiveTopology topologyMode(PrimitiveTopology topology) {
    switch (topology) {
        case PrimitiveTopology::Triangles: return WGPUPrimitiveTopology_TriangleList;
        case PrimitiveTopology::TriangleStrip: return WGPUPrimitiveTopology_TriangleStrip;
        case PrimitiveTopology::Lines: return WGPUPrimitiveTopology_LineList;
        case PrimitiveTopology::LineStrip: return WGPUPrimitiveTopology_LineStrip;
        case PrimitiveTopology::Points: return WGPUPrimitiveTopology_PointList;
    }
    return WGPUPrimitiveTopology_TriangleList;
}

} // namespace

WGPUTextureFormat WebGPUDevice::textureFormat(TextureFormat format) const {
    switch (format) {
        case TextureFormat::RGBA8: return WGPUTextureFormat_RGBA8Unorm;
        case TextureFormat::RGBA8Srgb: return WGPUTextureFormat_RGBA8UnormSrgb;
        case TextureFormat::R8: return WGPUTextureFormat_R8Unorm;
        case TextureFormat::RG8: return WGPUTextureFormat_RG8Unorm;
        case TextureFormat::R16F: return WGPUTextureFormat_R16Float;
        case TextureFormat::RG16F: return WGPUTextureFormat_RG16Float;
        case TextureFormat::RGBA16F: return WGPUTextureFormat_RGBA16Float;
        case TextureFormat::R32F: return WGPUTextureFormat_R32Float;
        case TextureFormat::RG32F: return WGPUTextureFormat_RG32Float;
        case TextureFormat::RGBA32F: return WGPUTextureFormat_RGBA32Float;
        case TextureFormat::R32Uint: return WGPUTextureFormat_R32Uint;
        case TextureFormat::BC1: return WGPUTextureFormat_BC1RGBAUnorm;
        case TextureFormat::BC1Srgb: return WGPUTextureFormat_BC1RGBAUnormSrgb;
        case TextureFormat::BC2: return WGPUTextureFormat_BC2RGBAUnorm;
        case TextureFormat::BC2Srgb: return WGPUTextureFormat_BC2RGBAUnormSrgb;
        case TextureFormat::BC3: return WGPUTextureFormat_BC3RGBAUnorm;
        case TextureFormat::BC3Srgb: return WGPUTextureFormat_BC3RGBAUnormSrgb;
        case TextureFormat::BC7: return WGPUTextureFormat_BC7RGBAUnorm;
        case TextureFormat::BC7Srgb: return WGPUTextureFormat_BC7RGBAUnormSrgb;
        case TextureFormat::ASTC4x4: return WGPUTextureFormat_ASTC4x4Unorm;
        case TextureFormat::ASTC4x4Srgb: return WGPUTextureFormat_ASTC4x4UnormSrgb;
        case TextureFormat::Depth32F: return WGPUTextureFormat_Depth32Float;
        case TextureFormat::DepthStencil:
            return m_hasDepth32Stencil ? WGPUTextureFormat_Depth32FloatStencil8
                                       : WGPUTextureFormat_Depth24PlusStencil8;
        case TextureFormat::RGB565:
        case TextureFormat::R16Snorm: break;
    }
    return WGPUTextureFormat_Undefined;
}

bool WebGPUDevice::supportsFormat(TextureFormat format) const {
    switch (format) {
        case TextureFormat::BC1:
        case TextureFormat::BC1Srgb:
        case TextureFormat::BC2:
        case TextureFormat::BC2Srgb:
        case TextureFormat::BC3:
        case TextureFormat::BC3Srgb:
        case TextureFormat::BC7:
        case TextureFormat::BC7Srgb: return m_hasBc;
        case TextureFormat::ASTC4x4:
        case TextureFormat::ASTC4x4Srgb: return m_hasAstc;
        default: return textureFormat(format) != WGPUTextureFormat_Undefined;
    }
}

BufferHandle WebGPUDevice::allocateBuffer(size_t size, BufferUsage usage,
                                          std::span<const std::byte> data, bool shadow) {
    WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
    descriptor.size = padded(size);
    descriptor.usage = bufferUsage(usage) | WGPUBufferUsage_CopyDst;
    Buffer buffer{wgpuDeviceCreateBuffer(m_device, &descriptor), usage, padded(size), {}};
    if (!buffer.handle) return {};
    if (!data.empty()) {
        std::vector<std::byte> bytes(padded(size));
        std::memcpy(bytes.data(), data.data(), data.size());
        wgpuQueueWriteBuffer(m_queue, buffer.handle, 0, bytes.data(), bytes.size());
        if (shadow) buffer.shadow = std::move(bytes);
    }
    const uint32_t id = m_nextId++;
    m_buffers.emplace(id, std::move(buffer));
    return {id};
}

BufferHandle WebGPUDevice::createBuffer(const BufferDesc& desc) {
    if (desc.data.empty()) {
        logging::error("webgpu", "buffer is empty");
        return {};
    }
    return allocateBuffer(desc.data.size(), desc.usage, desc.data, true);
}

bool WebGPUDevice::updateBuffer(BufferHandle buffer, uint32_t offset,
                                std::span<const std::byte> data) {
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.shadow.empty() || data.empty() ||
        offset > found->second.size || data.size() > found->second.size - offset) {
        logging::error("webgpu", "buffer update is out of range");
        return false;
    }
    std::vector<std::byte>& shadow = found->second.shadow;
    std::memcpy(shadow.data() + offset, data.data(), data.size());
    const size_t first = offset & ~size_t{3};
    const size_t last = padded(offset + data.size());
    wgpuQueueWriteBuffer(m_queue, found->second.handle, first, shadow.data() + first, last - first);
    return true;
}

BufferSlice WebGPUDevice::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    if (!m_encoder || data.empty()) {
        logging::error("webgpu", "transient data needs a frame and at least one byte");
        return {};
    }
    const BufferSlice slice = m_transient.reserve(usage, padded(data.size()), [&](size_t size) {
        return allocateBuffer(size, usage, {}, false);
    });
    if (!slice) return {};
    const WGPUBuffer target = m_buffers.at(slice.buffer.id).handle;
    const size_t whole = data.size() & ~size_t{3};
    if (whole) wgpuQueueWriteBuffer(m_queue, target, slice.offset, data.data(), whole);
    if (whole != data.size()) {
        std::array<std::byte, 4> tail{};
        std::memcpy(tail.data(), data.data() + whole, data.size() - whole);
        wgpuQueueWriteBuffer(m_queue, target, slice.offset + whole, tail.data(), tail.size());
    }
    return slice;
}

TextureHandle WebGPUDevice::createTexture(const TextureDesc& desc) {
    TextureShape shape;
    if (!resolveTexture(desc, "webgpu", shape) || !validSize(shape, desc.type, m_limits, "webgpu"))
        return {};
    if (!validSamples(shape.samples, 1 | 4, "webgpu")) return {};
    if (!supportsFormat(shape.format)) {
        logging::error("webgpu", "texture format is not supported by this adapter");
        return {};
    }
    if (desc.storage || desc.swizzle != ComponentMapping{}) {
        logging::error("webgpu", "storage textures and swizzles are not supported yet");
        return {};
    }

    const bool depth = isDepth(shape.format);
    WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
    descriptor.usage = WGPUTextureUsage_TextureBinding;
    if (desc.renderTarget || desc.generateMipmaps)
        descriptor.usage |= WGPUTextureUsage_RenderAttachment;
    if (shape.samples == 1) descriptor.usage |= WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
    descriptor.size = {shape.width, shape.height, shape.layers};
    descriptor.format = textureFormat(shape.format);
    descriptor.mipLevelCount = shape.levels;
    descriptor.sampleCount = shape.samples;

    Texture texture;
    texture.shape = shape;
    texture.renderTarget = desc.renderTarget;
    texture.dimension = desc.type == TextureType::Cube ? WGPUTextureViewDimension_Cube
                        : desc.type == TextureType::Texture2DArray
                            ? WGPUTextureViewDimension_2DArray
                            : WGPUTextureViewDimension_2D;
    texture.handle = wgpuDeviceCreateTexture(m_device, &descriptor);
    if (!texture.handle) return {};

    WGPUTextureViewDescriptor sampled = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    sampled.dimension = texture.dimension;
    if (depth) sampled.aspect = WGPUTextureAspect_DepthOnly;
    texture.view = wgpuTextureCreateView(texture.handle, &sampled);
    if (desc.renderTarget) texture.attachment = wgpuTextureCreateView(texture.handle, nullptr);

    if (!desc.data.empty()) {
        const std::byte* data = desc.data.data();
        const uint32_t uploaded = desc.generateMipmaps ? 1 : shape.levels;
        const FormatBlock block = formatBlock(shape.format);
        for (uint32_t level = 0; level < uploaded; ++level) {
            const uint32_t across = (mipSize(shape.width, level) + block.size - 1) / block.size;
            const uint32_t down = (mipSize(shape.height, level) + block.size - 1) / block.size;
            WGPUTexelCopyTextureInfo target = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
            target.texture = texture.handle;
            target.mipLevel = level;
            const WGPUTexelCopyBufferLayout layout{0, across * block.bytes, down};
            const WGPUExtent3D extent{across * block.size, down * block.size, shape.layers};
            const size_t bytes = levelBytes(shape, level);
            wgpuQueueWriteTexture(m_queue, &target, data, bytes, &layout, &extent);
            data += bytes;
        }
    }
    if (desc.generateMipmaps) {
        WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(m_device, nullptr);
        encodeMipmaps(encoder, texture);
        WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
        wgpuQueueSubmit(m_queue, 1, &commands);
        wgpuCommandBufferRelease(commands);
        wgpuCommandEncoderRelease(encoder);
    }

    const uint32_t id = m_nextId++;
    m_textures.emplace(id, texture);
    return {id};
}

SamplerHandle WebGPUDevice::createSampler(const SamplerDesc& desc) {
    WGPUSamplerDescriptor descriptor = WGPU_SAMPLER_DESCRIPTOR_INIT;
    descriptor.addressModeU = addressMode(desc.addressU);
    descriptor.addressModeV = addressMode(desc.addressV);
    descriptor.magFilter = filterMode(desc.magFilter);
    descriptor.minFilter = filterMode(desc.minFilter);
    descriptor.mipmapFilter = desc.mipFilter == Filter::Linear ? WGPUMipmapFilterMode_Linear
                                                               : WGPUMipmapFilterMode_Nearest;
    descriptor.lodMinClamp = std::max(desc.minLod, 0.0f);
    descriptor.lodMaxClamp = std::max(desc.maxLod, descriptor.lodMinClamp);
    const bool linear = desc.minFilter == Filter::Linear && desc.magFilter == Filter::Linear &&
                        desc.mipFilter == Filter::Linear;
    descriptor.maxAnisotropy =
        linear ? static_cast<uint16_t>(std::clamp(desc.maxAnisotropy, 1.0f, 16.0f)) : 1;
    const uint32_t id = m_nextId++;
    m_samplers.emplace(id, wgpuDeviceCreateSampler(m_device, &descriptor));
    return {id};
}

ShaderHandle WebGPUDevice::createShader(const ShaderDesc& desc) {
    if (desc.stage == ShaderStage::Compute) {
        logging::error("webgpu", "compute shaders are not supported yet");
        return {};
    }
    Module module;
    const std::string code(reinterpret_cast<const char*>(desc.code.data()), desc.code.size());
    if (code.empty() || code[0] == '\x03') {
        logging::error("webgpu", "shader code has to be WGSL");
        return {};
    }
    if (!reflect(code, desc.stage, module)) return {};

    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = {module.code.data(), module.code.size()};
    WGPUShaderModuleDescriptor descriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    descriptor.nextInChain = &source.chain;
    pushErrors();
    const WGPUShaderModule handle = wgpuDeviceCreateShaderModule(m_device, &descriptor);
    if (!popErrors("shader compile")) {
        wgpuShaderModuleRelease(handle);
        return {};
    }
    const uint32_t id = m_nextId++;
    m_shaders.emplace(id, Shader{handle, desc.stage, desc.entryPoint, std::move(module.bindings)});
    return {id};
}

bool WebGPUDevice::buildVariant(Pipeline& pipeline, uint32_t mask, Variant& variant) {
    uint32_t nearestSamplers = 0;
    for (const Binding& binding : pipeline.bindings)
        if (binding.kind == BindingKind::Texture && (mask & (1u << binding.slot)))
            nearestSamplers |= binding.samplerMask;

    pushErrors();
    for (uint32_t group = 0; group < kBindGroups; ++group) {
        std::vector<WGPUBindGroupLayoutEntry> entries;
        for (const Binding& binding : pipeline.bindings) {
            if (binding.group != group) continue;
            WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
            entry.binding = binding.slot;
            entry.visibility = binding.visibility;
            switch (binding.kind) {
                case BindingKind::Texture:
                    entry.texture.sampleType = mask & (1u << binding.slot)
                                                   ? WGPUTextureSampleType_UnfilterableFloat
                                                   : binding.sampleType;
                    entry.texture.viewDimension = binding.dimension;
                    break;
                case BindingKind::Sampler:
                    entry.sampler.type = nearestSamplers & (1u << binding.slot)
                                             ? WGPUSamplerBindingType_NonFiltering
                                             : WGPUSamplerBindingType_Filtering;
                    break;
                case BindingKind::Uniform: entry.buffer.type = WGPUBufferBindingType_Uniform; break;
                case BindingKind::ReadStorage:
                    entry.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
                    break;
                case BindingKind::Storage: entry.buffer.type = WGPUBufferBindingType_Storage; break;
            }
            entries.push_back(entry);
        }
        WGPUBindGroupLayoutDescriptor descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        descriptor.entryCount = entries.size();
        descriptor.entries = entries.data();
        variant.groups[group] = wgpuDeviceCreateBindGroupLayout(m_device, &descriptor);
    }
    WGPUPipelineLayoutDescriptor layoutDescriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    layoutDescriptor.bindGroupLayoutCount = variant.groups.size();
    layoutDescriptor.bindGroupLayouts = variant.groups.data();
    const WGPUPipelineLayout layout = wgpuDeviceCreatePipelineLayout(m_device, &layoutDescriptor);

    std::vector<std::vector<WGPUVertexAttribute>> attributes(pipeline.vertexBuffers.size());
    for (const VertexAttribute& attribute : pipeline.attributes) {
        WGPUVertexAttribute entry = WGPU_VERTEX_ATTRIBUTE_INIT;
        entry.format = vertexFormat(attribute.format);
        entry.offset = attribute.offset;
        entry.shaderLocation = attribute.location;
        attributes[attribute.buffer].push_back(entry);
    }
    std::vector<WGPUVertexBufferLayout> buffers;
    for (size_t i = 0; i < pipeline.vertexBuffers.size(); ++i) {
        WGPUVertexBufferLayout entry = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
        entry.arrayStride = pipeline.vertexBuffers[i].stride;
        entry.stepMode = pipeline.vertexBuffers[i].perInstance ? WGPUVertexStepMode_Instance
                                                               : WGPUVertexStepMode_Vertex;
        entry.attributeCount = attributes[i].size();
        entry.attributes = attributes[i].data();
        buffers.push_back(entry);
    }

    std::array<WGPUBlendState, kMaxColorTargets> blends{};
    std::array<WGPUColorTargetState, kMaxColorTargets> targets{};
    const auto target = [&](uint32_t index, TextureFormat format, const BlendState& blend,
                            uint8_t writeMask) {
        targets[index] = WGPU_COLOR_TARGET_STATE_INIT;
        targets[index].format = textureFormat(format);
        targets[index].writeMask = writeMask;
        if (!blend.enabled) return;
        blends[index] = {blendComponent(blend.colorOp, blend.srcColor, blend.dstColor),
                         blendComponent(blend.alphaOp, blend.srcAlpha, blend.dstAlpha)};
        targets[index].blend = &blends[index];
    };
    target(0, pipeline.layout.colors[0], pipeline.blend, pipeline.writeMask);
    if (pipeline.layout.window && !m_headless) targets[0].format = m_surfaceFormat;
    for (size_t i = 0; i < pipeline.extraTargets.size(); ++i)
        target(static_cast<uint32_t>(i + 1), pipeline.extraTargets[i].format,
               pipeline.extraTargets[i].blend, pipeline.extraTargets[i].writeMask);

    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = pipeline.fragment;
    fragment.entryPoint = view(pipeline.fragmentEntry.c_str());
    fragment.targetCount = pipeline.layout.colorCount;
    fragment.targets = targets.data();

    WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
    if (pipeline.layout.hasDepth) {
        const bool test = pipeline.depth.test;
        depth.format = textureFormat(pipeline.layout.depth);
        depth.depthWriteEnabled =
            test && pipeline.depth.write ? WGPUOptionalBool_True : WGPUOptionalBool_False;
        depth.depthCompare = test ? compare(pipeline.depth.compare) : WGPUCompareFunction_Always;
        const bool triangles = pipeline.topology == PrimitiveTopology::Triangles ||
                               pipeline.topology == PrimitiveTopology::TriangleStrip;
        if (triangles) {
            depth.depthBias = static_cast<int32_t>(pipeline.depth.bias);
            depth.depthBiasSlopeScale = pipeline.depth.slopeBias;
        }
        if (pipeline.stencil.enabled) {
            const StencilState& stencil = pipeline.stencil;
            depth.stencilFront = {compare(stencil.compare), stencilOp(stencil.fail),
                                  stencilOp(stencil.depthFail), stencilOp(stencil.pass)};
            depth.stencilBack = depth.stencilFront;
            depth.stencilReadMask = stencil.readMask;
            depth.stencilWriteMask = stencil.writeMask;
        }
    }

    WGPURenderPipelineDescriptor descriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    descriptor.layout = layout;
    descriptor.vertex.module = pipeline.vertex;
    descriptor.vertex.entryPoint = view(pipeline.vertexEntry.c_str());
    descriptor.vertex.bufferCount = buffers.size();
    descriptor.vertex.buffers = buffers.data();
    descriptor.primitive.topology = topologyMode(pipeline.topology);
    descriptor.primitive.frontFace = WGPUFrontFace_CCW;
    descriptor.primitive.cullMode = pipeline.cull == CullMode::Front  ? WGPUCullMode_Front
                                    : pipeline.cull == CullMode::Back ? WGPUCullMode_Back
                                                                      : WGPUCullMode_None;
    descriptor.primitive.unclippedDepth = !pipeline.depthClip && m_hasDepthClamp;
    if (pipeline.layout.hasDepth) descriptor.depthStencil = &depth;
    descriptor.multisample.count = pipeline.layout.samples;
    descriptor.fragment = &fragment;
    variant.pipeline = wgpuDeviceCreateRenderPipeline(m_device, &descriptor);
    wgpuPipelineLayoutRelease(layout);
    if (popErrors("pipeline")) return true;
    releaseVariant(variant);
    return false;
}

void WebGPUDevice::releaseVariant(Variant& variant) {
    if (variant.pipeline) wgpuRenderPipelineRelease(variant.pipeline);
    for (WGPUBindGroupLayout group : variant.groups)
        if (group) wgpuBindGroupLayoutRelease(group);
    variant = {};
}

PipelineHandle WebGPUDevice::createPipeline(const PipelineDesc& desc) {
    const auto vertex = m_shaders.find(desc.vertex.id);
    const auto fragment = m_shaders.find(desc.fragment.id);
    if (vertex == m_shaders.end() || fragment == m_shaders.end() ||
        vertex->second.stage != ShaderStage::Vertex ||
        fragment->second.stage != ShaderStage::Fragment) {
        logging::error("webgpu", "pipeline needs a vertex and a fragment shader");
        return {};
    }
    if (m_headless && !desc.colorFormat) {
        logging::error("webgpu", "a headless pipeline needs a color format");
        return {};
    }
    if (desc.fill == FillMode::Wireframe) {
        logging::error("webgpu", "WebGPU cannot draw wireframes");
        return {};
    }
    Pipeline pipeline;
    if (!resolvePipelineLayout(desc, "webgpu", pipeline.layout)) return {};
    if (!validSamples(desc.samples, 1 | 4, "webgpu")) return {};
    if (!validVertexLayout(desc)) {
        logging::error("webgpu", "pipeline vertex layout is invalid");
        return {};
    }
    pipeline.vertex = vertex->second.handle;
    pipeline.fragment = fragment->second.handle;
    wgpuShaderModuleAddRef(pipeline.vertex);
    wgpuShaderModuleAddRef(pipeline.fragment);
    pipeline.vertexEntry = vertex->second.entry;
    pipeline.fragmentEntry = fragment->second.entry;
    pipeline.bindings = vertex->second.bindings;
    for (const Binding& binding : fragment->second.bindings) {
        const auto same = std::ranges::find_if(pipeline.bindings, [&](const Binding& other) {
            return other.group == binding.group && other.slot == binding.slot;
        });
        if (same == pipeline.bindings.end()) {
            pipeline.bindings.push_back(binding);
        } else {
            same->visibility |= binding.visibility;
            same->samplerMask |= binding.samplerMask;
        }
    }
    pipeline.vertexBuffers.assign(desc.vertexBuffers.begin(), desc.vertexBuffers.end());
    pipeline.attributes.assign(desc.attributes.begin(), desc.attributes.end());
    pipeline.extraTargets.assign(desc.extraTargets.begin(), desc.extraTargets.end());
    pipeline.blend = desc.blend;
    pipeline.depth = desc.depth;
    pipeline.stencil = desc.stencil;
    pipeline.cull = desc.cull;
    pipeline.writeMask = desc.colorWriteMask;
    pipeline.topology = desc.topology;
    pipeline.depthClip = desc.depthClip;

    Variant variant;
    if (!buildVariant(pipeline, 0, variant)) return {};
    pipeline.variants.emplace(0, variant);
    const uint32_t id = m_nextId++;
    m_pipelines.emplace(id, std::move(pipeline));
    return {id};
}

void WebGPUDevice::destroy(BufferHandle buffer) {
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.shadow.empty()) return;
    wgpuBufferRelease(found->second.handle);
    m_buffers.erase(found);
    forgetBindGroups();
    m_dirty = true;
}

void WebGPUDevice::destroy(TextureHandle texture) {
    const auto found = m_textures.find(texture.id);
    if (found == m_textures.end()) return;
    if (found->second.attachment) wgpuTextureViewRelease(found->second.attachment);
    wgpuTextureViewRelease(found->second.view);
    wgpuTextureRelease(found->second.handle);
    m_textures.erase(found);
    forgetBindGroups();
    m_dirty = true;
}

void WebGPUDevice::destroy(SamplerHandle sampler) {
    const auto found = m_samplers.find(sampler.id);
    if (found == m_samplers.end()) return;
    wgpuSamplerRelease(found->second);
    m_samplers.erase(found);
    forgetBindGroups();
    m_dirty = true;
}

void WebGPUDevice::destroy(ShaderHandle shader) {
    const auto found = m_shaders.find(shader.id);
    if (found == m_shaders.end()) return;
    wgpuShaderModuleRelease(found->second.handle);
    m_shaders.erase(found);
}

void WebGPUDevice::destroy(PipelineHandle pipeline) {
    const auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    for (auto& [mask, variant] : found->second.variants)
        releaseVariant(variant);
    wgpuShaderModuleRelease(found->second.vertex);
    wgpuShaderModuleRelease(found->second.fragment);
    m_pipelines.erase(found);
    forgetBindGroups();
    m_applied = nullptr;
}

bool WebGPUDevice::createDefaultResources() {
    const auto white = std::as_bytes(std::span(&kOpaqueWhite, 1));
    const std::array<uint32_t, 6> faces{kOpaqueWhite, kOpaqueWhite, kOpaqueWhite,
                                        kOpaqueWhite, kOpaqueWhite, kOpaqueWhite};
    m_defaultTexture = createTexture({.width = 1, .height = 1, .data = white});
    m_defaultTextureArray = createTexture(
        {.type = TextureType::Texture2DArray, .width = 1, .height = 1, .data = white});
    m_defaultTextureCube = createTexture({.type = TextureType::Cube,
                                          .width = 1,
                                          .height = 1,
                                          .layers = 6,
                                          .data = std::as_bytes(std::span(faces))});
    m_defaultSampler = createSampler({});
    m_nearestSampler = createSampler(
        {.minFilter = Filter::Nearest, .magFilter = Filter::Nearest, .mipFilter = Filter::Nearest});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultBuffer = createBuffer({zeros});
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});
    return m_defaultTexture && m_defaultTextureArray && m_defaultTextureCube && m_defaultSampler &&
           m_nearestSampler && m_defaultBuffer && m_defaultUniform;
}

} // namespace stratus::webgpu
