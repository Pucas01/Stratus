#include "d3d12/cache.h"
#include "d3d12/device.h"
#include "d3d12/link.h"
#include "d3d12/translate.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stratus::d3d12 {
namespace {

constexpr float kMaxAnisotropy = 16.0f;

constexpr std::array<D3D12_BLEND, 10> kColorFactors{
    D3D12_BLEND_ZERO,       D3D12_BLEND_ONE,           D3D12_BLEND_SRC_COLOR,
    D3D12_BLEND_INV_SRC_COLOR, D3D12_BLEND_SRC_ALPHA,  D3D12_BLEND_INV_SRC_ALPHA,
    D3D12_BLEND_DEST_COLOR, D3D12_BLEND_INV_DEST_COLOR, D3D12_BLEND_DEST_ALPHA,
    D3D12_BLEND_INV_DEST_ALPHA};

constexpr std::array<D3D12_BLEND, 10> kAlphaFactors{
    D3D12_BLEND_ZERO,       D3D12_BLEND_ONE,           D3D12_BLEND_SRC_ALPHA,
    D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_SRC_ALPHA,  D3D12_BLEND_INV_SRC_ALPHA,
    D3D12_BLEND_DEST_ALPHA, D3D12_BLEND_INV_DEST_ALPHA, D3D12_BLEND_DEST_ALPHA,
    D3D12_BLEND_INV_DEST_ALPHA};

constexpr std::array<D3D12_BLEND_OP, 5> kBlendOps{D3D12_BLEND_OP_ADD, D3D12_BLEND_OP_SUBTRACT,
                                                  D3D12_BLEND_OP_REV_SUBTRACT,
                                                  D3D12_BLEND_OP_MIN, D3D12_BLEND_OP_MAX};

constexpr std::array<D3D12_COMPARISON_FUNC, 8> kCompareOps{
    D3D12_COMPARISON_FUNC_NEVER,         D3D12_COMPARISON_FUNC_LESS,
    D3D12_COMPARISON_FUNC_EQUAL,         D3D12_COMPARISON_FUNC_LESS_EQUAL,
    D3D12_COMPARISON_FUNC_GREATER,       D3D12_COMPARISON_FUNC_NOT_EQUAL,
    D3D12_COMPARISON_FUNC_GREATER_EQUAL, D3D12_COMPARISON_FUNC_ALWAYS};

constexpr std::array<D3D12_STENCIL_OP, 6> kStencilOps{
    D3D12_STENCIL_OP_KEEP,     D3D12_STENCIL_OP_ZERO,     D3D12_STENCIL_OP_REPLACE,
    D3D12_STENCIL_OP_INCR_SAT, D3D12_STENCIL_OP_DECR_SAT, D3D12_STENCIL_OP_INVERT};

constexpr std::array<D3D12_PRIMITIVE_TOPOLOGY, 5> kTopologies{
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
    D3D_PRIMITIVE_TOPOLOGY_LINELIST, D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
    D3D_PRIMITIVE_TOPOLOGY_POINTLIST};

constexpr std::array<D3D12_PRIMITIVE_TOPOLOGY_TYPE, 5> kTopologyTypes{
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT};

constexpr std::array<D3D12_CULL_MODE, 3> kCullModes{D3D12_CULL_MODE_NONE, D3D12_CULL_MODE_FRONT,
                                                    D3D12_CULL_MODE_BACK};

template <typename Table, typename Value> auto lookup(const Table& table, Value value) {
    return table[static_cast<size_t>(value)];
}

DXGI_FORMAT vertexFormat(VertexFormat format) {
    switch (format) {
        case VertexFormat::Float: return DXGI_FORMAT_R32_FLOAT;
        case VertexFormat::Float2: return DXGI_FORMAT_R32G32_FLOAT;
        case VertexFormat::Float3: return DXGI_FORMAT_R32G32B32_FLOAT;
        case VertexFormat::Float4: return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case VertexFormat::UByte4Norm: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case VertexFormat::UInt: return DXGI_FORMAT_R32_UINT;
        case VertexFormat::Byte4Norm: return DXGI_FORMAT_R8G8B8A8_SNORM;
    }
    return DXGI_FORMAT_UNKNOWN;
}

D3D12_TEXTURE_ADDRESS_MODE addressMode(AddressMode mode) {
    switch (mode) {
        case AddressMode::Repeat: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        case AddressMode::MirroredRepeat: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
        default: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    }
}

D3D12_FILTER_TYPE filterType(Filter value) {
    return value == Filter::Linear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
}

D3D12_RENDER_TARGET_BLEND_DESC targetBlend(const BlendState& blend, uint8_t mask) {
    D3D12_RENDER_TARGET_BLEND_DESC result{};
    result.BlendEnable = blend.enabled;
    result.SrcBlend = lookup(kColorFactors, blend.srcColor);
    result.DestBlend = lookup(kColorFactors, blend.dstColor);
    result.BlendOp = lookup(kBlendOps, blend.colorOp);
    result.SrcBlendAlpha = lookup(kAlphaFactors, blend.srcAlpha);
    result.DestBlendAlpha = lookup(kAlphaFactors, blend.dstAlpha);
    result.BlendOpAlpha = lookup(kBlendOps, blend.alphaOp);
    result.LogicOp = D3D12_LOGIC_OP_NOOP;
    if (mask & kColorRed) result.RenderTargetWriteMask |= D3D12_COLOR_WRITE_ENABLE_RED;
    if (mask & kColorGreen) result.RenderTargetWriteMask |= D3D12_COLOR_WRITE_ENABLE_GREEN;
    if (mask & kColorBlue) result.RenderTargetWriteMask |= D3D12_COLOR_WRITE_ENABLE_BLUE;
    if (mask & kColorAlpha) result.RenderTargetWriteMask |= D3D12_COLOR_WRITE_ENABLE_ALPHA;
    return result;
}

} // namespace

ComPtr<ID3D12Resource> D3D12Device::allocate(D3D12_HEAP_TYPE heap, size_t size,
                                             D3D12_RESOURCE_STATES state) const {
    D3D12_HEAP_PROPERTIES properties{};
    properties.Type = heap;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> resource;
    if (!check(m_device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state,
                                                 nullptr, IID_PPV_ARGS(&resource)),
               "CreateCommittedResource"))
        return nullptr;
    return resource;
}

BufferHandle D3D12Device::allocateBuffer(size_t size, BufferUsage usage, bool transient) {
    const size_t aligned = (size + kUniformOffsetAlignment - 1) / kUniformOffsetAlignment *
                           kUniformOffsetAlignment;
    Buffer buffer;
    if (usage == BufferUsage::Storage) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_CUSTOM;
        heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
        heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        D3D12_RESOURCE_DESC info{};
        info.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        info.Width = aligned;
        info.Height = 1;
        info.DepthOrArraySize = 1;
        info.MipLevels = 1;
        info.SampleDesc.Count = 1;
        info.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        info.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (!check(m_device->CreateCommittedResource(
                       &heap, D3D12_HEAP_FLAG_NONE, &info, D3D12_RESOURCE_STATE_COMMON, nullptr,
                       IID_PPV_ARGS(&buffer.resource)),
                   "CreateCommittedResource"))
            return {};
    } else {
        buffer.resource =
            allocate(D3D12_HEAP_TYPE_UPLOAD, aligned, D3D12_RESOURCE_STATE_GENERIC_READ);
    }
    if (!buffer.resource) return {};
    const D3D12_RANGE none{0, 0};
    void* mapped = nullptr;
    if (!check(buffer.resource->Map(0, &none, &mapped), "Map")) return {};
    buffer.mapped = static_cast<std::byte*>(mapped);
    buffer.address = buffer.resource->GetGPUVirtualAddress();
    buffer.usage = usage;
    buffer.size = size;
    buffer.transient = transient;

    const uint32_t id = m_nextId++;
    m_buffers.emplace(id, std::move(buffer));
    return {id};
}

BufferHandle D3D12Device::makeBuffer(const BufferDesc& desc) {
    const std::lock_guard lock(m_mutex);
    if (desc.data.empty()) {
        logging::error("d3d12", "buffer is empty");
        return {};
    }
    const BufferHandle handle = allocateBuffer(desc.data.size(), desc.usage, false);
    if (!handle) return {};
    std::memcpy(m_buffers.at(handle.id).mapped, desc.data.data(), desc.data.size());
    return handle;
}

bool D3D12Device::updateBuffer(BufferHandle buffer, uint32_t offset,
                               std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.transient || data.empty() ||
        offset > found->second.size || data.size() > found->second.size - offset) {
        logging::error("d3d12", "buffer update is out of range");
        return false;
    }
    std::memcpy(found->second.mapped + offset, data.data(), data.size());
    return true;
}

BufferSlice D3D12Device::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || data.empty()) {
        logging::error("d3d12", "transient data needs a frame and at least one byte");
        return {};
    }
    const size_t padding = usage == BufferUsage::Uniform ? kMaxUniformBytes : 0;
    const BufferSlice slice =
        m_frames[m_frameIndex].transient.reserve(usage, data.size(), [&](size_t capacity) {
            return allocateBuffer(capacity + padding, usage, true);
        });
    if (!slice) return {};
    std::memcpy(m_buffers.at(slice.buffer.id).mapped + slice.offset, data.data(), data.size());
    return slice;
}

SamplerHandle D3D12Device::createSampler(const SamplerDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const float anisotropy = std::clamp(desc.maxAnisotropy, 1.0f, kMaxAnisotropy);
    D3D12_SAMPLER_DESC info{};
    info.Filter = anisotropy > 1.0f
                      ? D3D12_FILTER_ANISOTROPIC
                      : D3D12_ENCODE_BASIC_FILTER(
                            filterType(desc.minFilter), filterType(desc.magFilter),
                            filterType(desc.mipFilter), D3D12_FILTER_REDUCTION_TYPE_STANDARD);
    info.AddressU = addressMode(desc.addressU);
    info.AddressV = addressMode(desc.addressV);
    info.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    info.MipLODBias = desc.lodBias;
    info.MaxAnisotropy = static_cast<UINT>(anisotropy);
    info.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    info.MinLOD = desc.minLod;
    info.MaxLOD = desc.maxLod;

    const D3D12_CPU_DESCRIPTOR_HANDLE handle = m_samplerDescriptors.allocate();
    if (!handle.ptr) return {};
    m_device->CreateSampler(&info, handle);
    const uint32_t id = m_nextId++;
    m_samplers.emplace(id, handle);
    return {id};
}

ShaderHandle D3D12Device::createShader(const ShaderDesc& desc) {
    if (desc.code.empty() || desc.code.size() % sizeof(uint32_t) != 0) {
        logging::error("d3d12", "shader code is not SPIR-V");
        return {};
    }
    Shader shader;
    shader.stage = desc.stage;
    if (!translate(desc, shader.source)) return {};
    shader.code = compile(shader.source, desc.stage, m_cacheDirectory);
    if (!shader.code) return {};

    const std::lock_guard lock(m_mutex);
    const uint32_t id = m_nextId++;
    m_shaders.emplace(id, std::move(shader));
    return {id};
}

PipelineHandle D3D12Device::makeComputePipeline(const ComputePipelineDesc& desc) {
    ComPtr<ID3DBlob> code;
    {
        const std::lock_guard lock(m_mutex);
        const auto found = m_shaders.find(desc.shader.id);
        if (found == m_shaders.end() || found->second.stage != ShaderStage::Compute) {
            logging::error("d3d12", "a compute pipeline needs a compute shader");
            return {};
        }
        code = found->second.code;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC info{};
    info.pRootSignature = m_computeSignature.Get();
    info.CS = {code->GetBufferPointer(), code->GetBufferSize()};
    Pipeline pipeline;
    pipeline.compute = true;
    if (!check(m_device->CreateComputePipelineState(&info, IID_PPV_ARGS(&pipeline.state)),
               "CreateComputePipelineState")) {
        const std::lock_guard lock(m_mutex);
        reportMessages();
        return {};
    }

    const std::lock_guard lock(m_mutex);
    const uint32_t id = m_nextId++;
    m_pipelines.emplace(id, std::move(pipeline));
    return {id};
}

PipelineHandle D3D12Device::makePipeline(const PipelineDesc& desc) {
    ComPtr<ID3DBlob> vertex;
    ComPtr<ID3DBlob> fragment;
    std::string vertexSource;
    std::string fragmentSource;
    std::string linkedSource;
    {
        const std::lock_guard lock(m_mutex);
        const auto first = m_shaders.find(desc.vertex.id);
        const auto second = m_shaders.find(desc.fragment.id);
        if (first == m_shaders.end() || second == m_shaders.end() ||
            first->second.stage != ShaderStage::Vertex ||
            second->second.stage != ShaderStage::Fragment) {
            logging::error("d3d12", "pipeline needs a vertex and a fragment shader");
            return {};
        }
        vertex = first->second.code;
        fragment = second->second.code;
        vertexSource = first->second.source;
        fragmentSource = second->second.source;
        linkedSource = linkStages(vertexSource, fragmentSource);
        if (linkedSource != fragmentSource) {
            const auto cached = second->second.linked.find(linkedSource);
            fragment = cached == second->second.linked.end() ? nullptr : cached->second;
        }
    }
    if (!fragment) {
        fragment = compile(linkedSource, ShaderStage::Fragment, m_cacheDirectory);
        if (!fragment) return {};
        const std::lock_guard lock(m_mutex);
        const auto found = m_shaders.find(desc.fragment.id);
        if (found != m_shaders.end()) found->second.linked.emplace(linkedSource, fragment);
    }
    if (m_headless && !desc.colorFormat) {
        logging::error("d3d12", "a headless pipeline needs a color format");
        return {};
    }

    Pipeline pipeline;
    if (!resolvePipelineLayout(desc, "d3d12", pipeline.layout)) return {};
    if (!validSamples(desc.samples, sampleCounts(), "d3d12")) return {};
    if (!validVertexLayout(desc)) {
        logging::error("d3d12", "pipeline vertex layout is invalid");
        return {};
    }

    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    for (const VertexAttribute& attribute : desc.attributes) {
        const bool instanced = desc.vertexBuffers[attribute.buffer].perInstance;
        elements.push_back({"TEXCOORD", attribute.location, vertexFormat(attribute.format),
                            attribute.buffer, attribute.offset,
                            instanced ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                      : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                            instanced ? 1u : 0u});
    }
    for (size_t i = 0; i < desc.vertexBuffers.size(); ++i)
        pipeline.strides[i] = desc.vertexBuffers[i].stride;

    D3D12_GRAPHICS_PIPELINE_STATE_DESC info{};
    info.pRootSignature = m_rootSignature.Get();
    info.VS = {vertex->GetBufferPointer(), vertex->GetBufferSize()};
    info.PS = {fragment->GetBufferPointer(), fragment->GetBufferSize()};
    info.InputLayout = {elements.data(), static_cast<UINT>(elements.size())};
    info.PrimitiveTopologyType = lookup(kTopologyTypes, desc.topology);
    info.SampleMask = ~0u;
    info.SampleDesc.Count = desc.samples;

    info.BlendState.IndependentBlendEnable = TRUE;
    info.NumRenderTargets = pipeline.layout.colorCount;
    for (uint32_t i = 0; i < pipeline.layout.colorCount; ++i) {
        const BlendState& blend = i == 0 ? desc.blend : desc.extraTargets[i - 1].blend;
        const uint8_t mask = i == 0 ? desc.colorWriteMask : desc.extraTargets[i - 1].writeMask;
        info.BlendState.RenderTarget[i] = targetBlend(blend, mask);
        info.RTVFormats[i] = pipeline.layout.window ? kWindowFormat
                                                    : viewFormat(pipeline.layout.colors[i]);
    }

    info.RasterizerState.FillMode = desc.fill == FillMode::Wireframe ? D3D12_FILL_MODE_WIREFRAME
                                                                     : D3D12_FILL_MODE_SOLID;
    info.RasterizerState.CullMode = lookup(kCullModes, desc.cull);
    info.RasterizerState.FrontCounterClockwise = TRUE;
    info.RasterizerState.DepthBias = static_cast<INT>(std::lround(desc.depth.bias));
    info.RasterizerState.SlopeScaledDepthBias = desc.depth.slopeBias;
    info.RasterizerState.DepthClipEnable = desc.depthClip;
    info.RasterizerState.MultisampleEnable = desc.samples > 1;

    D3D12_DEPTH_STENCIL_DESC& depth = info.DepthStencilState;
    depth.DepthEnable = pipeline.layout.hasDepth && desc.depth.test;
    depth.DepthWriteMask = desc.depth.write ? D3D12_DEPTH_WRITE_MASK_ALL
                                            : D3D12_DEPTH_WRITE_MASK_ZERO;
    depth.DepthFunc = lookup(kCompareOps, desc.depth.compare);
    depth.StencilEnable = pipeline.layout.hasDepth && desc.stencil.enabled;
    depth.StencilReadMask = desc.stencil.readMask;
    depth.StencilWriteMask = desc.stencil.writeMask;
    depth.FrontFace = {lookup(kStencilOps, desc.stencil.fail),
                       lookup(kStencilOps, desc.stencil.depthFail),
                       lookup(kStencilOps, desc.stencil.pass),
                       lookup(kCompareOps, desc.stencil.compare)};
    depth.BackFace = depth.FrontFace;
    if (pipeline.layout.hasDepth) info.DSVFormat = viewFormat(pipeline.layout.depth);

    if (!check(m_device->CreateGraphicsPipelineState(&info, IID_PPV_ARGS(&pipeline.state)),
               "CreateGraphicsPipelineState")) {
        const std::lock_guard lock(m_mutex);
        reportMessages();
        return {};
    }

    pipeline.vertexSlots = vertexSlots(desc);
    pipeline.topology = lookup(kTopologies, desc.topology);

    const std::lock_guard lock(m_mutex);
    const uint32_t id = m_nextId++;
    m_pipelines.emplace(id, std::move(pipeline));
    return {id};
}

void D3D12Device::destroy(BufferHandle buffer) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.transient) return;
    retire(found->second.resource.Get());
    m_buffers.erase(found);
    m_dirty = true;
}

void D3D12Device::destroy(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_textures.find(texture.id);
    if (found == m_textures.end()) return;
    retire(found->second.resource.Get());
    retire(found->second.resolved.Get());
    releaseViews(found->second);
    m_textures.erase(found);
    m_dirty = true;
}

void D3D12Device::destroy(SamplerHandle sampler) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_samplers.find(sampler.id);
    if (found == m_samplers.end()) return;
    m_samplerDescriptors.free(found->second);
    m_samplers.erase(found);
    m_dirty = true;
}

void D3D12Device::destroy(ShaderHandle shader) {
    const std::lock_guard lock(m_mutex);
    m_shaders.erase(shader.id);
}

void D3D12Device::destroy(PipelineHandle pipeline) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    retire(found->second.state.Get());
    m_pipelines.erase(found);
}

void D3D12Device::destroy(ReadbackHandle readback) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_readbacks.find(readback.id);
    if (found == m_readbacks.end()) return;
    retire(found->second.buffer.Get());
    m_readbacks.erase(found);
}

} // namespace stratus::d3d12
