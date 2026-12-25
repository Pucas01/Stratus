#include "d3d12/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace stratus::d3d12 {
namespace {

size_t alignUp(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

DXGI_FORMAT resourceFormat(TextureFormat format) {
    switch (format) {
        case TextureFormat::Depth32F: return DXGI_FORMAT_R32_TYPELESS;
        case TextureFormat::DepthStencil: return DXGI_FORMAT_R32G8X24_TYPELESS;
        default: return viewFormat(format);
    }
}

DXGI_FORMAT sampleFormat(TextureFormat format) {
    switch (format) {
        case TextureFormat::Depth32F: return DXGI_FORMAT_R32_FLOAT;
        case TextureFormat::DepthStencil: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        default: return viewFormat(format);
    }
}

UINT componentSource(Swizzle swizzle, UINT identity) {
    switch (swizzle) {
        case Swizzle::Identity: return identity;
        case Swizzle::Zero: return D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0;
        case Swizzle::One: return D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1;
        case Swizzle::Red: return D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_0;
        case Swizzle::Green: return D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_1;
        case Swizzle::Blue: return D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_2;
        case Swizzle::Alpha: return D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_3;
    }
    return identity;
}

D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint(const TextureShape& shape, uint32_t width,
                                             uint32_t height, size_t offset) {
    const uint32_t block = formatBlock(shape.format).size;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT result{};
    result.Offset = offset;
    result.Footprint.Format = resourceFormat(shape.format);
    result.Footprint.Width = static_cast<UINT>(alignUp(width, block));
    result.Footprint.Height = static_cast<UINT>(alignUp(height, block));
    result.Footprint.Depth = 1;
    result.Footprint.RowPitch = static_cast<UINT>(
        alignUp(textureBytes(shape.format, width, 1), D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
    return result;
}

void writeRows(std::byte* target, size_t pitch, const std::byte* source, size_t rowBytes,
               uint32_t rows) {
    for (uint32_t row = 0; row < rows; ++row) {
        if (source)
            std::memcpy(target + row * pitch, source + row * rowBytes, rowBytes);
        else
            std::memset(target + row * pitch, 0, rowBytes);
    }
}

uint32_t blockRows(TextureFormat format, uint32_t height) {
    const uint32_t block = formatBlock(format).size;
    return (height + block - 1) / block;
}

D3D12_TEXTURE_COPY_LOCATION subresourceLocation(ID3D12Resource* resource, UINT subresource) {
    D3D12_TEXTURE_COPY_LOCATION location{};
    location.pResource = resource;
    location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    location.SubresourceIndex = subresource;
    return location;
}

D3D12_TEXTURE_COPY_LOCATION bufferLocation(ID3D12Resource* resource,
                                           const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& placed) {
    D3D12_TEXTURE_COPY_LOCATION location{};
    location.pResource = resource;
    location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    location.PlacedFootprint = placed;
    return location;
}

} // namespace

DXGI_FORMAT viewFormat(TextureFormat format) {
    switch (format) {
        case TextureFormat::RGBA8: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case TextureFormat::RGBA8Srgb: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        case TextureFormat::R8: return DXGI_FORMAT_R8_UNORM;
        case TextureFormat::RG8: return DXGI_FORMAT_R8G8_UNORM;
        case TextureFormat::RGB565: return DXGI_FORMAT_B5G6R5_UNORM;
        case TextureFormat::R16F: return DXGI_FORMAT_R16_FLOAT;
        case TextureFormat::RG16F: return DXGI_FORMAT_R16G16_FLOAT;
        case TextureFormat::RGBA16F: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case TextureFormat::R32F: return DXGI_FORMAT_R32_FLOAT;
        case TextureFormat::BC1: return DXGI_FORMAT_BC1_UNORM;
        case TextureFormat::BC1Srgb: return DXGI_FORMAT_BC1_UNORM_SRGB;
        case TextureFormat::BC2: return DXGI_FORMAT_BC2_UNORM;
        case TextureFormat::BC2Srgb: return DXGI_FORMAT_BC2_UNORM_SRGB;
        case TextureFormat::BC3: return DXGI_FORMAT_BC3_UNORM;
        case TextureFormat::BC3Srgb: return DXGI_FORMAT_BC3_UNORM_SRGB;
        case TextureFormat::BC7: return DXGI_FORMAT_BC7_UNORM;
        case TextureFormat::BC7Srgb: return DXGI_FORMAT_BC7_UNORM_SRGB;
        case TextureFormat::ASTC4x4:
        case TextureFormat::ASTC4x4Srgb: return DXGI_FORMAT_UNKNOWN;
        case TextureFormat::Depth32F: return DXGI_FORMAT_D32_FLOAT;
        case TextureFormat::R32Uint: return DXGI_FORMAT_R32_UINT;
        case TextureFormat::RG32F: return DXGI_FORMAT_R32G32_FLOAT;
        case TextureFormat::RGBA32F: return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case TextureFormat::R16Snorm: return DXGI_FORMAT_R16_SNORM;
        case TextureFormat::DepthStencil: return DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    }
    return DXGI_FORMAT_UNKNOWN;
}

bool D3D12Device::supportsFormat(TextureFormat format) const {
    if (isDepth(format)) return true;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
    support.Format = viewFormat(format);
    if (support.Format == DXGI_FORMAT_UNKNOWN) return false;
    if (FAILED(
            m_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))))
        return false;
    return (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0;
}

bool D3D12Device::supportsStorage(TextureFormat format) const {
    switch (format) {
        case TextureFormat::RGBA8:
        case TextureFormat::RGBA16F:
        case TextureFormat::R32F:
        case TextureFormat::R8:
        case TextureFormat::RG8:
        case TextureFormat::R16F:
        case TextureFormat::RG16F:
        case TextureFormat::R32Uint:
        case TextureFormat::RG32F:
        case TextureFormat::RGBA32F:
        case TextureFormat::R16Snorm: break;
        default: return false;
    }
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
    support.Format = viewFormat(format);
    if (FAILED(
            m_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))))
        return false;
    return (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) &&
           (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
}

uint32_t D3D12Device::sampleCounts() const {
    uint32_t supported = 1;
    for (const uint32_t samples : {2u, 4u, 8u}) {
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS levels{};
        levels.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        levels.SampleCount = samples;
        if (SUCCEEDED(m_device->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                    &levels, sizeof(levels))) &&
            levels.NumQualityLevels > 0)
            supported |= samples;
    }
    return supported;
}

uint32_t D3D12Device::maxSamples() const {
    return std::bit_floor(sampleCounts());
}

void D3D12Device::createViews(Texture& texture) {
    const TextureShape& shape = texture.shape;
    D3D12_SHADER_RESOURCE_VIEW_DESC view{};
    view.Format = sampleFormat(shape.format);
    view.Shader4ComponentMapping = texture.mapping;
    if (shape.samples > 1) {
        view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
    } else if (texture.type == TextureType::Cube) {
        view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        view.TextureCube.MipLevels = shape.levels;
    } else if (texture.type == TextureType::Texture2DArray) {
        view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        view.Texture2DArray.MipLevels = shape.levels;
        view.Texture2DArray.ArraySize = shape.layers;
    } else {
        view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        view.Texture2D.MipLevels = shape.levels;
    }
    texture.srv = m_viewDescriptors.allocate();
    m_device->CreateShaderResourceView(texture.resource.Get(), &view, texture.srv);

    for (uint32_t level = 0; texture.storage && level < shape.levels; ++level) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC storage{};
        storage.Format = viewFormat(shape.format);
        if (texture.type == TextureType::Texture2DArray) {
            storage.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            storage.Texture2DArray.MipSlice = level;
            storage.Texture2DArray.ArraySize = shape.layers;
        } else {
            storage.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            storage.Texture2D.MipSlice = level;
        }
        texture.uavs.push_back(m_viewDescriptors.allocate());
        m_device->CreateUnorderedAccessView(texture.resource.Get(), nullptr, &storage,
                                            texture.uavs.back());
    }

    if (!texture.renderTarget) return;
    if (texture.depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC depth{};
        depth.Format = viewFormat(shape.format);
        depth.ViewDimension =
            shape.samples > 1 ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D;
        texture.dsv = m_dsvDescriptors.allocate();
        m_device->CreateDepthStencilView(texture.resource.Get(), &depth, texture.dsv);
    } else {
        D3D12_RENDER_TARGET_VIEW_DESC color{};
        color.Format = viewFormat(shape.format);
        if (shape.samples > 1) {
            color.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
        } else if (shape.layers > 1) {
            color.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            color.Texture2DArray.ArraySize = 1;
        } else {
            color.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
        }
        texture.rtv = m_rtvDescriptors.allocate();
        m_device->CreateRenderTargetView(texture.resource.Get(), &color, texture.rtv);
    }
}

void D3D12Device::releaseViews(Texture& texture) {
    m_viewDescriptors.free(texture.srv);
    m_rtvDescriptors.free(texture.rtv);
    m_dsvDescriptors.free(texture.dsv);
    for (const D3D12_CPU_DESCRIPTOR_HANDLE storage : texture.uavs)
        m_viewDescriptors.free(storage);
}

TextureHandle D3D12Device::makeTexture(const TextureDesc& desc) {
    const std::lock_guard lock(m_mutex);
    TextureShape shape;
    if (!resolveTexture(desc, "d3d12", shape) || !validSize(shape, desc.type, m_limits, "d3d12"))
        return {};
    if (!isDepth(shape.format) && !supportsFormat(shape.format)) {
        logging::error("d3d12", "texture format is not supported by this adapter");
        return {};
    }
    if (!validSamples(shape.samples, sampleCounts(), "d3d12")) return {};
    if (desc.generateMipmaps && !isFilterable(shape.format)) {
        logging::error("d3d12", "mipmaps cannot be generated for this format");
        return {};
    }

    if (desc.storage &&
        (desc.type == TextureType::Cube || shape.samples > 1 || !supportsStorage(shape.format))) {
        logging::error("d3d12", "this texture cannot be a storage texture");
        return {};
    }

    Texture texture;
    texture.shape = shape;
    texture.type = desc.type;
    texture.storage = desc.storage;
    texture.renderTarget = desc.renderTarget;
    texture.depth = isDepth(shape.format);
    if (desc.swizzle != ComponentMapping{})
        texture.mapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(
            componentSource(desc.swizzle.r, 0), componentSource(desc.swizzle.g, 1),
            componentSource(desc.swizzle.b, 2), componentSource(desc.swizzle.a, 3));

    const bool mipmapped = shape.levels > 1 && !texture.depth && !isCompressed(shape.format) &&
                           mipmappable(shape.format);
    D3D12_RESOURCE_DESC info{};
    info.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    info.Width = shape.width;
    info.Height = shape.height;
    info.DepthOrArraySize = static_cast<UINT16>(shape.layers);
    info.MipLevels = static_cast<UINT16>(shape.levels);
    info.Format = resourceFormat(shape.format);
    info.SampleDesc.Count = shape.samples;
    if (texture.depth)
        info.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    else if (desc.renderTarget || mipmapped)
        info.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if (desc.storage) info.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    const bool upload = !texture.depth && shape.samples == 1;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COPY_DEST;
    if (!upload)
        state =
            texture.depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_RENDER_TARGET;
    if (!check(m_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &info, state, nullptr,
                                                 IID_PPV_ARGS(&texture.resource)),
               "CreateCommittedResource"))
        return {};
    createViews(texture);

    const bool ok = submitOnce(
        [&](Submission& submission) {
            ID3D12GraphicsCommandList* list = submission.list.Get();
            if (!upload) {
                if (texture.depth && texture.renderTarget) {
                    list->ClearDepthStencilView(texture.dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0,
                                                nullptr);
                } else if (!texture.depth) {
                    constexpr float kZero[4]{};
                    list->ClearRenderTargetView(texture.rtv, kZero, 0, nullptr);
                }
                transition(list, texture.resource.Get(), state, kSampled);
                return true;
            }

            const uint32_t levels = desc.generateMipmaps ? 1 : shape.levels;
            std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> placed;
            size_t size = 0;
            for (uint32_t level = 0; level < levels; ++level) {
                for (uint32_t layer = 0; layer < shape.layers; ++layer) {
                    const uint32_t width = mipSize(shape.width, level);
                    const uint32_t height = mipSize(shape.height, level);
                    size = alignUp(size, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                    placed.push_back(footprint(shape, width, height, size));
                    size +=
                        size_t{placed.back().Footprint.RowPitch} * blockRows(shape.format, height);
                }
            }
            const ComPtr<ID3D12Resource> staging =
                allocate(D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_STATE_GENERIC_READ);
            void* mapped = nullptr;
            if (!staging || !check(staging->Map(0, nullptr, &mapped), "Map")) return false;
            submission.keep.emplace_back(staging);

            const std::byte* source = desc.data.empty() ? nullptr : desc.data.data();
            size_t index = 0;
            for (uint32_t level = 0; level < levels; ++level) {
                const size_t rowBytes = textureBytes(shape.format, mipSize(shape.width, level), 1);
                const uint32_t rows = blockRows(shape.format, mipSize(shape.height, level));
                for (uint32_t layer = 0; layer < shape.layers; ++layer, ++index) {
                    writeRows(static_cast<std::byte*>(mapped) + placed[index].Offset,
                              placed[index].Footprint.RowPitch, source, rowBytes, rows);
                    if (source) source += rowBytes * rows;
                    const auto to =
                        subresourceLocation(texture.resource.Get(), level + layer * shape.levels);
                    const auto from = bufferLocation(staging.Get(), placed[index]);
                    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
                }
            }
            staging->Unmap(0, nullptr);
            transition(list, texture.resource.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kSampled);

            if (!desc.generateMipmaps || shape.levels < 2) return true;
            if (!mipmapped) {
                logging::error("d3d12", "mipmaps cannot be generated for this format");
                return false;
            }
            submission.views = std::make_unique<GpuDescriptors>();
            submission.views->init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                   shape.levels * shape.layers);
            return recordMipmaps(list, *submission.views, texture);
        },
        false);
    if (!ok) {
        releaseViews(texture);
        return {};
    }

    const uint32_t id = m_nextId++;
    m_textures.emplace(id, std::move(texture));
    return {id};
}

BufferSlice D3D12Device::reserveStaging(size_t size, size_t& offset) {
    const BufferSlice slice = m_frames[m_frameIndex].staging.reserve(
        BufferUsage::Storage, size + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
        [&](size_t capacity) { return allocateBuffer(capacity, BufferUsage::Storage, true); });
    if (slice) offset = alignUp(slice.offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    return slice;
}

bool D3D12Device::updateTexture(TextureHandle texture, const TextureRegion& region,
                                std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || found == m_textures.end()) {
        logging::error("d3d12", "textures are updated inside a frame, outside a render pass");
        return false;
    }
    const Texture& target = found->second;
    if (!validRegion(target.shape, region, data.size(), "d3d12")) return false;

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT placed =
        footprint(target.shape, region.width, region.height, 0);
    const size_t rowBytes = textureBytes(target.shape.format, region.width, 1);
    const uint32_t rows = blockRows(target.shape.format, region.height);
    size_t offset = 0;
    const BufferSlice slice = reserveStaging(size_t{placed.Footprint.RowPitch} * rows, offset);
    if (!slice) return false;
    const Buffer& staging = m_buffers.at(slice.buffer.id);
    placed.Offset = offset;
    writeRows(staging.mapped + offset, placed.Footprint.RowPitch, data.data(), rowBytes, rows);

    const UINT subresource = region.mipLevel + region.layer * target.shape.levels;
    const auto to = subresourceLocation(target.resource.Get(), subresource);
    const auto from = bufferLocation(staging.resource.Get(), placed);
    transition(m_list.Get(), target.resource.Get(), kSampled, D3D12_RESOURCE_STATE_COPY_DEST,
               subresource);
    m_list->CopyTextureRegion(&to, region.x, region.y, 0, &from, nullptr);
    transition(m_list.Get(), target.resource.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kSampled,
               subresource);
    return true;
}

ID3D12PipelineState* D3D12Device::blitPipeline(DXGI_FORMAT format) {
    const auto found = m_blitPipelines.find(format);
    if (found != m_blitPipelines.end()) return found->second.Get();

    D3D12_GRAPHICS_PIPELINE_STATE_DESC info{};
    info.pRootSignature = m_blitSignature.Get();
    info.VS = {m_blitVertex->GetBufferPointer(), m_blitVertex->GetBufferSize()};
    info.PS = {m_blitFragment->GetBufferPointer(), m_blitFragment->GetBufferSize()};
    info.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    info.SampleMask = ~0u;
    info.SampleDesc.Count = 1;
    info.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    info.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    info.RasterizerState.DepthClipEnable = TRUE;
    info.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    info.NumRenderTargets = 1;
    info.RTVFormats[0] = format;

    ComPtr<ID3D12PipelineState> state;
    if (!check(m_device->CreateGraphicsPipelineState(&info, IID_PPV_ARGS(&state)), "blit pipeline"))
        return nullptr;
    return m_blitPipelines.emplace(format, std::move(state)).first->second.Get();
}

bool D3D12Device::drawBlit(ID3D12GraphicsCommandList* list, GpuDescriptors& views,
                           const BlitSource& source, D3D12_CPU_DESCRIPTOR_HANDLE target,
                           DXGI_FORMAT targetFormat, const Rect& area,
                           const std::array<float, 4>& uv, bool linear) {
    ID3D12PipelineState* state = blitPipeline(targetFormat);
    DescriptorTable table;
    if (!state || !views.allocate(1, table)) return false;

    D3D12_SHADER_RESOURCE_VIEW_DESC view{};
    view.Format = source.format;
    view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    view.Shader4ComponentMapping = source.mapping;
    view.Texture2DArray.MostDetailedMip = source.level;
    view.Texture2DArray.MipLevels = 1;
    view.Texture2DArray.FirstArraySlice = source.layer;
    view.Texture2DArray.ArraySize = 1;
    m_device->CreateShaderResourceView(source.resource, &view, table.cpu);

    std::array<uint32_t, 5> constants{};
    std::memcpy(constants.data(), uv.data(), sizeof(uv));
    constants[4] = linear ? 1 : 0;

    ID3D12DescriptorHeap* heap = views.heap();
    list->SetDescriptorHeaps(1, &heap);
    list->SetGraphicsRootSignature(m_blitSignature.Get());
    list->SetPipelineState(state);
    list->SetGraphicsRoot32BitConstants(0, static_cast<UINT>(constants.size()), constants.data(),
                                        0);
    list->SetGraphicsRootDescriptorTable(1, table.gpu);
    list->OMSetRenderTargets(1, &target, FALSE, nullptr);
    const D3D12_VIEWPORT viewport{static_cast<float>(area.x),
                                  static_cast<float>(area.y),
                                  static_cast<float>(area.width),
                                  static_cast<float>(area.height),
                                  0.0f,
                                  1.0f};
    const D3D12_RECT scissor{area.x, area.y, area.x + static_cast<LONG>(area.width),
                             area.y + static_cast<LONG>(area.height)};
    list->RSSetViewports(1, &viewport);
    list->RSSetScissorRects(1, &scissor);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->DrawInstanced(3, 1, 0, 0);
    return true;
}

bool D3D12Device::recordMipmaps(ID3D12GraphicsCommandList* list, GpuDescriptors& views,
                                const Texture& texture) {
    const TextureShape& shape = texture.shape;
    for (uint32_t layer = 0; layer < shape.layers; ++layer) {
        for (uint32_t level = 1; level < shape.levels; ++level) {
            const UINT subresource = level + layer * shape.levels;
            D3D12_RENDER_TARGET_VIEW_DESC target{};
            target.Format = viewFormat(shape.format);
            target.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            target.Texture2DArray.MipSlice = level;
            target.Texture2DArray.FirstArraySlice = layer;
            target.Texture2DArray.ArraySize = 1;
            m_device->CreateRenderTargetView(texture.resource.Get(), &target, m_scratchRtv);

            transition(list, texture.resource.Get(), kSampled, D3D12_RESOURCE_STATE_RENDER_TARGET,
                       subresource);
            const BlitSource source{texture.resource.Get(), viewFormat(shape.format),
                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, level - 1, layer};
            const bool drawn =
                drawBlit(list, views, source, m_scratchRtv, viewFormat(shape.format),
                         {0, 0, mipSize(shape.width, level), mipSize(shape.height, level)},
                         {0.0f, 0.0f, 1.0f, 1.0f}, true);
            transition(list, texture.resource.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kSampled,
                       subresource);
            if (!drawn) return false;
        }
    }
    return true;
}

bool D3D12Device::generateMipmaps(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || found == m_textures.end()) {
        logging::error("d3d12", "mipmaps are generated inside a frame, outside a pass");
        return false;
    }
    const TextureShape& shape = found->second.shape;
    if (shape.levels < 2 || found->second.depth || isCompressed(shape.format) ||
        !mipmappable(shape.format)) {
        logging::error("d3d12", "mipmaps cannot be generated for this texture");
        return false;
    }
    return recordMipmaps(m_list.Get(), m_frames[m_frameIndex].views, found->second);
}

ID3D12Resource* D3D12Device::resolveSamples(Texture& texture) {
    if (texture.shape.samples == 1) return texture.resource.Get();
    if (!texture.resolved) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC info{};
        info.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        info.Width = texture.shape.width;
        info.Height = texture.shape.height;
        info.DepthOrArraySize = 1;
        info.MipLevels = 1;
        info.Format = resourceFormat(texture.shape.format);
        info.SampleDesc.Count = 1;
        if (!check(m_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &info, kSampled,
                                                     nullptr, IID_PPV_ARGS(&texture.resolved)),
                   "CreateCommittedResource"))
            return nullptr;
    }
    ID3D12Resource* source = texture.resource.Get();
    ID3D12Resource* target = texture.resolved.Get();
    transition(m_list.Get(), source, kSampled, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
    transition(m_list.Get(), target, kSampled, D3D12_RESOURCE_STATE_RESOLVE_DEST);
    m_list->ResolveSubresource(target, 0, source, 0, viewFormat(texture.shape.format));
    transition(m_list.Get(), source, D3D12_RESOURCE_STATE_RESOLVE_SOURCE, kSampled);
    transition(m_list.Get(), target, D3D12_RESOURCE_STATE_RESOLVE_DEST, kSampled);
    return target;
}

bool D3D12Device::blit(const BlitDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const auto source = m_textures.find(desc.source.id);
    const auto target = m_textures.find(desc.target.id);
    const bool window = !desc.target;
    if (!m_recording || m_inPass || source == m_textures.end() ||
        (window ? m_headless
                : target == m_textures.end() || !target->second.renderTarget ||
                      desc.target.id == desc.source.id)) {
        logging::error("d3d12",
                       "a blit copies a texture into another render target, outside a pass");
        return false;
    }
    const TextureShape windowShape{TextureFormat::RGBA8, m_swapWidth, m_swapHeight};
    Texture& input = source->second;
    const TextureShape& outputShape = window ? windowShape : target->second.shape;
    Rect from;
    Rect to;
    if (!resolveBlit(desc, input.shape, outputShape, "d3d12", from, to)) return false;

    if (input.depth) {
        ID3D12Resource* reads = input.resource.Get();
        ID3D12Resource* writes = target->second.resource.Get();
        transition(m_list.Get(), reads, kSampled, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(m_list.Get(), writes, kSampled, D3D12_RESOURCE_STATE_COPY_DEST);
        m_list->CopyResource(writes, reads);
        transition(m_list.Get(), reads, D3D12_RESOURCE_STATE_COPY_SOURCE, kSampled);
        transition(m_list.Get(), writes, D3D12_RESOURCE_STATE_COPY_DEST, kSampled);
        return true;
    }

    ID3D12Resource* pixels = resolveSamples(input);
    if (!pixels) return false;
    const auto width = static_cast<float>(input.shape.width);
    const auto height = static_cast<float>(input.shape.height);
    std::array<float, 4> area{
        static_cast<float>(from.x) / width, static_cast<float>(from.y) / height,
        static_cast<float>(from.width) / width, static_cast<float>(from.height) / height};
    if (desc.flipX) {
        area[0] += area[2];
        area[2] = -area[2];
    }
    if (desc.flipY) {
        area[1] += area[3];
        area[3] = -area[3];
    }

    const bool linear = desc.filter == Filter::Linear && isFilterable(input.shape.format);
    const BlitSource sample{pixels, viewFormat(input.shape.format), input.mapping, 0, 0};
    if (window)
        return drawBlit(m_list.Get(), m_frames[m_frameIndex].views, sample,
                        m_backViews[m_backIndex], kWindowFormat, to, area, linear);

    ID3D12Resource* output = target->second.resource.Get();
    transition(m_list.Get(), output, kSampled, D3D12_RESOURCE_STATE_RENDER_TARGET, 0);
    const bool drawn =
        drawBlit(m_list.Get(), m_frames[m_frameIndex].views, sample, target->second.rtv,
                 viewFormat(outputShape.format), to, area, linear);
    transition(m_list.Get(), output, D3D12_RESOURCE_STATE_RENDER_TARGET, kSampled, 0);
    return drawn;
}

bool D3D12Device::recordReadback(ID3D12GraphicsCommandList* list, const Texture& texture,
                                 std::span<const Rect> areas, Readback& readback) {
    const TextureShape& shape = texture.shape;
    const uint32_t pixel = formatBlock(shape.format).bytes;
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> placed;
    size_t size = 0;
    for (const Rect& area : areas) {
        const uint32_t width = texture.depth ? shape.width : area.width;
        const uint32_t height = texture.depth ? shape.height : area.height;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT entry{};
        entry.Offset = alignUp(size, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        entry.Footprint = {
            texture.depth ? DXGI_FORMAT_R32_TYPELESS : viewFormat(shape.format), width, height, 1,
            static_cast<UINT>(alignUp(size_t{width} * pixel, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))};
        const size_t skip = texture.depth
                                ? size_t{entry.Footprint.RowPitch} * static_cast<size_t>(area.y) +
                                      static_cast<size_t>(area.x) * pixel
                                : 0;
        readback.regions.push_back({static_cast<size_t>(entry.Offset) + skip,
                                    entry.Footprint.RowPitch, size_t{area.width} * pixel,
                                    area.height});
        readback.size += size_t{area.width} * area.height * pixel;
        size = entry.Offset + size_t{entry.Footprint.RowPitch} * height;
        placed.push_back(entry);
    }
    readback.buffer = allocate(D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!readback.buffer) return false;

    transition(list, texture.resource.Get(), kSampled, D3D12_RESOURCE_STATE_COPY_SOURCE, 0);
    const auto from = subresourceLocation(texture.resource.Get(), 0);
    for (size_t i = 0; i < areas.size(); ++i) {
        const Rect& area = areas[i];
        const auto to = bufferLocation(readback.buffer.Get(), placed[i]);
        const D3D12_BOX box{static_cast<UINT>(area.x),
                            static_cast<UINT>(area.y),
                            0,
                            static_cast<UINT>(area.x) + area.width,
                            static_cast<UINT>(area.y) + area.height,
                            1};
        list->CopyTextureRegion(&to, 0, 0, 0, &from, texture.depth ? nullptr : &box);
    }
    transition(list, texture.resource.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kSampled, 0);
    return true;
}

namespace {

bool copyOut(const Readback& readback, std::span<std::byte> pixels) {
    void* mapped = nullptr;
    if (!check(readback.buffer->Map(0, nullptr, &mapped), "Map")) return false;
    std::byte* out = pixels.data();
    for (const ReadbackRegion& region : readback.regions) {
        const std::byte* in = static_cast<const std::byte*>(mapped) + region.offset;
        for (uint32_t row = 0; row < region.rows; ++row) {
            std::memcpy(out, in + row * region.rowPitch, region.rowBytes);
            out += region.rowBytes;
        }
    }
    const D3D12_RANGE none{0, 0};
    readback.buffer->Unmap(0, &none);
    return true;
}

} // namespace

bool D3D12Device::readTexture(TextureHandle texture, std::span<std::byte> pixels) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_textures.find(texture.id);
    if (m_recording || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("d3d12", "only render targets can be read, outside a frame");
        return false;
    }
    std::vector<Rect> areas;
    size_t expected = 0;
    if (!resolveReadback(found->second.shape, {}, "d3d12", areas, expected)) return false;
    if (pixels.size() != expected) {
        logging::error("d3d12", "readback buffer size does not match the texture");
        return false;
    }

    Readback readback;
    if (!submitOnce(
            [&](Submission& submission) {
                return recordReadback(submission.list.Get(), found->second, areas, readback);
            },
            true))
        return false;
    return copyOut(readback, pixels);
}

ReadbackHandle D3D12Device::readback(TextureHandle texture, std::span<const Rect> areas) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("d3d12",
                       "a readback takes a render target, inside a frame and outside a pass");
        return {};
    }
    std::vector<Rect> resolved;
    size_t size = 0;
    if (!resolveReadback(found->second.shape, areas, "d3d12", resolved, size)) return {};

    Readback readback;
    if (!recordReadback(m_list.Get(), found->second, resolved, readback)) return {};
    readback.frame = m_frameValue + 1;

    const uint32_t id = m_nextId++;
    m_readbacks.emplace(id, std::move(readback));
    return {id};
}

ReadbackStatus D3D12Device::collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_readbacks.find(readback.id);
    if (found == m_readbacks.end() || pixels.size() != found->second.size) {
        logging::error("d3d12", "unknown readback, or its buffer has the wrong size");
        return ReadbackStatus::Failed;
    }
    if (isLost()) return ReadbackStatus::Failed;
    if (m_frameFence->GetCompletedValue() < found->second.frame) return ReadbackStatus::Pending;
    const bool ok = copyOut(found->second, pixels);
    m_readbacks.erase(found);
    return ok ? ReadbackStatus::Ready : ReadbackStatus::Failed;
}

} // namespace stratus::d3d12
