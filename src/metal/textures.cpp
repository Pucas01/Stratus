#include "metal/device.h"
#include "stratus/log.h"

#include <cstring>

namespace stratus::metal {
namespace {

constexpr const char* kBlitSource = R"(
#include <metal_stdlib>
using namespace metal;

struct Varyings {
    float4 position [[position]];
    float2 uv;
};

vertex Varyings blitVertex(uint index [[vertex_id]], constant float4& area [[buffer(0)]]) {
    float2 corner = float2((index << 1) & 2, index & 2);
    Varyings output;
    output.position = float4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
    output.uv = area.xy + corner * area.zw;
    return output;
}

fragment float4 blitFragment(Varyings input [[stage_in]], texture2d<float> source [[texture(0)]],
                             sampler state [[sampler(0)]]) {
    return source.sample(state, input.uv, level(0));
}
)";

MTL::TextureSwizzle componentSwizzle(Swizzle swizzle, MTL::TextureSwizzle identity) {
    switch (swizzle) {
        case Swizzle::Identity: return identity;
        case Swizzle::Zero: return MTL::TextureSwizzleZero;
        case Swizzle::One: return MTL::TextureSwizzleOne;
        case Swizzle::Red: return MTL::TextureSwizzleRed;
        case Swizzle::Green: return MTL::TextureSwizzleGreen;
        case Swizzle::Blue: return MTL::TextureSwizzleBlue;
        case Swizzle::Alpha: return MTL::TextureSwizzleAlpha;
    }
    return identity;
}

void copyIn(MTL::BlitCommandEncoder* encoder, MTL::Buffer* buffer, NS::UInteger offset,
            MTL::Texture* texture, const TextureShape& shape, const TextureRegion& region) {
    encoder->copyFromBuffer(buffer, offset, textureBytes(shape.format, region.width, 1),
                            textureBytes(shape.format, region.width, region.height),
                            MTL::Size::Make(region.width, region.height, 1), texture, region.layer,
                            region.mipLevel, MTL::Origin::Make(region.x, region.y, 0));
}

} // namespace

MTL::PixelFormat pixelFormat(TextureFormat format) {
    switch (format) {
        case TextureFormat::RGBA8: return MTL::PixelFormatRGBA8Unorm;
        case TextureFormat::RGBA8Srgb: return MTL::PixelFormatRGBA8Unorm_sRGB;
        case TextureFormat::R8: return MTL::PixelFormatR8Unorm;
        case TextureFormat::RG8: return MTL::PixelFormatRG8Unorm;
        case TextureFormat::RGB565: return MTL::PixelFormatB5G6R5Unorm;
        case TextureFormat::R16F: return MTL::PixelFormatR16Float;
        case TextureFormat::RG16F: return MTL::PixelFormatRG16Float;
        case TextureFormat::RGBA16F: return MTL::PixelFormatRGBA16Float;
        case TextureFormat::R32F: return MTL::PixelFormatR32Float;
        case TextureFormat::R32Uint: return MTL::PixelFormatR32Uint;
        case TextureFormat::RG32F: return MTL::PixelFormatRG32Float;
        case TextureFormat::RGBA32F: return MTL::PixelFormatRGBA32Float;
        case TextureFormat::R16Snorm: return MTL::PixelFormatR16Snorm;
        case TextureFormat::BC1: return MTL::PixelFormatBC1_RGBA;
        case TextureFormat::BC1Srgb: return MTL::PixelFormatBC1_RGBA_sRGB;
        case TextureFormat::BC2: return MTL::PixelFormatBC2_RGBA;
        case TextureFormat::BC2Srgb: return MTL::PixelFormatBC2_RGBA_sRGB;
        case TextureFormat::BC3: return MTL::PixelFormatBC3_RGBA;
        case TextureFormat::BC3Srgb: return MTL::PixelFormatBC3_RGBA_sRGB;
        case TextureFormat::BC7: return MTL::PixelFormatBC7_RGBAUnorm;
        case TextureFormat::BC7Srgb: return MTL::PixelFormatBC7_RGBAUnorm_sRGB;
        case TextureFormat::ASTC4x4: return MTL::PixelFormatASTC_4x4_LDR;
        case TextureFormat::ASTC4x4Srgb: return MTL::PixelFormatASTC_4x4_sRGB;
        case TextureFormat::Depth32F: return MTL::PixelFormatDepth32Float;
        case TextureFormat::DepthStencil: return MTL::PixelFormatDepth32Float_Stencil8;
    }
    return MTL::PixelFormatInvalid;
}

bool MetalDevice::supportsFormat(TextureFormat format) const {
    const AutoreleasePool pool;
    if (isAstc(format) || format == TextureFormat::RGB565)
        return m_device->supportsFamily(MTL::GPUFamilyApple2);
    if (isCompressed(format)) {
        if (__builtin_available(macOS 11.0, iOS 16.4, *))
            return m_device->supportsBCTextureCompression();
        return false;
    }
    return true;
}

bool MetalDevice::createBlitLibrary() {
    NS::Error* error = nullptr;
    const auto options = own(MTL::CompileOptions::alloc()->init());
    m_blitLibrary = own(m_device->newLibrary(
        NS::String::string(kBlitSource, NS::UTF8StringEncoding), options.get(), &error));
    return check(m_blitLibrary.get(), error, "blit shader");
}

MTL::RenderPipelineState* MetalDevice::blitPipeline(MTL::PixelFormat format) {
    const auto key = static_cast<uint32_t>(format);
    const auto found = m_blitPipelines.find(key);
    if (found != m_blitPipelines.end()) return found->second.get();

    const auto vertex =
        own(m_blitLibrary->newFunction(NS::String::string("blitVertex", NS::UTF8StringEncoding)));
    const auto fragment =
        own(m_blitLibrary->newFunction(NS::String::string("blitFragment", NS::UTF8StringEncoding)));
    const auto info = own(MTL::RenderPipelineDescriptor::alloc()->init());
    info->setVertexFunction(vertex.get());
    info->setFragmentFunction(fragment.get());
    info->colorAttachments()->object(0)->setPixelFormat(format);

    NS::Error* error = nullptr;
    auto state = own(m_device->newRenderPipelineState(info.get(), &error));
    if (!check(state.get(), error, "blit pipeline")) return nullptr;
    return m_blitPipelines.emplace(key, std::move(state)).first->second.get();
}

bool MetalDevice::submitOnce(const std::function<void(MTL::BlitCommandEncoder*)>& record,
                             bool wait) {
    MTL::CommandBuffer* commands = m_queue->commandBuffer();
    MTL::BlitCommandEncoder* encoder = commands->blitCommandEncoder();
    if (!check(encoder, nullptr, "blitCommandEncoder")) return false;
    record(encoder);
    encoder->endEncoding();
    if (!wait) {
        watch(commands, "upload");
        commands->commit();
        return true;
    }
    commands->commit();
    commands->waitUntilCompleted();
    return check(commands->status() == MTL::CommandBufferStatusCompleted ? commands : nullptr,
                 commands->error(), "upload");
}

TextureHandle MetalDevice::makeTexture(const TextureDesc& desc) {
    const AutoreleasePool pool;
    TextureShape shape;
    if (!resolveTexture(desc, "metal", shape) || !validSize(shape, desc.type, m_limits, "metal"))
        return {};
    if (!isDepth(shape.format) && !supportsFormat(shape.format)) {
        logging::error("metal", "texture format is not supported by this adapter");
        return {};
    }
    if (!validSamples(shape.samples, sampleCounts(), "metal")) return {};
    if (desc.generateMipmaps && !isFilterable(shape.format)) {
        logging::error("metal", "mipmaps cannot be generated for this format");
        return {};
    }

    const bool array = desc.type == TextureType::Texture2DArray;
    const auto info = own(MTL::TextureDescriptor::alloc()->init());
    const bool cube = desc.type == TextureType::Cube;
    info->setTextureType(shape.samples > 1 ? MTL::TextureType2DMultisample
                         : cube            ? MTL::TextureTypeCube
                         : array           ? MTL::TextureType2DArray
                                           : MTL::TextureType2D);
    info->setSampleCount(shape.samples);
    info->setPixelFormat(pixelFormat(shape.format));
    info->setWidth(shape.width);
    info->setHeight(shape.height);
    info->setArrayLength(cube ? 1 : shape.layers);
    info->setMipmapLevelCount(shape.levels);
    info->setStorageMode(MTL::StorageModePrivate);
    MTL::TextureUsage usage = MTL::TextureUsageShaderRead;
    if (desc.renderTarget) usage |= MTL::TextureUsageRenderTarget;
    info->setUsage(usage);
    if (desc.swizzle != ComponentMapping{})
        info->setSwizzle(MTL::TextureSwizzleChannels{
            componentSwizzle(desc.swizzle.r, MTL::TextureSwizzleRed),
            componentSwizzle(desc.swizzle.g, MTL::TextureSwizzleGreen),
            componentSwizzle(desc.swizzle.b, MTL::TextureSwizzleBlue),
            componentSwizzle(desc.swizzle.a, MTL::TextureSwizzleAlpha)});

    Texture texture;
    texture.handle = own(m_device->newTexture(info.get()));
    if (!check(texture.handle.get(), nullptr, "newTexture")) return {};
    texture.renderTarget = desc.renderTarget;
    texture.depth = isDepth(shape.format);
    texture.shape = shape;

    if (!texture.depth && shape.samples > 1 && !clearSamples(texture.handle.get())) return {};
    if (!texture.depth && shape.samples == 1) {
        const uint32_t levels = desc.generateMipmaps ? 1 : shape.levels;
        const size_t expected = textureDataBytes(shape, levels);
        const auto staging = own(m_device->newBuffer(expected, MTL::ResourceStorageModeShared));
        if (!check(staging.get(), nullptr, "newBuffer")) return {};
        if (desc.data.empty())
            std::memset(staging->contents(), 0, expected);
        else
            std::memcpy(staging->contents(), desc.data.data(), expected);

        const bool ok = submitOnce([&](MTL::BlitCommandEncoder* encoder) {
            NS::UInteger offset = 0;
            for (uint32_t level = 0; level < levels; ++level) {
                for (uint32_t layer = 0; layer < shape.layers; ++layer) {
                    const TextureRegion region{
                        0,     0,    mipSize(shape.width, level), mipSize(shape.height, level),
                        layer, level};
                    copyIn(encoder, staging.get(), offset, texture.handle.get(), shape, region);
                    offset += textureBytes(shape.format, region.width, region.height);
                }
            }
            if (desc.generateMipmaps && shape.levels > 1)
                encoder->generateMipmaps(texture.handle.get());
        });
        if (!ok) return {};
    }

    const std::lock_guard lock(m_mutex);
    const uint32_t id = m_nextId++;
    m_textures.emplace(id, std::move(texture));
    return {id};
}

bool MetalDevice::updateTexture(TextureHandle texture, const TextureRegion& region,
                                std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_encoder || found == m_textures.end()) {
        logging::error("metal", "textures are updated inside a frame, outside a render pass");
        return false;
    }
    const Texture& target = found->second;
    if (!validRegion(target.shape, region, data.size(), "metal")) return false;

    const BufferSlice slice =
        m_staging[m_frameIndex].reserve(BufferUsage::Storage, data.size(), [&](size_t capacity) {
            return allocateBuffer(capacity, BufferUsage::Storage, true);
        });
    if (!slice) return false;
    MTL::Buffer* staging = m_buffers.at(slice.buffer.id).handle.get();
    std::memcpy(static_cast<std::byte*>(staging->contents()) + slice.offset, data.data(),
                data.size());

    MTL::BlitCommandEncoder* encoder = m_commands->blitCommandEncoder();
    copyIn(encoder, staging, slice.offset, target.handle.get(), target.shape, region);
    encoder->endEncoding();
    return true;
}

bool MetalDevice::generateMipmaps(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_encoder || found == m_textures.end()) {
        logging::error("metal", "mipmaps are generated inside a frame, outside a pass");
        return false;
    }
    const TextureShape& shape = found->second.shape;
    if (shape.levels < 2 || isCompressed(shape.format) || !mipmappable(shape.format)) {
        logging::error("metal", "mipmaps cannot be generated for this texture");
        return false;
    }
    MTL::BlitCommandEncoder* encoder = m_commands->blitCommandEncoder();
    encoder->generateMipmaps(found->second.handle.get());
    encoder->endEncoding();
    return true;
}

bool MetalDevice::blit(const BlitDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto source = m_textures.find(desc.source.id);
    const auto target = m_textures.find(desc.target.id);
    const bool window = !desc.target;
    if (!m_recording || m_encoder || source == m_textures.end() ||
        (window ? m_headless
                : target == m_textures.end() || !target->second.renderTarget ||
                      desc.target.id == desc.source.id)) {
        logging::error("metal",
                       "a blit copies a texture into another render target, outside a pass");
        return false;
    }
    MTL::Texture* output = window ? m_drawable->texture() : target->second.handle.get();
    const TextureShape windowShape{TextureFormat::RGBA8, static_cast<uint32_t>(output->width()),
                                   static_cast<uint32_t>(output->height())};
    const Texture& input = source->second;
    const TextureShape& outputShape = window ? windowShape : target->second.shape;
    Rect from;
    Rect to;
    if (!resolveBlit(desc, input.shape, outputShape, "metal", from, to)) return false;

    if (input.depth) {
        MTL::BlitCommandEncoder* encoder = m_commands->blitCommandEncoder();
        encoder->copyFromTexture(input.handle.get(), 0, 0, MTL::Origin::Make(0, 0, 0),
                                 MTL::Size::Make(from.width, from.height, 1), output, 0, 0,
                                 MTL::Origin::Make(0, 0, 0));
        encoder->endEncoding();
        return true;
    }

    MTL::RenderPipelineState* state = blitPipeline(output->pixelFormat());
    if (!state) return false;
    MTL::Texture* pixels = resolveSamples(source->second);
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

    const auto samplerInfo = own(MTL::SamplerDescriptor::alloc()->init());
    const bool linear = desc.filter == Filter::Linear && isFilterable(input.shape.format);
    const MTL::SamplerMinMagFilter filtering =
        linear ? MTL::SamplerMinMagFilterLinear : MTL::SamplerMinMagFilterNearest;
    samplerInfo->setMinFilter(filtering);
    samplerInfo->setMagFilter(filtering);
    const auto sampler = own(m_device->newSamplerState(samplerInfo.get()));

    MTL::RenderPassDescriptor* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* color = pass->colorAttachments()->object(0);
    color->setTexture(output);
    color->setLoadAction(MTL::LoadActionLoad);
    color->setStoreAction(MTL::StoreActionStore);

    MTL::RenderCommandEncoder* encoder = m_commands->renderCommandEncoder(pass);
    encoder->setRenderPipelineState(state);
    encoder->setViewport(MTL::Viewport{static_cast<double>(to.x), static_cast<double>(to.y),
                                       static_cast<double>(to.width),
                                       static_cast<double>(to.height), 0.0, 1.0});
    encoder->setVertexBytes(area.data(), sizeof(area), 0);
    encoder->setFragmentTexture(pixels, 0);
    encoder->setFragmentSamplerState(sampler.get(), 0);
    encoder->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger{0}, NS::UInteger{3});
    encoder->endEncoding();
    return true;
}

void MetalDevice::recordReadback(MTL::BlitCommandEncoder* encoder, const Texture& texture,
                                 MTL::Buffer* buffer, std::span<const Rect> areas) {
    const MTL::BlitOption option = texture.shape.format == TextureFormat::DepthStencil
                                       ? MTL::BlitOptionDepthFromDepthStencil
                                       : MTL::BlitOptionNone;
    NS::UInteger offset = 0;
    for (const Rect& area : areas) {
        const NS::UInteger row = NS::UInteger{area.width} * formatBlock(texture.shape.format).bytes;
        encoder->copyFromTexture(texture.handle.get(), 0, 0, MTL::Origin::Make(area.x, area.y, 0),
                                 MTL::Size::Make(area.width, area.height, 1), buffer, offset, row,
                                 row * area.height, option);
        offset += row * area.height;
    }
}

bool MetalDevice::readTexture(TextureHandle texture, std::span<std::byte> pixels) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto found = m_textures.find(texture.id);
    if (m_recording || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("metal", "only render targets can be read, outside a frame");
        return false;
    }
    std::vector<Rect> areas;
    size_t expected = 0;
    if (!resolveReadback(found->second.shape, {}, "metal", areas, expected)) return false;
    if (pixels.size() != expected) {
        logging::error("metal", "readback buffer size does not match the texture");
        return false;
    }

    const auto buffer = own(m_device->newBuffer(expected, MTL::ResourceStorageModeShared));
    if (!check(buffer.get(), nullptr, "newBuffer")) return false;
    const auto record = [&](MTL::BlitCommandEncoder* encoder) {
        recordReadback(encoder, found->second, buffer.get(), areas);
    };
    if (!submitOnce(record, true)) return false;
    std::memcpy(pixels.data(), buffer->contents(), expected);
    return true;
}

ReadbackHandle MetalDevice::readback(TextureHandle texture, std::span<const Rect> areas) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_encoder || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("metal",
                       "a readback takes a render target, inside a frame and outside a pass");
        return {};
    }
    std::vector<Rect> resolved;
    size_t size = 0;
    if (!resolveReadback(found->second.shape, areas, "metal", resolved, size)) return {};

    Readback readback;
    readback.buffer = own(m_device->newBuffer(size, MTL::ResourceStorageModeShared));
    if (!check(readback.buffer.get(), nullptr, "newBuffer")) return {};
    readback.commands = m_commands;
    MTL::BlitCommandEncoder* encoder = m_commands->blitCommandEncoder();
    recordReadback(encoder, found->second, readback.buffer.get(), resolved);
    encoder->endEncoding();

    const uint32_t id = m_nextId++;
    m_readbacks.emplace(id, std::move(readback));
    return {id};
}

ReadbackStatus MetalDevice::collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const auto found = m_readbacks.find(readback.id);
    if (found == m_readbacks.end() || pixels.size() != found->second.buffer->length()) {
        logging::error("metal", "unknown readback, or its buffer has the wrong size");
        return ReadbackStatus::Failed;
    }
    const MTL::CommandBufferStatus status = found->second.commands->status();
    if (isLost()) return ReadbackStatus::Failed;
    if (status != MTL::CommandBufferStatusCompleted && status != MTL::CommandBufferStatusError)
        return ReadbackStatus::Pending;
    const bool ok = status == MTL::CommandBufferStatusCompleted;
    if (ok) std::memcpy(pixels.data(), found->second.buffer->contents(), pixels.size());
    m_readbacks.erase(found);
    return ok ? ReadbackStatus::Ready : ReadbackStatus::Failed;
}

} // namespace stratus::metal
