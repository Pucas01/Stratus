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

kernel void copyBytes(device const uchar* source [[buffer(0)]],
                      device uchar* target [[buffer(1)]],
                      constant uint2& range [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < range.y) target[range.x + id] = source[id];
}

kernel void clearFloat2D(texture2d<float, access::write> dst [[texture(0)]],
                         constant float4& color [[buffer(0)]],
                         uint2 id [[thread_position_in_grid]]) {
    if (id.x < dst.get_width() && id.y < dst.get_height())
        dst.write(color, id);
}

kernel void clearFloat2DArray(texture2d_array<float, access::write> dst [[texture(0)]],
                              constant float4& color [[buffer(0)]],
                              uint3 id [[thread_position_in_grid]]) {
    if (id.x < dst.get_width() && id.y < dst.get_height() && id.z < dst.get_array_size())
        dst.write(color, id.xy, id.z);
}

kernel void clearUint2D(texture2d<uint, access::write> dst [[texture(0)]],
                        constant uint4& color [[buffer(0)]],
                        uint2 id [[thread_position_in_grid]]) {
    if (id.x < dst.get_width() && id.y < dst.get_height())
        dst.write(color, id);
}

kernel void clearUint2DArray(texture2d_array<uint, access::write> dst [[texture(0)]],
                             constant uint4& color [[buffer(0)]],
                             uint3 id [[thread_position_in_grid]]) {
    if (id.x < dst.get_width() && id.y < dst.get_height() && id.z < dst.get_array_size())
        dst.write(color, id.xy, id.z);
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

bool MetalDevice::supportsStorage(TextureFormat format) const {
    return isStorageFormat(format);
}

bool MetalDevice::createBlitLibrary() {
    NS::Error* error = nullptr;
    const auto options = own(MTL::CompileOptions::alloc()->init());
    m_blitLibrary = own(m_device->newLibrary(metalString(kBlitSource), options.get(), &error));
    if (!check(m_blitLibrary.get(), error, "blit shader")) return false;

    const auto makeKernel = [&](const char* name) -> NS::SharedPtr<MTL::ComputePipelineState> {
        const auto function = own(m_blitLibrary->newFunction(metalString(name)));
        if (!check(function.get(), nullptr, name)) return {};
        NS::Error* pipelineError = nullptr;
        auto pipeline = own(m_device->newComputePipelineState(function.get(), &pipelineError));
        if (!check(pipeline.get(), pipelineError, name)) return {};
        return pipeline;
    };
    m_copyBytes = makeKernel("copyBytes");
    m_clearFloat2D = makeKernel("clearFloat2D");
    m_clearFloat2DArray = makeKernel("clearFloat2DArray");
    m_clearUint2D = makeKernel("clearUint2D");
    m_clearUint2DArray = makeKernel("clearUint2DArray");
    return m_copyBytes && m_clearFloat2D && m_clearFloat2DArray && m_clearUint2D &&
           m_clearUint2DArray;
}

MTL::RenderPipelineState* MetalDevice::blitPipeline(MTL::PixelFormat format) {
    for (const auto& [cachedFormat, cachedState] : m_blitPipelines)
        if (cachedFormat == format) return cachedState.get();

    const auto vertex = own(m_blitLibrary->newFunction(metalString("blitVertex")));
    const auto fragment = own(m_blitLibrary->newFunction(metalString("blitFragment")));
    const auto info = own(MTL::RenderPipelineDescriptor::alloc()->init());
    info->setVertexFunction(vertex.get());
    info->setFragmentFunction(fragment.get());
    info->colorAttachments()->object(0)->setPixelFormat(format);

    NS::Error* error = nullptr;
    auto state = own(m_device->newRenderPipelineState(info.get(), &error));
    if (!check(state.get(), error, "blit pipeline")) return nullptr;
    m_blitPipelines.emplace_back(format, std::move(state));
    return m_blitPipelines.back().second.get();
}

bool MetalDevice::flushUploads(bool wait) {
    const std::lock_guard lock(m_mutex);
    if (!m_pendingUploads) return true;
    NS::SharedPtr<MTL::CommandBuffer> commands = std::move(m_pendingUploads);
    if (m_pendingBlit) {
        m_pendingBlit->endEncoding();
        m_pendingBlit.reset();
    }
    m_pendingUploadBytes = 0;
    m_pendingUploadCount = 0;

    if (!wait) {
        watch(commands.get(), "upload");
        commands->commit();
        return true;
    }
    commands->commit();
    commands->waitUntilCompleted();
    return check(commands->status() == MTL::CommandBufferStatusCompleted ? commands.get() : nullptr,
                 commands->error(), "upload");
}

bool MetalDevice::submitOnce(const std::function<void(MTL::BlitCommandEncoder*)>& record,
                             bool wait, size_t stagedBytes) {
    constexpr size_t kMaxPendingBytes = 64 * 1024 * 1024;
    constexpr uint32_t kMaxPendingUploads = 512;
    const std::lock_guard lock(m_mutex);
    if (!m_pendingUploads) {
        m_pendingUploads = keep(m_queue->commandBuffer());
        if (!check(m_pendingUploads.get(), nullptr, "commandBuffer")) return false;
        m_pendingBlit = keep(m_pendingUploads->blitCommandEncoder());
        if (!check(m_pendingBlit.get(), nullptr, "blitCommandEncoder")) {
            m_pendingUploads.reset();
            return false;
        }
    }
    record(m_pendingBlit.get());
    m_pendingUploadBytes += stagedBytes;
    ++m_pendingUploadCount;
    if (!wait && !m_recording && m_pendingUploadBytes < kMaxPendingBytes &&
        m_pendingUploadCount < kMaxPendingUploads)
        return true;
    return flushUploads(wait);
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
    if (!validSamples(shape.samples, m_sampleCounts, "metal")) return {};
    if (desc.storage &&
        (desc.type == TextureType::Cube || shape.samples > 1 || !supportsStorage(shape.format))) {
        logging::error("metal", "this texture cannot be used as a storage texture");
        return {};
    }
    if (desc.generateMipmaps && !isFilterable(shape.format)) {
        logging::error("metal", "mipmaps cannot be generated for this format");
        return {};
    }

    const bool array = desc.type == TextureType::Texture2DArray;
    const auto info = own(MTL::TextureDescriptor::alloc()->init());
    const bool cube = desc.type == TextureType::Cube;
    const MTL::TextureType mtlType = shape.samples > 1 ? MTL::TextureType2DMultisample
                                     : cube            ? MTL::TextureTypeCube
                                     : array           ? MTL::TextureType2DArray
                                                       : MTL::TextureType2D;
    info->setTextureType(mtlType);
    info->setSampleCount(shape.samples);
    info->setPixelFormat(pixelFormat(shape.format));
    info->setWidth(shape.width);
    info->setHeight(shape.height);
    info->setArrayLength(cube ? 1 : shape.layers);
    info->setMipmapLevelCount(shape.levels);
    const bool memoryless = desc.memoryless && desc.renderTarget && !desc.storage &&
                            desc.data.empty() && m_device->supportsFamily(MTL::GPUFamilyApple1);
    info->setStorageMode(memoryless ? MTL::StorageModeMemoryless : MTL::StorageModePrivate);
    MTL::TextureUsage usage = memoryless ? MTL::TextureUsageRenderTarget : MTL::TextureUsageShaderRead;
    if (desc.renderTarget) usage |= MTL::TextureUsageRenderTarget;
    if (desc.storage) usage |= MTL::TextureUsageShaderWrite;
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
    texture.storage = desc.storage;
    texture.memoryless = memoryless;
    texture.type = desc.type;
    texture.shape = shape;

    if (desc.storage) {
        texture.mipViews.reserve(shape.levels);
        for (uint32_t level = 0; level < shape.levels; ++level) {
            if (level == 0 && shape.levels == 1) {
                texture.mipViews.push_back(texture.handle);
            } else {
                auto view = own(texture.handle->newTextureView(
                    pixelFormat(shape.format), mtlType, NS::Range::Make(level, 1),
                    NS::Range::Make(0, shape.layers)));
                if (!check(view.get(), nullptr, "newTextureView")) return {};
                texture.mipViews.push_back(std::move(view));
            }
        }
    }

    if (!memoryless && !texture.depth && shape.samples > 1 && !clearSamples(texture.handle.get()))
        return {};
    if (!memoryless && !texture.depth && shape.samples == 1) {
        const uint32_t levels = desc.generateMipmaps ? 1 : shape.levels;
        const size_t expected = textureDataBytes(shape, levels);
        auto recordUpload = [&](MTL::BlitCommandEncoder* encoder, MTL::Buffer* src, NS::UInteger baseOffset) {
            NS::UInteger offset = baseOffset;
            for (uint32_t level = 0; level < levels; ++level) {
                for (uint32_t layer = 0; layer < shape.layers; ++layer) {
                    const TextureRegion region{
                        0,     0,    mipSize(shape.width, level), mipSize(shape.height, level),
                        layer, level};
                    copyIn(encoder, src, offset, texture.handle.get(), shape, region);
                    offset += textureBytes(shape.format, region.width, region.height);
                }
            }
            if (desc.generateMipmaps && shape.levels > 1)
                encoder->generateMipmaps(texture.handle.get());
        };

        bool uploaded = false;
        {
            const std::lock_guard lock(m_mutex);
            if (m_recording && !m_encoder) {
                const BufferBinding staging =
                    desc.data.empty() ? stageUpload({}, expected)
                                      : stageUpload(desc.data.first(expected));
                if (staging.handle) {
                    MTL::BlitCommandEncoder* encoder = ensureBlitEncoder();
                    if (!encoder) return {};
                    recordUpload(encoder, staging.handle, staging.offset);
                    uploaded = true;
                }
            }
        }

        if (!uploaded) {
            const auto staging = own(m_device->newBuffer(expected, MTL::ResourceStorageModeShared));
            if (!check(staging.get(), nullptr, "newBuffer")) return {};
            if (desc.data.empty())
                std::memset(staging->contents(), 0, expected);
            else
                std::memcpy(staging->contents(), desc.data.data(), expected);

            const bool ok = submitOnce(
                [&](MTL::BlitCommandEncoder* encoder) {
                    recordUpload(encoder, staging.get(), 0);
                },
                false, expected);
            if (!ok) return {};
        }
    }

    const std::lock_guard lock(m_mutex);
    return {m_textures.insert(std::move(texture))};
}

bool MetalDevice::updateTexture(TextureHandle texture, const TextureRegion& region,
                                std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_encoder || !found) {
        logging::error("metal", "textures are updated inside a frame, outside a render pass");
        return false;
    }
    if (!validRegion(found->shape, region, data.size(), "metal")) return false;
    const BufferBinding staging = stageUpload(data);
    if (!staging.handle) return false;

    MTL::BlitCommandEncoder* encoder = ensureBlitEncoder();
    if (!encoder) return false;
    copyIn(encoder, staging.handle, staging.offset, found->handle.get(), found->shape, region);
    return true;
}

bool MetalDevice::generateMipmaps(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_encoder || !found) {
        logging::error("metal", "mipmaps are generated inside a frame, outside a pass");
        return false;
    }
    const TextureShape& shape = found->shape;
    if (shape.levels < 2 || isCompressed(shape.format) || !mipmappable(shape.format)) {
        logging::error("metal", "mipmaps cannot be generated for this texture");
        return false;
    }
    MTL::BlitCommandEncoder* encoder = ensureBlitEncoder();
    if (!encoder) return false;
    encoder->generateMipmaps(found->handle.get());
    return true;
}

bool MetalDevice::clearTexture(TextureHandle texture, Color value) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_encoder || !found || !found->storage) {
        logging::error("metal",
                       "only storage textures can be cleared, inside a frame and outside a pass");
        return false;
    }
    const bool isUint = found->shape.format == TextureFormat::R32Uint;
    const bool isArray = found->type == TextureType::Texture2DArray;
    MTL::ComputePipelineState* pipeline =
        isUint ? (isArray ? m_clearUint2DArray.get() : m_clearUint2D.get())
               : (isArray ? m_clearFloat2DArray.get() : m_clearFloat2D.get());

    MTL::ComputeCommandEncoder* encoder = ensureComputeEncoder(pipeline);
    if (!encoder) return false;

    if (isUint) {
        const std::array<uint32_t, 4> word{clearWord(value.r), 0, 0, 0};
        encoder->setBytes(word.data(), sizeof(word), 0);
    } else {
        const std::array<float, 4> color{value.r, value.g, value.b, value.a};
        encoder->setBytes(color.data(), sizeof(color), 0);
    }

    for (uint32_t level = 0; level < found->shape.levels; ++level) {
        const uint32_t width = mipSize(found->shape.width, level);
        const uint32_t height = mipSize(found->shape.height, level);
        encoder->setTexture(found->mipViews[level].get(), 0);
        encoder->dispatchThreadgroups(
            MTL::Size::Make((width + 7) / 8, (height + 7) / 8, isArray ? found->shape.layers : 1),
            MTL::Size::Make(8, 8, 1));
    }
    m_dirtyCompute.textures |= 1u;
    return true;
}

bool MetalDevice::blit(const BlitDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    Texture* source = m_textures.find(desc.source.id);
    const Texture* target = m_textures.find(desc.target.id);
    const bool window = !desc.target;
    if (!m_recording || m_encoder || !source ||
        (window ? m_headless
                : !target || !target->renderTarget || desc.target.id == desc.source.id)) {
        logging::error("metal",
                       "a blit copies a texture into another render target, outside a pass");
        return false;
    }
    MTL::Texture* output = window ? acquireWindowTexture() : target->handle.get();
    if (!output) return false;
    const TextureShape windowShape{TextureFormat::RGBA8, static_cast<uint32_t>(output->width()),
                                   static_cast<uint32_t>(output->height())};
    const TextureShape& outputShape = window ? windowShape : target->shape;
    Rect from;
    Rect to;
    if (!resolveBlit(desc, source->shape, outputShape, "metal", from, to)) return false;
    const bool canCopy =
        source->depth ||
        (source->shape.samples == 1 && !desc.flipX && !desc.flipY && from.width == to.width &&
         from.height == to.height && source->handle->pixelFormat() == output->pixelFormat());
    if (canCopy) {
        MTL::BlitCommandEncoder* encoder = ensureBlitEncoder();
        if (!encoder) return false;
        encoder->copyFromTexture(source->handle.get(), 0, 0, MTL::Origin::Make(from.x, from.y, 0),
                                 MTL::Size::Make(from.width, from.height, 1), output, 0, 0,
                                 MTL::Origin::Make(to.x, to.y, 0));
        return true;
    }

    endActiveEncoders();

    MTL::RenderPipelineState* state = blitPipeline(output->pixelFormat());
    if (!state) return false;
    MTL::Texture* pixels = resolveSamples(*source);
    if (!pixels) return false;
    const auto width = static_cast<float>(source->shape.width);
    const auto height = static_cast<float>(source->shape.height);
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

    const bool linear = desc.filter == Filter::Linear && isFilterable(source->shape.format);
    MTL::SamplerState* sampler = linear ? m_blitSamplerLinear.get() : m_blitSamplerNearest.get();
    const bool fullTarget =
        to.x == 0 && to.y == 0 && to.width == outputShape.width && to.height == outputShape.height;

    MTL::RenderPassDescriptor* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* color = pass->colorAttachments()->object(0);
    color->setTexture(output);
    color->setLoadAction(fullTarget ? MTL::LoadActionDontCare : MTL::LoadActionLoad);
    color->setStoreAction(MTL::StoreActionStore);

    MTL::RenderCommandEncoder* encoder = m_commands->renderCommandEncoder(pass);
    encoder->setRenderPipelineState(state);
    encoder->setViewport(MTL::Viewport{static_cast<double>(to.x), static_cast<double>(to.y),
                                       static_cast<double>(to.width),
                                       static_cast<double>(to.height), 0.0, 1.0});
    encoder->setVertexBytes(area.data(), sizeof(area), 0);
    encoder->setFragmentTexture(pixels, 0);
    encoder->setFragmentSamplerState(sampler, 0);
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
    const Texture* found = m_textures.find(texture.id);
    if (m_recording || !found || !found->renderTarget) {
        logging::error("metal", "only render targets can be read, outside a frame");
        return false;
    }
    std::vector<Rect> areas;
    size_t expected = 0;
    if (!resolveReadback(found->shape, {}, "metal", areas, expected)) return false;
    if (pixels.size() != expected) {
        logging::error("metal", "readback buffer size does not match the texture");
        return false;
    }

    const auto buffer = own(m_device->newBuffer(expected, MTL::ResourceStorageModeShared));
    if (!check(buffer.get(), nullptr, "newBuffer")) return false;
    const auto record = [&](MTL::BlitCommandEncoder* encoder) {
        recordReadback(encoder, *found, buffer.get(), areas);
    };
    if (!submitOnce(record, true)) return false;
    std::memcpy(pixels.data(), buffer->contents(), expected);
    return true;
}

ReadbackHandle MetalDevice::readback(TextureHandle texture, std::span<const Rect> areas) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const Texture* found = m_textures.find(texture.id);
    if (!m_recording || m_encoder || !found || !found->renderTarget) {
        logging::error("metal",
                       "a readback takes a render target, inside a frame and outside a pass");
        return {};
    }
    std::vector<Rect> resolved;
    size_t size = 0;
    if (!resolveReadback(found->shape, areas, "metal", resolved, size)) return {};
    Readback readback;
    readback.buffer = own(m_device->newBuffer(size, MTL::ResourceStorageModeShared));
    if (!check(readback.buffer.get(), nullptr, "newBuffer")) return {};
    readback.commands = m_commands;
    MTL::BlitCommandEncoder* encoder = ensureBlitEncoder();
    if (!encoder) return {};
    recordReadback(encoder, *found, readback.buffer.get(), resolved);

    return {m_readbacks.insert(std::move(readback))};
}

ReadbackStatus MetalDevice::collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const Readback* found = m_readbacks.find(readback.id);
    if (!found || pixels.size() != found->buffer->length()) {
        logging::error("metal", "unknown readback, or its buffer has the wrong size");
        return ReadbackStatus::Failed;
    }
    const MTL::CommandBufferStatus status = found->commands->status();
    if (isLost()) return ReadbackStatus::Failed;
    if (status != MTL::CommandBufferStatusCompleted && status != MTL::CommandBufferStatusError)
        return ReadbackStatus::Pending;
    const bool ok = status == MTL::CommandBufferStatusCompleted;
    if (ok) std::memcpy(pixels.data(), found->buffer->contents(), pixels.size());
    m_readbacks.erase(readback.id);
    return ok ? ReadbackStatus::Ready : ReadbackStatus::Failed;
}

} // namespace stratus::metal
