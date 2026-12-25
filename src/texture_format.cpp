#include "texture_format.h"
#include "stratus/log.h"

#include <algorithm>
#include <bit>

namespace stratus {
namespace {

constexpr uint32_t kBlockSize = 4;

bool resolvable(TextureFormat format) {
    return !isDepth(format) && isFilterable(format);
}

} // namespace

FormatBlock formatBlock(TextureFormat format) {
    switch (format) {
        case TextureFormat::R8: return {1, 1};
        case TextureFormat::RG8:
        case TextureFormat::RGB565:
        case TextureFormat::R16F:
        case TextureFormat::R16Snorm: return {1, 2};
        case TextureFormat::RGBA8:
        case TextureFormat::RGBA8Srgb:
        case TextureFormat::RG16F:
        case TextureFormat::R32F:
        case TextureFormat::R32Uint:
        case TextureFormat::Depth32F:
        case TextureFormat::DepthStencil: return {1, 4};
        case TextureFormat::RGBA16F:
        case TextureFormat::RG32F: return {1, 8};
        case TextureFormat::RGBA32F: return {1, 16};
        case TextureFormat::BC1:
        case TextureFormat::BC1Srgb: return {kBlockSize, 8};
        case TextureFormat::BC2:
        case TextureFormat::BC2Srgb:
        case TextureFormat::BC3:
        case TextureFormat::BC3Srgb:
        case TextureFormat::BC7:
        case TextureFormat::BC7Srgb:
        case TextureFormat::ASTC4x4:
        case TextureFormat::ASTC4x4Srgb: return {kBlockSize, 16};
    }
    return {};
}

bool isDepth(TextureFormat format) {
    return format == TextureFormat::DepthStencil || format == TextureFormat::Depth32F;
}

bool isFilterable(TextureFormat format) {
    return format != TextureFormat::R32F && format != TextureFormat::RG32F &&
           format != TextureFormat::RGBA32F && format != TextureFormat::R32Uint;
}

bool isStorageFormat(TextureFormat format) {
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
        case TextureFormat::R16Snorm: return true;
        default: return false;
    }
}

bool mipmappable(TextureFormat format) {
    return isFilterable(format) && format != TextureFormat::R16Snorm;
}

uint32_t clearWord(float value) {
    if (value >= 4294967296.0f) return UINT32_MAX;
    return static_cast<uint32_t>(std::max(0.0f, value));
}

uint32_t resolveSlots(uint32_t wanted, uint32_t maximum, uint32_t supported, const char* kind,
                      const char* tag) {
    const uint32_t asked = std::clamp(wanted, 1u, maximum);
    const uint32_t count = std::min(asked, supported);
    if (wanted > maximum)
        logging::warn(tag, "%u %s slots were asked for, the most is %u", wanted, kind, maximum);
    if (count < asked)
        logging::warn(tag, "this adapter gives %u of the %u %s slots asked for", count, asked,
                      kind);
    return count;
}

bool isAstc(TextureFormat format) {
    return format == TextureFormat::ASTC4x4 || format == TextureFormat::ASTC4x4Srgb;
}

bool resolvePipelineLayout(const PipelineDesc& desc, const char* tag, PassLayout& layout) {
    layout = {};
    layout.window = !desc.colorFormat;
    layout.hasDepth = desc.depthStencil;
    if (desc.depthStencil) layout.depth = desc.depthFormat;
    layout.samples = desc.samples;
    if (layout.window && layout.samples != 1) {
        logging::error(tag, "the window has one sample, blit a multisampled texture into it");
        return false;
    }
    if (desc.depthStencil && !isDepth(desc.depthFormat)) {
        logging::error(tag, "the depth format has to be a depth format");
        return false;
    }
    if (!desc.extraTargets.empty() &&
        (layout.window || desc.extraTargets.size() >= kMaxColorTargets)) {
        logging::error(tag, "extra color targets need a color format and fit the target limit");
        return false;
    }
    if (desc.colorFormat) layout.colors[0] = *desc.colorFormat;
    for (const ColorTarget& target : desc.extraTargets)
        layout.colors[layout.colorCount++] = target.format;
    for (uint32_t i = 0; i < layout.colorCount; ++i) {
        if (isDepth(layout.colors[i]) || isCompressed(layout.colors[i])) {
            logging::error(tag, "that format cannot be a color target");
            return false;
        }
    }
    return true;
}

bool validSamples(uint32_t samples, uint32_t supported, const char* tag) {
    if (std::has_single_bit(samples) && (samples & supported)) return true;
    logging::error(tag, "%u samples are not supported", samples);
    return false;
}

bool canResolve(const TextureShape& source, const TextureShape& target, const char* tag) {
    if (source.samples > 1 && target.samples == 1 && source.format == target.format &&
        resolvable(source.format) && source.width == target.width && source.height == target.height)
        return true;
    logging::error(tag, "samples are resolved between render targets of one format and size");
    return false;
}

bool isCompressed(TextureFormat format) {
    return formatBlock(format).size > 1;
}

uint32_t mipSize(uint32_t size, uint32_t level) {
    return std::max(size >> level, 1u);
}

uint32_t fullMipCount(uint32_t width, uint32_t height) {
    return static_cast<uint32_t>(std::bit_width(std::max(width, height)));
}

size_t textureBytes(TextureFormat format, uint32_t width, uint32_t height) {
    const FormatBlock block = formatBlock(format);
    const size_t across = (width + block.size - 1) / block.size;
    const size_t down = (height + block.size - 1) / block.size;
    return across * down * block.bytes;
}

size_t levelBytes(const TextureShape& shape, uint32_t level) {
    return textureBytes(shape.format, mipSize(shape.width, level), mipSize(shape.height, level)) *
           shape.layers;
}

size_t textureDataBytes(const TextureShape& shape, uint32_t levels) {
    size_t total = 0;
    for (uint32_t level = 0; level < levels; ++level)
        total += levelBytes(shape, level);
    return total;
}

namespace {

bool resolveArea(Rect area, const TextureShape& shape, Rect& result) {
    if (area.width == 0 && area.height == 0) area = {0, 0, shape.width, shape.height};
    result = area;
    return area.x >= 0 && area.y >= 0 && area.width != 0 && area.height != 0 &&
           int64_t{area.x} + area.width <= shape.width &&
           int64_t{area.y} + area.height <= shape.height;
}

} // namespace

bool resolveReadback(const TextureShape& shape, std::span<const Rect> areas, const char* tag,
                     std::vector<Rect>& resolved, size_t& bytes) {
    if (shape.samples != 1) {
        logging::error(tag, "a multisampled texture is resolved before it is read");
        return false;
    }
    constexpr Rect kWhole{};
    if (areas.empty()) areas = std::span(&kWhole, 1);
    resolved.resize(areas.size());
    bytes = 0;
    for (size_t i = 0; i < areas.size(); ++i) {
        if (!resolveArea(areas[i], shape, resolved[i])) {
            logging::error(tag, "readback area is out of bounds");
            return false;
        }
        bytes += size_t{resolved[i].width} * resolved[i].height * formatBlock(shape.format).bytes;
    }
    return true;
}

bool resolveBlit(const BlitDesc& desc, const TextureShape& source, const TextureShape& target,
                 const char* tag, Rect& from, Rect& to) {
    if (!resolveArea(desc.sourceArea, source, from) || !resolveArea(desc.targetArea, target, to)) {
        logging::error(tag, "blit area is out of bounds");
        return false;
    }
    if (source.format == TextureFormat::R32Uint || target.format == TextureFormat::R32Uint) {
        logging::error(tag, "integer textures cannot be copied");
        return false;
    }
    if (source.layers != 1 || isCompressed(source.format)) {
        logging::error(tag, "only uncompressed 2D textures can be copied");
        return false;
    }
    if (target.samples != 1 || (source.samples != 1 && !resolvable(source.format))) {
        logging::error(tag, "a blit cannot resolve these samples");
        return false;
    }
    if (isDepth(source.format) || isDepth(target.format)) {
        const bool whole = from.width == source.width && from.height == source.height &&
                           to.width == target.width && to.height == target.height;
        if (source.format != target.format || source.width != target.width ||
            source.height != target.height || !whole || desc.flipX || desc.flipY) {
            logging::error(tag, "depth is copied whole, between textures of one format and size");
            return false;
        }
    }
    return true;
}

bool validSize(const TextureShape& shape, TextureType type, const DeviceLimits& limits,
               const char* tag) {
    const uint32_t side = type == TextureType::Cube ? limits.maxCubeSize : limits.maxTextureSize;
    if (shape.width > side || shape.height > side) {
        logging::error(tag, "texture is %ux%u, this adapter allows %ux%u", shape.width,
                       shape.height, side, side);
        return false;
    }
    if (type == TextureType::Texture2DArray && shape.layers > limits.maxTextureLayers) {
        logging::error(tag, "texture has %u layers, this adapter allows %u", shape.layers,
                       limits.maxTextureLayers);
        return false;
    }
    return true;
}

bool resolveTexture(const TextureDesc& desc, const char* tag, TextureShape& shape) {
    const bool array = desc.type == TextureType::Texture2DArray;
    const bool cube = desc.type == TextureType::Cube;
    const bool depth = isDepth(desc.format);
    if (cube && (desc.layers != 6 || desc.width != desc.height || desc.renderTarget)) {
        logging::error(tag, "a cube map has six square layers and cannot be a render target");
        return false;
    }
    if (desc.width == 0 || desc.height == 0 || desc.layers == 0 ||
        (!array && !cube && desc.layers != 1) || (desc.renderTarget && array)) {
        logging::error(tag, "texture size, type and layers do not match");
        return false;
    }

    const bool sampledOnly =
        desc.format == TextureFormat::R32Uint || desc.format == TextureFormat::R16Snorm;
    if (sampledOnly && (desc.renderTarget || desc.generateMipmaps)) {
        logging::error(tag, "this format takes no render target or generated mipmaps");
        return false;
    }

    const uint32_t full = fullMipCount(desc.width, desc.height);
    const uint32_t levels = desc.mipLevels == kFullMipChain ? full : desc.mipLevels;
    shape = {desc.format, desc.width, desc.height, desc.layers, levels};
    shape.samples = desc.samples;

    if (depth && (!desc.renderTarget || !desc.data.empty() || levels != 1)) {
        logging::error(tag, "a depth texture is a 2D render target without data or mipmaps");
        return false;
    }
    if (desc.renderTarget && !depth && (isCompressed(desc.format) || levels != 1)) {
        logging::error(tag, "a color render target is uncompressed with one mip level");
        return false;
    }
    if (desc.samples != 1 && (!desc.renderTarget || !desc.data.empty())) {
        logging::error(tag, "a multisampled texture is a render target without data");
        return false;
    }
    if (levels > full) {
        logging::error(tag, "too many mip levels for this size");
        return false;
    }
    if (desc.generateMipmaps &&
        (isCompressed(desc.format) || desc.data.empty() || (levels == 1 && full != 1))) {
        logging::error(tag, "generating mipmaps needs uncompressed data and more than one level");
        return false;
    }
    if (desc.renderTarget && desc.swizzle != ComponentMapping{}) {
        logging::error(tag, "a render target cannot be swizzled");
        return false;
    }
    const size_t expected = textureDataBytes(shape, desc.generateMipmaps ? 1 : levels);
    if (!desc.data.empty() && desc.data.size() != expected) {
        logging::error(tag, "texture data size does not match");
        return false;
    }
    return true;
}

bool validRegion(const TextureShape& shape, const TextureRegion& region, size_t bytes,
                 const char* tag) {
    if (isDepth(shape.format) || region.mipLevel >= shape.levels || region.layer >= shape.layers ||
        region.width == 0 || region.height == 0) {
        logging::error(tag, "texture region does not exist");
        return false;
    }
    if (shape.samples != 1) {
        logging::error(tag, "a multisampled texture cannot be updated");
        return false;
    }
    const uint32_t width = mipSize(shape.width, region.mipLevel);
    const uint32_t height = mipSize(shape.height, region.mipLevel);
    if (region.x > width || region.width > width - region.x || region.y > height ||
        region.height > height - region.y) {
        logging::error(tag, "texture region is out of bounds");
        return false;
    }
    const uint32_t block = formatBlock(shape.format).size;
    const bool alignedX =
        region.x % block == 0 && (region.width % block == 0 || region.x + region.width == width);
    const bool alignedY =
        region.y % block == 0 && (region.height % block == 0 || region.y + region.height == height);
    if (!alignedX || !alignedY) {
        logging::error(tag, "compressed regions have to start and end on 4x4 blocks");
        return false;
    }
    if (bytes != textureBytes(shape.format, region.width, region.height)) {
        logging::error(tag, "texture region data size does not match");
        return false;
    }
    return true;
}

} // namespace stratus
