#pragma once

#include "stratus/stratus.h"

#include <array>
#include <vector>

namespace stratus {

struct FormatBlock {
    uint32_t size = 1;
    uint32_t bytes = 0;
};

struct TextureShape {
    TextureFormat format = TextureFormat::RGBA8;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
    uint32_t levels = 1;
    uint32_t samples = 1;
};

struct PassLayout {
    bool window = true;
    std::array<TextureFormat, kMaxColorTargets> colors{};
    uint32_t colorCount = 1;
    bool hasDepth = false;
    TextureFormat depth = TextureFormat::DepthStencil;
    uint32_t samples = 1;
    bool operator==(const PassLayout&) const = default;
};

bool isDepth(TextureFormat format);
bool isFilterable(TextureFormat format);
bool isStorageFormat(TextureFormat format);
bool mipmappable(TextureFormat format);
uint32_t clearWord(float value);
uint32_t resolveSlots(uint32_t wanted, uint32_t maximum, uint32_t supported, const char* kind,
                      const char* tag);
bool isAstc(TextureFormat format);
bool resolvePipelineLayout(const PipelineDesc& desc, const char* tag, PassLayout& layout);
bool validSamples(uint32_t samples, uint32_t supported, const char* tag);
bool canResolve(const TextureShape& source, const TextureShape& target, const char* tag);
FormatBlock formatBlock(TextureFormat format);
bool isCompressed(TextureFormat format);
uint32_t mipSize(uint32_t size, uint32_t level);
size_t levelBytes(const TextureShape& shape, uint32_t level);
size_t textureDataBytes(const TextureShape& shape, uint32_t levels);
bool resolveBlit(const BlitDesc& desc, const TextureShape& source, const TextureShape& target,
                 const char* tag, Rect& from, Rect& to);
bool resolveReadback(const TextureShape& shape, std::span<const Rect> areas, const char* tag,
                     std::vector<Rect>& resolved, size_t& bytes);
bool resolveTexture(const TextureDesc& desc, const char* tag, TextureShape& shape);
bool validSize(const TextureShape& shape, TextureType type, const DeviceLimits& limits,
               const char* tag);
bool validRegion(const TextureShape& shape, const TextureRegion& region, size_t bytes,
                 const char* tag);

} // namespace stratus
