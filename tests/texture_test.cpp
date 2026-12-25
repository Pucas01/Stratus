#include "test_shader.h"

#include <stratus/log.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kSize = 64;
constexpr uint32_t kHalf = kSize / 2;
constexpr uint32_t kBytesPerPixel = 4;
constexpr int kTolerance = 2;
constexpr float kImplicitLod = -1.0f;
constexpr int kUpdateFrames = 4;

constexpr uint32_t kPackedRed = 0xFF0000FF;
constexpr uint32_t kPackedGreen = 0xFF00FF00;
constexpr uint32_t kPackedBlue = 0xFFFF0000;
constexpr uint32_t kPackedWhite = 0xFFFFFFFF;
constexpr uint32_t kPackedBlack = 0xFF000000;

using Image = std::vector<std::byte>;
using Pixel = std::array<int, 4>;
using Block = std::array<uint8_t, 16>;

constexpr Pixel kRed{255, 0, 0, 255};
constexpr Pixel kGreen{0, 255, 0, 255};
constexpr Pixel kBlue{0, 0, 255, 255};
constexpr Pixel kWhite{255, 255, 255, 255};

constexpr std::array<uint8_t, 8> kBc1Red{0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0};
constexpr std::array<uint8_t, 8> kBc1Green{0xE0, 0x07, 0xE0, 0x07, 0, 0, 0, 0};
constexpr std::array<uint8_t, 8> kBc1Blue{0x1F, 0x00, 0x1F, 0x00, 0, 0, 0, 0};
constexpr std::array<uint8_t, 8> kBc1White{0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
constexpr std::array<uint8_t, 8> kBc3Alpha{0xFF, 0xFF, 0, 0, 0, 0, 0, 0};
constexpr Block kAstcRed{0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                         0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF};

struct Constants {
    float level;
    float scale;
};

struct TargetConstants {
    std::array<float, 4> color;
    float depth;
};

struct Context {
    stratus::Device& device;
    const char* backend;
    stratus::PipelineHandle pipeline;
    stratus::TextureHandle target;
    stratus::SamplerHandle nearest;
    bool passed = true;

    void expect(bool condition, const char* what) {
        if (condition) return;
        stratus::logging::error("test", "%s: %s", backend, what);
        passed = false;
    }
};

Pixel pixelAt(const Image& image, uint32_t x, uint32_t y) {
    Pixel pixel{};
    const size_t offset = (static_cast<size_t>(y) * kSize + x) * kBytesPerPixel;
    for (size_t channel = 0; channel < pixel.size(); ++channel)
        pixel[channel] = std::to_integer<int>(image[offset + channel]);
    return pixel;
}

bool matches(const Pixel& pixel, const Pixel& wanted) {
    for (size_t channel = 0; channel < pixel.size(); ++channel)
        if (std::abs(pixel[channel] - wanted[channel]) > kTolerance) return false;
    return true;
}

void draw(stratus::CommandList& commands, const Context& context, stratus::TextureHandle texture,
          stratus::SamplerHandle sampler, const Constants& constants) {
    commands.setPipeline(context.pipeline);
    commands.setTexture(0, texture);
    commands.setSampler(0, sampler);
    commands.setConstants(std::as_bytes(std::span(&constants, 1)));
    commands.draw(3);
}

Image readTarget(Context& context) {
    Image image(static_cast<size_t>(kSize) * kSize * kBytesPerPixel);
    context.expect(context.device.readTexture(context.target, image), "could not read the target");
    return image;
}

Pixel sample(Context& context, stratus::TextureHandle texture, stratus::SamplerHandle sampler,
             const Constants& constants) {
    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return {};
    commands->beginRenderPass({.target = context.target});
    draw(*commands, context, texture, sampler, constants);
    commands->endRenderPass();
    context.device.endFrame();
    return pixelAt(readTarget(context), kHalf, kHalf);
}

template <typename Value> void append(Image& data, const Value& value, size_t count = 1) {
    const auto bytes = std::as_bytes(std::span(&value, 1));
    for (size_t i = 0; i < count; ++i)
        data.insert(data.end(), bytes.begin(), bytes.end());
}

void testCube(Context& context) {
    const auto vertex = testing::loadShader(context.device, stratus::ShaderStage::Vertex,
                                            "test_cube.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(context.device, stratus::ShaderStage::Fragment,
                                              "test_cube.frag.spv", "psMain");
    const auto pipeline =
        context.device.createPipeline({vertex, fragment, stratus::TextureFormat::RGBA8});
    constexpr std::array<uint32_t, 6> kFaces{kPackedRed,   kPackedGreen, kPackedBlue,
                                             kPackedWhite, kPackedBlack, kPackedRed};
    const auto texture = context.device.createTexture({.type = stratus::TextureType::Cube,
                                                       .width = 1,
                                                       .height = 1,
                                                       .layers = 6,
                                                       .data = std::as_bytes(std::span(kFaces))});
    context.expect(pipeline && texture, "could not create a cube map");

    const auto previous = context.pipeline;
    context.pipeline = pipeline;
    const std::array<Pixel, 6> wanted{kRed, kGreen, kBlue, kWhite, Pixel{0, 0, 0, 255}, kRed};
    bool faces = true;
    for (uint32_t face = 0; face < wanted.size(); ++face)
        faces &=
            matches(sample(context, texture, context.nearest, {static_cast<float>(face), 1.0f}),
                    wanted[face]);
    context.expect(faces, "a cube map face has the wrong texels");
    context.pipeline = previous;

    context.device.destroy(texture);
    context.device.destroy(pipeline);
}

void testOtherThreadInFrame(Context& context) {
    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return;

    stratus::TextureHandle texture;
    stratus::TextureHandle target;
    std::thread([&] {
        const std::array<uint32_t, 1> blue{kPackedBlue};
        const auto dropped =
            context.device.createTexture({.width = 1, .height = 1, .renderTarget = true});
        context.device.destroy(dropped);
        texture = context.device.createTexture(
            {.width = 1, .height = 1, .data = std::as_bytes(std::span(blue))});
        target =
            context.device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    }).join();

    commands->beginRenderPass({.target = target});
    draw(*commands, context, texture, context.nearest, {0.0f, 1.0f});
    commands->endRenderPass();
    context.device.endFrame();

    context.expect(matches(sample(context, target, context.nearest, {0.0f, 1.0f}), kBlue),
                   "resources made on another thread during a frame are wrong");
    context.device.destroy(texture);
    context.device.destroy(target);
}

void testMipLevels(Context& context) {
    constexpr std::array<uint32_t, 7> kColors{kPackedRed, kPackedGreen, kPackedBlue, kPackedWhite,
                                              kPackedRed, kPackedGreen, kPackedBlue};
    Image data;
    for (uint32_t level = 0; level < kColors.size(); ++level) {
        const size_t side = kSize >> level;
        append(data, kColors[level], side * side);
    }
    const auto texture = context.device.createTexture(
        {.width = kSize, .height = kSize, .data = data, .mipLevels = stratus::kFullMipChain});
    context.expect(static_cast<bool>(texture), "could not create a mipmapped texture");

    const auto level = [&](float value) {
        return sample(context, texture, context.nearest, {value, 1.0f});
    };
    context.expect(matches(level(0), kRed) && matches(level(1), kGreen) &&
                       matches(level(2), kBlue) && matches(level(3), kWhite),
                   "uploaded mip levels are wrong");
    context.expect(matches(sample(context, texture, context.nearest, {kImplicitLod, 4.0f}), kBlue),
                   "minification picked the wrong level");

    const stratus::SamplerDesc nearest{.minFilter = stratus::Filter::Nearest,
                                       .magFilter = stratus::Filter::Nearest,
                                       .mipFilter = stratus::Filter::Nearest};
    stratus::SamplerDesc clamped = nearest;
    clamped.minLod = 1.0f;
    const auto atLeast = context.device.createSampler(clamped);
    context.expect(matches(sample(context, texture, atLeast, {0.0f, 1.0f}), kGreen),
                   "minimum level of detail is ignored");
    clamped = nearest;
    clamped.maxLod = 1.0f;
    const auto atMost = context.device.createSampler(clamped);
    context.expect(matches(sample(context, texture, atMost, {2.0f, 1.0f}), kGreen),
                   "maximum level of detail is ignored");

    stratus::SamplerDesc split = nearest;
    split.magFilter = stratus::Filter::Linear;
    const auto sharpFar = context.device.createSampler(split);
    split = nearest;
    split.minFilter = stratus::Filter::Linear;
    const auto sharpNear = context.device.createSampler(split);
    const auto checker = [&](uint32_t side) {
        Image texels;
        for (uint32_t y = 0; y < side; ++y)
            for (uint32_t x = 0; x < side; ++x)
                append(texels, (x + y) % 2 == 0 ? kPackedBlack : kPackedWhite);
        return context.device.createTexture({.width = side, .height = side, .data = texels});
    };
    const auto small = checker(2);
    const auto large = checker(kSize * 2);
    const auto blended = [&](stratus::TextureHandle from, stratus::SamplerHandle with) {
        const int red = sample(context, from, with, {kImplicitLod, 1.0f})[0];
        return red > kTolerance && red < 255 - kTolerance;
    };
    context.expect(blended(small, sharpFar) && !blended(small, sharpNear),
                   "magnification filter is ignored");
    context.expect(blended(large, sharpNear) && !blended(large, sharpFar),
                   "minification filter is ignored");
    context.device.destroy(small);
    context.device.destroy(large);
    context.device.destroy(sharpFar);
    context.device.destroy(sharpNear);

    stratus::SamplerDesc anisotropic;
    anisotropic.maxAnisotropy = 16.0f;
    const auto sharp = context.device.createSampler(anisotropic);
    context.expect(sharp && matches(sample(context, texture, sharp, {kImplicitLod, 1.0f}), kRed),
                   "anisotropic sampling is wrong");

    if (std::strcmp(context.backend, "opengles") != 0 &&
        std::strcmp(context.backend, "metal") != 0) {
        stratus::SamplerDesc biased = nearest;
        biased.lodBias = 1.0f;
        const auto blurry = context.device.createSampler(biased);
        context.expect(matches(sample(context, texture, blurry, {kImplicitLod, 1.0f}), kGreen),
                       "level of detail bias is ignored");
        context.device.destroy(blurry);
    }

    context.device.destroy(atLeast);
    context.device.destroy(atMost);
    context.device.destroy(sharp);
    context.device.destroy(texture);
}

void testGeneratedMips(Context& context) {
    Image data;
    for (uint32_t y = 0; y < kSize; ++y)
        for (uint32_t x = 0; x < kSize; ++x)
            append(data, (x + y) % 2 == 0 ? kPackedBlack : kPackedWhite);
    const auto texture = context.device.createTexture({.width = kSize,
                                                       .height = kSize,
                                                       .data = data,
                                                       .mipLevels = stratus::kFullMipChain,
                                                       .generateMipmaps = true});
    context.expect(static_cast<bool>(texture), "could not generate mipmaps");
    const Pixel gray = sample(context, texture, context.nearest, {3.0f, 1.0f});
    context.expect(std::abs(gray[0] - 128) <= kTolerance && gray[1] == gray[0] && gray[3] == 255,
                   "generated mip levels are wrong");
    context.device.destroy(texture);
}

void testRegeneratedMips(Context& context) {
    Image checker;
    for (uint32_t y = 0; y < kSize; ++y)
        for (uint32_t x = 0; x < kSize; ++x)
            append(checker, (x + y) % 2 == 0 ? kPackedBlack : kPackedWhite);
    Image red;
    append(red, kPackedRed, static_cast<size_t>(kSize) * kSize);
    const auto texture = context.device.createTexture(
        {.width = kSize, .height = kSize, .mipLevels = stratus::kFullMipChain});
    const stratus::TextureRegion whole{0, 0, kSize, kSize};

    const auto regenerate = [&](const Image& data) {
        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return Pixel{};
        context.expect(commands->updateTexture(texture, whole, data), "update failed");
        context.expect(commands->generateMipmaps(texture), "could not regenerate mipmaps");
        commands->beginRenderPass({.target = context.target});
        draw(*commands, context, texture, context.nearest, {3.0f, 1.0f});
        commands->endRenderPass();
        context.device.endFrame();
        return pixelAt(readTarget(context), kHalf, kHalf);
    };
    const Pixel gray = regenerate(checker);
    context.expect(std::abs(gray[0] - 128) <= kTolerance && gray[1] == gray[0],
                   "mipmaps of an existing texture are wrong");
    context.expect(matches(regenerate(red), kRed), "mipmaps did not follow a second update");

    const auto flat = context.device.createTexture({.width = kSize, .height = kSize});
    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    bool single = true;
    bool inPass = true;
    bool unknown = true;
    if (stratus::CommandList* commands = context.device.beginFrame()) {
        single = commands->generateMipmaps(flat);
        unknown = commands->generateMipmaps({});
        commands->beginRenderPass({.target = context.target});
        inPass = commands->generateMipmaps(texture);
        commands->endRenderPass();
        context.device.endFrame();
    }
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    context.expect(!single && !inPass && !unknown, "bad mipmap requests passed");
    context.device.destroy(flat);
    context.device.destroy(texture);
}

void testFormat(Context& context, stratus::TextureFormat format, std::span<const std::byte> texel,
                const Pixel& wanted, const char* name) {
    if (!context.device.supportsFormat(format)) {
        stratus::logging::info("test", "%s: %s is not supported, skipped", context.backend, name);
        return;
    }
    constexpr uint32_t kSide = 4;
    const size_t total = stratus::textureBytes(format, kSide, kSide);
    Image data;
    while (data.size() < total)
        data.insert(data.end(), texel.begin(), texel.end());
    const auto texture = context.device.createTexture(
        {.format = format, .width = kSide, .height = kSide, .data = data});
    const Pixel pixel = sample(context, texture, context.nearest, {0.0f, 1.0f});
    context.expect(texture && matches(pixel, wanted), name);
    context.device.destroy(texture);
}

Block solidBc7Red() {
    Block block{};
    uint32_t position = 0;
    const auto put = [&](uint32_t value, uint32_t bits) {
        for (uint32_t i = 0; i < bits; ++i, ++position)
            block[position / 8] |= static_cast<uint8_t>(((value >> i) & 1) << (position % 8));
    };
    constexpr uint32_t kModeSix = 64;
    constexpr uint32_t kFull = 127;
    put(kModeSix, 7);
    for (const uint32_t endpoint : {kFull, 0u, 0u, kFull}) {
        put(endpoint, 7);
        put(endpoint, 7);
    }
    put(1, 1);
    put(1, 1);
    return block;
}

void testFormats(Context& context) {
    const auto check = [&](stratus::TextureFormat format, const auto& texel, const Pixel& wanted,
                           const char* name) {
        testFormat(context, format, std::as_bytes(std::span(texel)), wanted, name);
    };
    check(stratus::TextureFormat::R8, std::array<uint8_t, 1>{128}, {128, 0, 0, 255}, "R8");
    check(stratus::TextureFormat::RG8, std::array<uint8_t, 2>{255, 128}, {255, 128, 0, 255}, "RG8");
    check(stratus::TextureFormat::RGB565, std::array<uint16_t, 1>{0xF800}, kRed, "RGB565");
    check(stratus::TextureFormat::R16F, std::array<uint16_t, 1>{0x3800}, {128, 0, 0, 255}, "R16F");
    check(stratus::TextureFormat::RGBA16F, std::array<uint16_t, 4>{0x3C00, 0x3800, 0, 0x3C00},
          {255, 128, 0, 255}, "RGBA16F");

    Block bc3{};
    std::copy(kBc3Alpha.begin(), kBc3Alpha.end(), bc3.begin());
    std::copy(kBc1Red.begin(), kBc1Red.end(), bc3.begin() + kBc3Alpha.size());
    check(stratus::TextureFormat::BC1, kBc1Red, kRed, "BC1");
    check(stratus::TextureFormat::BC3, bc3, kRed, "BC3");
    check(stratus::TextureFormat::BC7, solidBc7Red(), kRed, "BC7");
    check(stratus::TextureFormat::ASTC4x4, kAstcRed, kRed, "ASTC 4x4");

    check(stratus::TextureFormat::RGBA8Srgb, std::array<uint8_t, 4>{188, 188, 188, 255},
          {128, 128, 128, 255}, "RGBA8 sRGB");
    check(stratus::TextureFormat::R32F, std::array<float, 1>{0.5f}, {128, 0, 0, 255}, "R32F");
    check(stratus::TextureFormat::RG16F, std::array<uint16_t, 2>{0x3C00, 0x3800},
          {255, 128, 0, 255}, "RG16F");

    constexpr std::array<uint8_t, 8> gray{0x10, 0x84, 0x10, 0x84, 0, 0, 0, 0};
    constexpr Pixel kStored{132, 130, 132, 255};
    constexpr Pixel kDecoded{59, 57, 59, 255};
    Block bc2{};
    std::fill(bc2.begin(), bc2.begin() + 8, uint8_t{0xFF});
    std::copy(gray.begin(), gray.end(), bc2.begin() + 8);
    std::copy(gray.begin(), gray.end(), bc3.begin() + kBc3Alpha.size());
    check(stratus::TextureFormat::BC2, bc2, kStored, "BC2");
    check(stratus::TextureFormat::BC1Srgb, gray, kDecoded, "BC1 sRGB");
    check(stratus::TextureFormat::BC2Srgb, bc2, kDecoded, "BC2 sRGB");
    check(stratus::TextureFormat::BC3Srgb, bc3, kDecoded, "BC3 sRGB");
    check(stratus::TextureFormat::BC7Srgb, solidBc7Red(), kRed, "BC7 sRGB");
    check(stratus::TextureFormat::ASTC4x4Srgb, kAstcRed, kRed, "ASTC 4x4 sRGB");
}

stratus::PipelineHandle targetPipeline(Context& context, const char* fragmentFile,
                                       const char* entry, stratus::PipelineDesc desc) {
    desc.vertex = testing::loadShader(context.device, stratus::ShaderStage::Vertex,
                                      "test_targets.vert.spv", "vsMain");
    desc.fragment =
        testing::loadShader(context.device, stratus::ShaderStage::Fragment, fragmentFile, entry);
    return context.device.createPipeline(desc);
}

void fill(stratus::CommandList& commands, stratus::PipelineHandle pipeline,
          const TargetConstants& constants) {
    commands.setPipeline(pipeline);
    commands.setConstants(std::as_bytes(std::span(&constants, 1)));
    commands.draw(3);
}

bool nearBytes(std::span<const std::byte> left, std::span<const std::byte> right) {
    return std::equal(left.begin(), left.end(), right.begin(), right.end(),
                      [](std::byte a, std::byte b) {
                          return std::abs(std::to_integer<int>(a) - std::to_integer<int>(b)) <= 1;
                      });
}

void testTarget(Context& context, stratus::TextureFormat format, std::span<const std::byte> stored,
                const Pixel& sampled, const char* name) {
    const auto target = context.device.createTexture(
        {.format = format, .width = kSize, .height = kSize, .renderTarget = true});
    const auto pipeline =
        targetPipeline(context, "test_targets.frag.spv", "psMain", {.colorFormat = format});
    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return;
    commands->beginRenderPass({.target = target});
    fill(*commands, pipeline, {{0.6f, 1.0f, 0.2f, 1.0f}, 0.0f});
    commands->endRenderPass();
    context.device.endFrame();

    Image pixels(stratus::textureBytes(format, kSize, kSize));
    context.expect(context.device.readTexture(target, pixels) &&
                       nearBytes(std::span(pixels).first(stored.size()), stored) &&
                       nearBytes(std::span(pixels).last(stored.size()), stored),
                   name);
    context.expect(matches(sample(context, target, context.nearest, {0.0f, 1.0f}), sampled), name);
    context.device.destroy(pipeline);
    context.device.destroy(target);
}

void testTargets(Context& context) {
    const auto check = [&](stratus::TextureFormat format, const auto& stored, const Pixel& sampled,
                           const char* name) {
        testTarget(context, format, std::as_bytes(std::span(stored)), sampled, name);
    };
    constexpr Pixel kColor{153, 255, 51, 255};
    constexpr Pixel kRedOnly{153, 0, 0, 255};
    constexpr Pixel kRedGreen{153, 255, 0, 255};
    check(stratus::TextureFormat::RGBA8, std::array<uint8_t, 4>{153, 255, 51, 255}, kColor,
          "RGBA8 target");
    check(stratus::TextureFormat::RGBA8Srgb, std::array<uint8_t, 4>{203, 255, 124, 255}, kColor,
          "RGBA8 sRGB target");
    check(stratus::TextureFormat::R8, std::array<uint8_t, 1>{153}, kRedOnly, "R8 target");
    check(stratus::TextureFormat::RG8, std::array<uint8_t, 2>{153, 255}, kRedGreen, "RG8 target");
    check(stratus::TextureFormat::RGB565, std::array<uint16_t, 1>{0x9FE6}, {156, 255, 49, 255},
          "RGB565 target");
    check(stratus::TextureFormat::R16F, std::array<uint16_t, 1>{0x38CD}, kRedOnly, "R16F target");
    check(stratus::TextureFormat::RG16F, std::array<uint16_t, 2>{0x38CD, 0x3C00}, kRedGreen,
          "RG16F target");
    check(stratus::TextureFormat::RGBA16F, std::array<uint16_t, 4>{0x38CD, 0x3C00, 0x3266, 0x3C00},
          kColor, "RGBA16F target");
    check(stratus::TextureFormat::R32F, std::array<float, 1>{0.6f}, kRedOnly, "R32F target");
}

void testMultipleTargets(Context& context) {
    const auto first =
        context.device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    const auto second = context.device.createTexture({.format = stratus::TextureFormat::RG16F,
                                                      .width = kSize,
                                                      .height = kSize,
                                                      .renderTarget = true});
    const std::array<stratus::ColorTarget, 1> written{{{stratus::TextureFormat::RG16F}}};
    const std::array<stratus::ColorTarget, 1> masked{{{stratus::TextureFormat::RG16F, {}, 0}}};
    const std::array<stratus::ColorTarget, 1> added{{{stratus::TextureFormat::RG16F,
                                                      {.enabled = true,
                                                       .srcColor = stratus::BlendFactor::One,
                                                       .dstColor = stratus::BlendFactor::One}}}};
    const auto build = [&](std::span<const stratus::ColorTarget> extra) {
        return targetPipeline(
            context, "test_two.frag.spv", "psTwo",
            {.colorFormat = stratus::TextureFormat::RGBA8, .extraTargets = extra});
    };
    const auto both = build(written);
    const auto firstOnly = build(masked);
    const auto adding = build(added);
    const std::array<stratus::TextureHandle, 1> extras{second};
    const TargetConstants constants{{0.2f, 0.4f, 0.6f, 1.0f}, 0.0f};

    const auto run = [&](stratus::PipelineHandle pipeline, int draws) {
        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return;
        commands->beginRenderPass({.target = first, .extraTargets = extras});
        for (int i = 0; i < draws; ++i)
            fill(*commands, pipeline, constants);
        commands->endRenderPass();
        context.device.endFrame();
    };
    const auto read = [&](stratus::TextureHandle texture) {
        return sample(context, texture, context.nearest, {0.0f, 1.0f});
    };

    run(both, 1);
    context.expect(matches(read(first), {51, 102, 153, 255}) &&
                       matches(read(second), {102, 153, 0, 255}),
                   "two color targets are wrong");
    run(firstOnly, 1);
    context.expect(matches(read(first), {51, 102, 153, 255}) &&
                       matches(read(second), {0, 0, 0, 255}),
                   "write mask of the second target is ignored");
    run(adding, 2);
    context.expect(matches(read(first), {51, 102, 153, 255}) &&
                       matches(read(second), {204, 255, 0, 255}),
                   "blending of the second target is wrong");

    context.device.destroy(both);
    context.device.destroy(firstOnly);
    context.device.destroy(adding);
    context.device.destroy(first);
    context.device.destroy(second);
}

void testMultisample(Context& context) {
    struct Corner {
        std::array<float, 4> position;
        std::array<float, 4> color;
    };
    constexpr std::array<float, 4> kSolid{1.0f, 1.0f, 1.0f, 1.0f};
    constexpr std::array<Corner, 3> kCorners{{{{0.0f, 0.8f, 0.0f, 1.0f}, kSolid},
                                              {{-0.8f, -0.7f, 0.0f, 1.0f}, kSolid},
                                              {{0.7f, -0.5f, 0.0f, 1.0f}, kSolid}}};
    const auto vertex = testing::loadShader(context.device, stratus::ShaderStage::Vertex,
                                            "test_triangle.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(context.device, stratus::ShaderStage::Fragment,
                                              "test_triangle.frag.spv", "psMain");
    const auto corners = context.device.createBuffer(
        {std::as_bytes(std::span(kCorners)), stratus::BufferUsage::Storage});

    const auto partialPixels = [&](stratus::TextureHandle texture) {
        Image image(static_cast<size_t>(kSize) * kSize * kBytesPerPixel);
        context.expect(context.device.readTexture(texture, image), "could not read the resolve");
        context.expect(pixelAt(image, kHalf, kHalf)[0] == 255 && pixelAt(image, 0, 0)[0] == 0,
                       "multisampled triangle is missing");
        int partial = 0;
        for (uint32_t y = 0; y < kSize; ++y)
            for (uint32_t x = 0; x < kSize; ++x) {
                const int red = pixelAt(image, x, y)[0];
                if (red > kTolerance && red < 255 - kTolerance) ++partial;
            }
        return partial;
    };

    const auto run = [&](uint32_t samples) {
        stratus::PipelineDesc desc{vertex, fragment, stratus::TextureFormat::RGBA8};
        desc.depthStencil = true;
        desc.depth = {.test = true, .write = true, .compare = stratus::CompareOp::Less};
        desc.samples = samples;
        const auto pipeline = context.device.createPipeline(desc);
        const auto color = context.device.createTexture(
            {.width = kSize, .height = kSize, .renderTarget = true, .samples = samples});
        const auto depth =
            context.device.createTexture({.format = stratus::TextureFormat::DepthStencil,
                                          .width = kSize,
                                          .height = kSize,
                                          .renderTarget = true,
                                          .samples = samples});
        const auto resolved =
            context.device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
        const auto copied =
            context.device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
        context.expect(pipeline && color && depth && resolved && copied,
                       "could not create multisampled resources");

        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return;
        stratus::RenderPassDesc pass{.target = color, .depthStencil = depth};
        if (samples > 1) pass.resolveTarget = resolved;
        commands->beginRenderPass(pass);
        commands->setPipeline(pipeline);
        commands->setBuffer(0, corners);
        commands->draw(3);
        commands->endRenderPass();
        context.expect(commands->blit({.source = color, .target = copied}),
                       "could not copy the multisampled texture");
        context.device.endFrame();

        if (samples == 1) {
            context.expect(partialPixels(copied) == 0, "one sample smoothed the edges");
        } else {
            context.expect(partialPixels(resolved) > 0, "resolve target has hard edges");
            context.expect(partialPixels(copied) > 0, "blit did not resolve the samples");
            Image image(static_cast<size_t>(kSize) * kSize * kBytesPerPixel);
            context.expect(!context.device.readTexture(color, image),
                           "read a multisampled texture");
        }
        context.device.destroy(pipeline);
        context.device.destroy(color);
        context.device.destroy(depth);
        context.device.destroy(resolved);
        context.device.destroy(copied);
    };

    run(1);
    run(4);
    if (context.device.maxSamples() > 4) run(context.device.maxSamples());
    context.expect(!context.device.createTexture(
                       {.width = kSize, .height = kSize, .renderTarget = true, .samples = 3}),
                   "created a texture with three samples");
    context.device.destroy(corners);
}

void testDepthBias(Context& context) {
    const auto depth = context.device.createTexture({.format = stratus::TextureFormat::Depth32F,
                                                     .width = kSize,
                                                     .height = kSize,
                                                     .renderTarget = true});
    const auto build = [&](float bias) {
        return targetPipeline(context, "test_targets.frag.spv", "psMain",
                              {.colorFormat = stratus::TextureFormat::RGBA8,
                               .depthStencil = true,
                               .depth = {.test = true,
                                         .write = true,
                                         .compare = stratus::CompareOp::Less,
                                         .bias = bias},
                               .depthFormat = stratus::TextureFormat::Depth32F});
    };
    const auto flat = build(0.0f);
    const auto nearer = build(-16.0f);
    const auto run = [&](stratus::PipelineHandle second) {
        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return Pixel{};
        commands->beginRenderPass({.target = context.target, .depthStencil = depth});
        fill(*commands, flat, {{0.0f, 1.0f, 0.0f, 1.0f}, 0.5f});
        fill(*commands, second, {{1.0f, 0.0f, 0.0f, 1.0f}, 0.5f});
        commands->endRenderPass();
        context.device.endFrame();
        return pixelAt(readTarget(context), kHalf, kHalf);
    };

    context.expect(matches(run(nearer), kRed), "depth bias did not move the surface forward");
    context.expect(matches(run(flat), kGreen), "depth bias stayed on for the next pipeline");
    context.device.destroy(flat);
    context.device.destroy(nearer);
    context.device.destroy(depth);
}

void testDestroyAfterUpload(Context& context) {
    const std::vector<std::byte> pixels(512 * 512 * 4);
    for (int i = 0; i < 32; ++i) {
        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return;
        context.expect(context.device.endFrame(), "could not submit a frame");
        context.expect(!context.device.endFrame(), "submitted a frame that never began");
        const auto texture =
            context.device.createTexture({.width = 512, .height = 512, .data = pixels});
        context.expect(static_cast<bool>(texture), "could not upload between frames");
        context.device.destroy(texture);
    }
    context.expect(!context.device.isLost(), "the device was reported lost");
}

void testLimits(Context& context) {
    const stratus::DeviceLimits& limits = context.device.limits();
    context.expect(limits.maxTextureSize >= 2048 && limits.maxCubeSize >= 2048 &&
                       limits.maxTextureLayers >= 256 && limits.maxUniformBytes >= 16384 &&
                       limits.maxUniformBytes <= stratus::kMaxUniformBytes &&
                       limits.maxAnisotropy >= 1.0f,
                   "the limits are too small or missing");
    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    const auto wide = context.device.createTexture(
        {.width = limits.maxTextureSize + 1, .height = 1, .renderTarget = true});
    const auto deep = context.device.createTexture({.type = stratus::TextureType::Texture2DArray,
                                                    .width = 1,
                                                    .height = 1,
                                                    .layers = limits.maxTextureLayers + 1});
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    context.expect(!wide && !deep, "a texture over the limits was created");
}

void testNamesAndGroups(Context& context) {
    const auto texture = context.device.createTexture(
        {.width = kSize, .height = kSize, .renderTarget = true, .name = "named target"});
    const std::vector<std::byte> bytes(64);
    const auto buffer = context.device.createBuffer({.data = bytes, .name = "named buffer"});
    const std::string longName(400, 'x');
    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return;
    commands->pushGroup("frame group");
    commands->pushGroup(longName.c_str());
    commands->popGroup();
    commands->beginRenderPass({.target = texture});
    commands->pushGroup("pass group");
    commands->pushGroup("left open");
    commands->endRenderPass();
    commands->popGroup();
    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    commands->popGroup();
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    commands->pushGroup("also left open");
    context.expect(texture && buffer && context.device.endFrame(),
                   "names or groups broke the frame");
    context.device.destroy(texture);
    context.device.destroy(buffer);
}

void testTimingsAndMemory(stratus::Backend backend, const char* name, Context& outer) {
    const auto device = stratus::createDevice({.backend = backend, .gpuTimings = true});
    if (!device) return outer.expect(false, "could not create a timed device");
    const auto before = device->memoryStats();
    const auto target = device->createTexture({.width = 256, .height = 256, .renderTarget = true});
    const auto after = device->memoryStats();
    outer.expect(after.textureBytes - before.textureBytes == 256 * 256 * 4 && after.bufferBytes > 0,
                 "memory stats are wrong");
    for (int frame = 0; frame < 6; ++frame) {
        stratus::CommandList* commands = device->beginFrame();
        if (!commands) return;
        commands->pushGroup("outer");
        commands->beginRenderPass({.target = target});
        commands->pushGroup("inner");
        commands->popGroup();
        commands->endRenderPass();
        commands->popGroup();
        device->endFrame();
        device->waitIdle();
    }
    const auto times = device->timings();
    const bool groupTimings = times.size() == 3 && times[0].name == "frame" &&
                              times[1].name == "outer" && times[2].name == "inner" &&
                              times[2].depth == 2 &&
                              times[0].milliseconds >= times[1].milliseconds;
    const bool frameOnly = backend == stratus::Backend::Metal && times.size() == 1 &&
                           times[0].name == "frame" && times[0].depth == 0 &&
                           times[0].milliseconds >= 0.0;
    const bool passesSkipped = backend == stratus::Backend::Metal && times.size() == 2 &&
                               times[0].name == "frame" && times[1].name == "outer" &&
                               times[0].milliseconds >= times[1].milliseconds;
    outer.expect(groupTimings || frameOnly || passesSkipped, "GPU timings are missing or wrong");
    for (const auto& time : times)
        stratus::logging::info("test", "%s: %*s%s %.4f ms", name, static_cast<int>(time.depth * 2),
                               "", time.name.c_str(), time.milliseconds);
}

void testStageLinking(Context& context) {
    const auto vertex = testing::loadShader(context.device, stratus::ShaderStage::Vertex,
                                            "test_link.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(context.device, stratus::ShaderStage::Fragment,
                                              "test_link.frag.spv", "psMain");
    const auto pipeline = context.device.createPipeline(
        {.vertex = vertex, .fragment = fragment, .colorFormat = stratus::TextureFormat::RGBA8});
    context.device.destroy(vertex);
    context.device.destroy(fragment);
    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return;
    commands->beginRenderPass({.target = context.target});
    commands->setPipeline(pipeline);
    commands->draw(3);
    commands->endRenderPass();
    context.device.endFrame();
    context.expect(matches(pixelAt(readTarget(context), kHalf, kHalf), kGreen),
                   "a skipped varying moved the ones after it");
    context.device.destroy(pipeline);
}

void testFloatDepth(Context& context) {
    const auto depth = context.device.createTexture({.format = stratus::TextureFormat::Depth32F,
                                                     .width = kSize,
                                                     .height = kSize,
                                                     .renderTarget = true});
    const auto pipeline =
        targetPipeline(context, "test_targets.frag.spv", "psMain",
                       {.colorFormat = stratus::TextureFormat::RGBA8,
                        .depthStencil = true,
                        .depth = {.test = true, .write = true, .compare = stratus::CompareOp::Less},
                        .depthFormat = stratus::TextureFormat::Depth32F});
    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return;
    commands->beginRenderPass({.target = context.target, .depthStencil = depth});
    fill(*commands, pipeline, {{0.0f, 1.0f, 0.0f, 1.0f}, 0.25f});
    fill(*commands, pipeline, {{1.0f, 0.0f, 0.0f, 1.0f}, 0.75f});
    commands->endRenderPass();
    context.device.endFrame();

    context.expect(matches(pixelAt(readTarget(context), kHalf, kHalf), kGreen),
                   "32 bit depth test is wrong");
    std::vector<float> values(static_cast<size_t>(kSize) * kSize);
    context.expect(context.device.readTexture(depth, std::as_writable_bytes(std::span(values))) &&
                       values.front() == 0.25f && values.back() == 0.25f,
                   "32 bit depth values are wrong");
    context.device.destroy(pipeline);
    context.device.destroy(depth);
}

void testCompressedMips(Context& context) {
    if (!context.device.supportsFormat(stratus::TextureFormat::BC1)) return;
    Image data;
    append(data, kBc1Red, 4);
    append(data, kBc1Green);
    append(data, kBc1Blue);
    append(data, kBc1White);
    const auto texture = context.device.createTexture({.format = stratus::TextureFormat::BC1,
                                                       .width = 8,
                                                       .height = 8,
                                                       .data = data,
                                                       .mipLevels = stratus::kFullMipChain});
    const auto level = [&](float value) {
        return sample(context, texture, context.nearest, {value, 1.0f});
    };
    context.expect(matches(level(0), kRed) && matches(level(1), kGreen) &&
                       matches(level(2), kBlue) && matches(level(3), kWhite),
                   "compressed mip levels are wrong");

    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return;
    context.expect(
        commands->updateTexture(texture, {4, 4, 4, 4}, std::as_bytes(std::span(kBc1Green))),
        "compressed update failed");
    commands->beginRenderPass({.target = context.target});
    draw(*commands, context, texture, context.nearest, {0.0f, 1.0f});
    commands->endRenderPass();
    context.device.endFrame();
    const Image image = readTarget(context);
    context.expect(matches(pixelAt(image, kSize * 3 / 4, kSize * 3 / 4), kGreen) &&
                       matches(pixelAt(image, kSize / 4, kSize / 4), kRed),
                   "compressed update landed in the wrong place");
    context.device.destroy(texture);
}

void testUpdates(Context& context) {
    Image red;
    append(red, kPackedRed, static_cast<size_t>(kSize) * kSize);
    Image green;
    append(green, kPackedGreen, static_cast<size_t>(kHalf) * kHalf);
    Image blue;
    append(blue, kPackedBlue, static_cast<size_t>(kHalf) * kHalf);
    const auto texture =
        context.device.createTexture({.width = kSize, .height = kSize, .data = red});
    const stratus::TextureRegion corner{kHalf, 0, kHalf, kHalf};

    for (int frame = 0; frame < kUpdateFrames; ++frame) {
        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return;
        context.expect(commands->updateTexture(texture, corner, green), "update failed");
        commands->beginRenderPass({.target = context.target});
        commands->setViewport({.width = kHalf, .height = kSize});
        draw(*commands, context, texture, context.nearest, {0.0f, 1.0f});
        commands->endRenderPass();
        context.expect(commands->updateTexture(texture, corner, blue), "second update failed");
        commands->beginRenderPass({.target = context.target, .clear = false});
        commands->setViewport({.x = kHalf, .width = kHalf, .height = kSize});
        draw(*commands, context, texture, context.nearest, {0.0f, 1.0f});
        commands->endRenderPass();
        context.device.endFrame();

        const Image image = readTarget(context);
        context.expect(matches(pixelAt(image, kSize * 3 / 8, kSize / 4), kGreen) &&
                           matches(pixelAt(image, kSize * 7 / 8, kSize / 4), kBlue),
                       "updates did not happen in order");
        context.expect(matches(pixelAt(image, kSize / 8, kSize / 4), kRed) &&
                           matches(pixelAt(image, kSize * 7 / 8, kSize * 3 / 4), kRed),
                       "update touched texels outside its region");
    }
    context.device.destroy(texture);
}

void testSwizzle(Context& context) {
    using stratus::Swizzle;
    const auto check = [&](stratus::TextureFormat format, std::array<uint8_t, 2> texel,
                           const stratus::ComponentMapping& swizzle, const Pixel& wanted) {
        const auto data =
            std::as_bytes(std::span(texel)).first(stratus::textureBytes(format, 1, 1));
        const auto texture = context.device.createTexture(
            {.format = format, .width = 1, .height = 1, .data = data, .swizzle = swizzle});
        context.expect(texture &&
                           matches(sample(context, texture, context.nearest, {0.0f, 1.0f}), wanted),
                       "swizzle is wrong");
        context.device.destroy(texture);
    };
    check(stratus::TextureFormat::R8, {128, 0},
          {Swizzle::Red, Swizzle::Red, Swizzle::Red, Swizzle::Red}, {128, 128, 128, 128});
    check(stratus::TextureFormat::RG8, {200, 100},
          {Swizzle::Red, Swizzle::Red, Swizzle::Red, Swizzle::Green}, {200, 200, 200, 100});
    check(stratus::TextureFormat::RG8, {200, 100},
          {Swizzle::Zero, Swizzle::One, Swizzle::Identity, Swizzle::Alpha}, {0, 255, 0, 255});

    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    const bool target = static_cast<bool>(context.device.createTexture(
        {.width = 1, .height = 1, .renderTarget = true, .swizzle = {Swizzle::One}}));
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    context.expect(!target, "a swizzled render target passed");
}

void testBlit(Context& context) {
    constexpr std::array<uint32_t, 4> kQuadrants{kPackedRed, kPackedGreen, kPackedBlue,
                                                 kPackedWhite};
    Image data;
    for (uint32_t y = 0; y < kSize; ++y)
        for (uint32_t x = 0; x < kSize; ++x)
            append(data, kQuadrants[(y / kHalf) * 2 + x / kHalf]);
    const auto source =
        context.device.createTexture({.width = kSize, .height = kSize, .data = data});
    const auto copy =
        context.device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});

    const auto run = [&](const stratus::BlitDesc& desc) {
        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return Image{};
        commands->beginRenderPass({.target = copy, .clearColor = {0, 0, 0, 1}});
        commands->endRenderPass();
        context.expect(commands->blit(desc), "blit failed");
        context.device.endFrame();
        Image image(static_cast<size_t>(kSize) * kSize * kBytesPerPixel);
        context.expect(context.device.readTexture(copy, image), "could not read the copy");
        return image;
    };
    const auto corners = [](const Image& image, const Pixel& topLeft, const Pixel& topRight,
                            const Pixel& bottomLeft, const Pixel& bottomRight) {
        constexpr uint32_t kNear = kSize / 4;
        constexpr uint32_t kFar = kSize * 3 / 4;
        return !image.empty() && matches(pixelAt(image, kNear, kNear), topLeft) &&
               matches(pixelAt(image, kFar, kNear), topRight) &&
               matches(pixelAt(image, kNear, kFar), bottomLeft) &&
               matches(pixelAt(image, kFar, kFar), bottomRight);
    };
    constexpr Pixel kBlack{0, 0, 0, 255};

    const stratus::BlitDesc whole{
        .source = source, .target = copy, .filter = stratus::Filter::Nearest};
    context.expect(corners(run(whole), kRed, kGreen, kBlue, kWhite), "whole blit is wrong");
    stratus::BlitDesc changed = whole;
    changed.flipX = true;
    context.expect(corners(run(changed), kGreen, kRed, kWhite, kBlue), "mirrored blit is wrong");
    changed = whole;
    changed.flipY = true;
    context.expect(corners(run(changed), kBlue, kWhite, kRed, kGreen), "flipped blit is wrong");
    changed = whole;
    changed.sourceArea = {kHalf, 0, kHalf, kHalf};
    context.expect(corners(run(changed), kGreen, kGreen, kGreen, kGreen), "scaled blit is wrong");
    changed = whole;
    changed.sourceArea = {0, 0, kHalf, kHalf};
    changed.targetArea = {0, kHalf, kHalf, kHalf};
    context.expect(corners(run(changed), kBlack, kBlack, kRed, kBlack),
                   "blit into an area is wrong");

    const stratus::TextureDesc depthDesc{.format = stratus::TextureFormat::DepthStencil,
                                         .width = kSize,
                                         .height = kSize,
                                         .renderTarget = true};
    const auto depth = context.device.createTexture(depthDesc);
    const auto depthCopy = context.device.createTexture(depthDesc);
    if (stratus::CommandList* commands = context.device.beginFrame()) {
        commands->beginRenderPass({.target = copy, .depthStencil = depth, .clearDepth = 0.5f});
        commands->endRenderPass();
        context.expect(commands->blit({.source = depth, .target = depthCopy}), "depth blit failed");
        context.device.endFrame();
    }
    std::vector<float> values(static_cast<size_t>(kSize) * kSize);
    context.expect(
        context.device.readTexture(depthCopy, std::as_writable_bytes(std::span(values))) &&
            std::abs(values.front() - 0.5f) < 0.001f && std::abs(values.back() - 0.5f) < 0.001f,
        "copied depth is wrong");

    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    bool outside = true;
    bool self = true;
    bool mixed = true;
    bool window = true;
    bool inPass = true;
    if (stratus::CommandList* commands = context.device.beginFrame()) {
        changed = whole;
        changed.sourceArea = {kHalf, 0, kSize, kSize};
        outside = commands->blit(changed);
        self = commands->blit({.source = copy, .target = copy});
        mixed = commands->blit({.source = depth, .target = copy});
        window = commands->blit({.source = source});
        commands->beginRenderPass({.target = context.target});
        inPass = commands->blit(whole);
        commands->endRenderPass();
        context.device.endFrame();
    }
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    context.expect(!outside && !self && !mixed && !window && !inPass, "bad blits passed");

    context.device.destroy(depth);
    context.device.destroy(depthCopy);
    context.device.destroy(copy);
    context.device.destroy(source);
}

void testDestroyInFlight(Context& context) {
    const auto vertex = testing::loadShader(context.device, stratus::ShaderStage::Vertex,
                                            "test_sample.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(context.device, stratus::ShaderStage::Fragment,
                                              "test_sample.frag.spv", "psMain");
    constexpr std::array<uint32_t, 4> kWords{};
    constexpr int kRounds = 8;
    for (int round = 0; round < kRounds; ++round) {
        const auto texture = context.device.createTexture(
            {.width = 1, .height = 1, .data = std::as_bytes(std::span(&kPackedRed, 1))});
        const auto sampler = context.device.createSampler(
            {.minFilter = stratus::Filter::Nearest, .magFilter = stratus::Filter::Nearest});
        const auto buffer = context.device.createBuffer({std::as_bytes(std::span(kWords))});
        const auto pipeline =
            context.device.createPipeline({vertex, fragment, stratus::TextureFormat::RGBA8});
        const bool between = round % 2 != 0;

        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return;
        const Constants constants{0.0f, 1.0f};
        commands->beginRenderPass({.target = context.target});
        commands->setPipeline(pipeline);
        commands->setTexture(0, texture);
        commands->setSampler(0, sampler);
        commands->setBuffer(0, buffer);
        commands->setConstants(std::as_bytes(std::span(&constants, 1)));
        commands->draw(3);
        const auto release = [&] {
            context.device.destroy(texture);
            context.device.destroy(sampler);
            context.device.destroy(buffer);
            context.device.destroy(pipeline);
        };
        if (!between) release();
        commands->endRenderPass();
        context.device.endFrame();
        if (between) release();

        context.expect(matches(pixelAt(readTarget(context), kHalf, kHalf), kRed),
                       "a draw lost a resource that was destroyed after it");
    }
    context.device.destroy(vertex);
    context.device.destroy(fragment);
}

Image collect(Context& context, stratus::ReadbackHandle readback, size_t size) {
    constexpr int kAttempts = 2000;
    Image image(size);
    for (int attempt = 0; attempt < kAttempts; ++attempt) {
        switch (context.device.collectReadback(readback, image)) {
            case stratus::ReadbackStatus::Ready: return image;
            case stratus::ReadbackStatus::Failed: return {};
            case stratus::ReadbackStatus::Pending:
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return {};
}

void testReadback(Context& context) {
    constexpr std::array<uint32_t, 4> kQuadrants{kPackedRed, kPackedGreen, kPackedBlue,
                                                 kPackedWhite};
    constexpr size_t kBytes = static_cast<size_t>(kSize) * kSize * kBytesPerPixel;
    Image data;
    for (uint32_t y = 0; y < kSize; ++y)
        for (uint32_t x = 0; x < kSize; ++x)
            append(data, kQuadrants[(y / kHalf) * 2 + x / kHalf]);
    const auto source =
        context.device.createTexture({.width = kSize, .height = kSize, .data = data});
    const auto target =
        context.device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    const auto depth = context.device.createTexture({.format = stratus::TextureFormat::DepthStencil,
                                                     .width = kSize,
                                                     .height = kSize,
                                                     .renderTarget = true});
    constexpr std::array<stratus::Rect, 3> kAreas{
        {{kHalf, 0, 1, 1}, {0, kHalf, 1, 1}, {kHalf - 1, kHalf, 2, 1}}};

    stratus::CommandList* commands = context.device.beginFrame();
    if (!commands) return;
    commands->blit({.source = source, .target = target});
    commands->beginRenderPass(
        {.target = context.target, .depthStencil = depth, .clearDepth = 0.25f});
    commands->endRenderPass();
    const auto whole = commands->readback(target);
    const auto areas = commands->readback(target, kAreas);
    const auto depths = commands->readback(depth, kAreas);
    const auto cancelled = commands->readback(target);
    context.expect(whole && areas && depths && cancelled, "could not start a readback");
    Image early(kBytes);
    context.expect(context.device.collectReadback(whole, early) == stratus::ReadbackStatus::Pending,
                   "a readback was ready before its frame ended");
    context.device.destroy(cancelled);
    context.device.endFrame();

    context.expect(collect(context, whole, kBytes) == data, "the whole readback is wrong");
    Image expected;
    for (const uint32_t color : {kPackedGreen, kPackedBlue, kPackedBlue, kPackedWhite})
        append(expected, color);
    context.expect(collect(context, areas, expected.size()) == expected,
                   "the area readback is wrong");
    const Image raw = collect(context, depths, expected.size());
    std::array<float, 4> values{};
    if (raw.size() == sizeof(values)) std::memcpy(values.data(), raw.data(), sizeof(values));
    context.expect(
        std::ranges::all_of(values, [](float value) { return std::abs(value - 0.25f) < 0.001f; }),
        "the depth readback is wrong");

    for (const auto format : {stratus::TextureFormat::R8, stratus::TextureFormat::RGB565,
                              stratus::TextureFormat::R32F, stratus::TextureFormat::RGBA16F}) {
        const auto texture = context.device.createTexture(
            {.format = format, .width = kSize, .height = kSize, .renderTarget = true});
        const size_t size = stratus::textureBytes(format, kSize, kSize);
        stratus::CommandList* frame = context.device.beginFrame();
        if (!frame) return;
        frame->beginRenderPass({.target = texture, .clearColor = {0.5f, 0.25f, 1.0f, 1.0f}});
        frame->endRenderPass();
        const auto pending = frame->readback(texture);
        context.device.endFrame();
        const Image later = collect(context, pending, size);
        Image now(size);
        context.expect(context.device.readTexture(texture, now) && later == now,
                       "a readback differs from a blocking read");
        context.device.destroy(texture);
    }

    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    Image image(kBytes);
    bool rejected =
        context.device.collectReadback(whole, image) == stratus::ReadbackStatus::Failed &&
        context.device.collectReadback(cancelled, image) == stratus::ReadbackStatus::Failed;
    if (stratus::CommandList* frame = context.device.beginFrame()) {
        const std::array<stratus::Rect, 1> outside{{{kHalf, 0, kSize, 1}}};
        rejected &= !frame->readback(source) && !frame->readback(target, outside);
        frame->beginRenderPass({.target = context.target});
        rejected &= !frame->readback(target);
        frame->endRenderPass();
        context.device.endFrame();
    }
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    context.expect(rejected, "bad readbacks passed");

    context.device.destroy(source);
    context.device.destroy(target);
    context.device.destroy(depth);
}

void testThreads(Context& context) {
    constexpr std::array<uint32_t, 4> kColors{kPackedRed, kPackedGreen, kPackedBlue, kPackedWhite};
    constexpr std::array<Pixel, 4> kExpected{kRed, kGreen, kBlue, kWhite};
    constexpr int kRounds = 16;
    constexpr size_t kSide = 16;
    const auto vertex = testing::loadShader(context.device, stratus::ShaderStage::Vertex,
                                            "test_sample.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(context.device, stratus::ShaderStage::Fragment,
                                              "test_sample.frag.spv", "psMain");

    std::mutex mutex;
    std::vector<std::pair<stratus::TextureHandle, size_t>> made;
    std::atomic<bool> failed = false;
    std::vector<std::thread> workers;
    for (size_t color = 0; color < kColors.size(); ++color) {
        workers.emplace_back([&, color] {
            const std::vector<uint32_t> texels(kSide * kSide, kColors[color]);
            for (int round = 0; round < kRounds; ++round) {
                const auto texture =
                    context.device.createTexture({.width = kSide,
                                                  .height = kSide,
                                                  .data = std::as_bytes(std::span(texels)),
                                                  .mipLevels = stratus::kFullMipChain,
                                                  .generateMipmaps = true});
                const auto buffer = context.device.createBuffer({std::as_bytes(std::span(texels))});
                const auto sampler = context.device.createSampler({});
                const auto pipeline = context.device.createPipeline(
                    {vertex, fragment, stratus::TextureFormat::RGBA8});
                if (!texture || !buffer || !sampler || !pipeline) failed = true;
                context.device.destroy(buffer);
                context.device.destroy(sampler);
                context.device.destroy(pipeline);
                const std::lock_guard lock(mutex);
                made.emplace_back(texture, color);
            }
        });
    }

    size_t checked = 0;
    bool correct = true;
    while (checked < kColors.size() * kRounds) {
        std::pair<stratus::TextureHandle, size_t> next;
        {
            const std::lock_guard lock(mutex);
            if (!made.empty()) {
                next = made.back();
                made.pop_back();
            }
        }
        if (!next.first) {
            if (failed) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        correct &= matches(sample(context, next.first, context.nearest, {0.0f, 1.0f}),
                           kExpected[next.second]);
        context.device.destroy(next.first);
        ++checked;
    }
    for (std::thread& worker : workers)
        worker.join();
    context.expect(!failed, "a thread could not create resources");
    context.expect(correct, "a texture from another thread is wrong");
    context.device.destroy(vertex);
    context.device.destroy(fragment);

    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    bool twice = true;
    if (context.device.beginFrame()) {
        twice = context.device.beginFrame() != nullptr;
        context.device.endFrame();
    }
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    context.expect(!twice, "a second frame was started inside a frame");
}

void testWireframe(Context& context) {
    struct Vertex {
        std::array<float, 4> position;
        std::array<float, 4> color;
    };
    constexpr std::array<Vertex, 3> kVertices{{
        {{0.0f, 0.6f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{-0.6f, -0.5f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{0.6f, -0.5f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
    }};
    constexpr uint32_t kBaseRow = 48;
    const auto vertex = testing::loadShader(context.device, stratus::ShaderStage::Vertex,
                                            "test_triangle.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(context.device, stratus::ShaderStage::Fragment,
                                              "test_triangle.frag.spv", "psMain");
    const auto buffer = context.device.createBuffer({std::as_bytes(std::span(kVertices))});
    stratus::PipelineDesc desc{vertex, fragment, stratus::TextureFormat::RGBA8};

    const auto render = [&](stratus::PipelineHandle pipeline) {
        stratus::CommandList* commands = context.device.beginFrame();
        if (!commands) return Image{};
        commands->beginRenderPass({.target = context.target, .clearColor = {0, 0, 0, 1}});
        commands->setPipeline(pipeline);
        commands->setBuffer(0, buffer);
        commands->draw(3);
        commands->endRenderPass();
        context.device.endFrame();
        return readTarget(context);
    };
    const auto litAroundBase = [](const Image& image) {
        int count = 0;
        for (uint32_t y = kBaseRow - 2; y <= kBaseRow + 2; ++y)
            for (uint32_t x = 0; x < kSize; ++x)
                count += pixelAt(image, x, y)[0] > 128;
        return count;
    };

    const auto solid = context.device.createPipeline(desc);
    context.expect(matches(pixelAt(render(solid), kHalf, kHalf), kWhite), "solid fill is wrong");
    desc.fill = stratus::FillMode::Wireframe;
    if (context.device.supportsWireframe()) {
        const auto lines = context.device.createPipeline(desc);
        const Image image = render(lines);
        context.expect(lines && matches(pixelAt(image, kHalf, kHalf), {0, 0, 0, 255}),
                       "a wireframe was filled");
        context.expect(litAroundBase(image) > 30 && litAroundBase(image) < 90,
                       "a wireframe edge is missing");
        context.expect(matches(pixelAt(render(solid), kHalf, kHalf), kWhite),
                       "wireframe leaked into the next pipeline");
        context.device.destroy(lines);
    } else {
        stratus::logging::setMinLevel(stratus::LogLevel::Off);
        const auto lines = context.device.createPipeline(desc);
        stratus::logging::setMinLevel(stratus::LogLevel::Info);
        context.expect(!lines, "an unsupported wireframe pipeline was made");
    }
    context.device.setVsync(false);
    context.device.destroy(solid);
    context.device.destroy(buffer);
    context.device.destroy(vertex);
    context.device.destroy(fragment);
}

void testRejected(Context& context) {
    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    Image pixel;
    append(pixel, kPackedRed);
    const auto texture = context.device.createTexture({.width = 8, .height = 8});
    const bool shortData =
        static_cast<bool>(context.device.createTexture({.width = 8, .height = 8, .data = pixel}));
    const bool tooManyLevels =
        static_cast<bool>(context.device.createTexture({.width = 8, .height = 8, .mipLevels = 5}));
    bool inPass = true;
    bool outside = true;
    bool wrongSize = true;
    if (stratus::CommandList* commands = context.device.beginFrame()) {
        outside = commands->updateTexture(texture, {8, 0, 1, 1}, pixel);
        wrongSize = commands->updateTexture(texture, {0, 0, 2, 1}, pixel);
        commands->beginRenderPass({.target = context.target});
        inPass = commands->updateTexture(texture, {0, 0, 1, 1}, pixel);
        commands->endRenderPass();
        context.device.endFrame();
    }
    stratus::logging::setMinLevel(stratus::LogLevel::Info);

    context.expect(texture && !shortData && !tooManyLevels, "bad texture descriptions passed");
    context.expect(!inPass && !outside && !wrongSize, "bad texture updates passed");
    context.device.destroy(texture);
}

void testCompute(Context& context) {
    stratus::Device& device = context.device;
    if (!device.supportsCompute()) return;

    const auto fill = device.createComputePipeline(
        {.shader = testing::loadShader(device, stratus::ShaderStage::Compute,
                                       "test_compute.comp.spv", "csFill"),
         .name = "fill"});
    const auto sum = device.createComputePipeline(
        {.shader = testing::loadShader(device, stratus::ShaderStage::Compute,
                                       "test_compute.sum.spv", "csSum")});
    const auto filled =
        device.createTexture({.width = 8, .height = 8, .storage = true, .mipLevels = 2});
    const auto drawn = device.createTexture({.width = 4, .height = 4, .renderTarget = true});
    const auto result =
        device.createTexture({.width = 4, .height = 4, .renderTarget = true, .storage = true});
    const std::array<float, 4> zero{};
    const auto values = device.createBuffer({std::as_bytes(std::span(zero))});
    const auto show = device.createPipeline(
        {.vertex = testing::loadShader(device, stratus::ShaderStage::Vertex,
                                       "test_compute.vert.spv", "vsMain"),
         .fragment = testing::loadShader(device, stratus::ShaderStage::Fragment,
                                         "test_compute.frag.spv", "psMain"),
         .colorFormat = stratus::TextureFormat::RGBA8});
    const auto shown = device.createTexture({.width = 4, .height = 4, .renderTarget = true});
    context.expect(fill && sum && filled && drawn && result && values && show && shown,
                   "could not create the compute scene");
    if (!context.passed) return;

    const float quarter = 64.0f / 255.0f;
    const float half = 128.0f / 255.0f;
    const float eighth = 32.0f / 255.0f;
    const std::array<float, 8> constants{quarter, 0, 0, 1, 0, half, 0, 0};
    const std::array<float, 4> added{0, 0, eighth, 0};

    for (int frame = 0; frame < 3; ++frame) {
        stratus::CommandList* commands = device.beginFrame();
        context.expect(commands, "no frame for compute");
        if (!commands) return;
        commands->beginRenderPass({.target = drawn, .clearColor = {0, 0, eighth, 0}});
        commands->endRenderPass();

        commands->setPipeline(fill);
        commands->setConstants(std::as_bytes(std::span(constants)));
        commands->setStorageTexture(0, filled, 1);
        commands->setBuffer(0, values);
        commands->dispatch(1, 1);

        commands->setPipeline(sum);
        commands->setStorageTexture(0, {});
        commands->setStorageTexture(1, result);
        commands->setTexture(0, filled);
        commands->setTexture(1, drawn);
        commands->setUniformBuffer(
            0,
            commands->writeTransient(std::as_bytes(std::span(added)), stratus::BufferUsage::Uniform)
                .buffer);
        commands->dispatch(1, 1);

        commands->beginRenderPass({.target = shown});
        commands->setPipeline(show);
        commands->setBuffer(0, values);
        commands->draw(3);
        commands->endRenderPass();
        device.endFrame();
    }

    Image pixels(4 * 4 * kBytesPerPixel);
    context.expect(device.readTexture(result, pixels), "could not read the compute result");
    const std::array<int, 4> expected{64, 128, 64, 255};
    bool matches = true;
    for (size_t i = 0; i < pixels.size(); ++i)
        matches &= std::abs(std::to_integer<int>(pixels[i]) - expected[i % 4]) <= kTolerance;
    if (!matches)
        stratus::logging::error("test", "compute gave %d %d %d %d", std::to_integer<int>(pixels[0]),
                                std::to_integer<int>(pixels[1]), std::to_integer<int>(pixels[2]),
                                std::to_integer<int>(pixels[3]));
    context.expect(matches, "compute result is wrong");

    context.expect(device.readTexture(shown, pixels), "could not read the drawn buffer");
    const std::array<int, 4> written{0, 128, 0, 0};
    bool drawnMatches = true;
    for (size_t i = 0; i < pixels.size(); ++i)
        drawnMatches &= std::abs(std::to_integer<int>(pixels[i]) - written[i % 4]) <= kTolerance;
    context.expect(drawnMatches, "a draw did not read the buffer a shader wrote");

    device.destroy(shown);
    device.destroy(show);
    device.destroy(values);
    device.destroy(result);
    device.destroy(drawn);
    device.destroy(filled);
    device.destroy(sum);
    device.destroy(fill);
}

void testSlots(Context& context, stratus::Backend backend) {
    stratus::Device& device = context.device;
    if (!device.supportsCompute()) return;
    const stratus::DeviceLimits& limits = device.limits();
    context.expect(limits.textureSlots == stratus::kMaxTextureSlots,
                   "not every texture slot is there");
    if (limits.storageTextureSlots < stratus::kMaxStorageTextureSlots) return;

    const std::array formats{stratus::TextureFormat::R32Uint, stratus::TextureFormat::RG32F,
                             stratus::TextureFormat::RGBA32F, stratus::TextureFormat::R16Snorm};
    const std::array<stratus::Color, 4> values{
        {{77, 0, 0, 0}, {0, 128.0f / 255.0f, 0, 0}, {0, 0, 32.0f / 255.0f, 0}, {1, 0, 0, 0}}};
    std::array<stratus::TextureHandle, 4> inputs{};
    for (size_t i = 0; i < formats.size(); ++i) {
        context.expect(device.supportsStorage(formats[i]), "a new format has no storage");
        inputs[i] = device.createTexture(
            {.format = formats[i], .width = 4, .height = 4, .storage = true, .mipLevels = 2});
    }
    const auto result =
        device.createTexture({.width = 4, .height = 4, .renderTarget = true, .storage = true});
    const auto shader = testing::loadShader(device, stratus::ShaderStage::Compute,
                                            "test_compute.slots.spv", "csSlots");
    const auto pipeline = device.createComputePipeline({.shader = shader});
    context.expect(pipeline && result, "could not use the last slots");
    if (!context.passed) return;

    for (int frame = 0; frame < 2; ++frame) {
        stratus::CommandList* commands = device.beginFrame();
        context.expect(commands, "no frame for the slots");
        if (!commands) return;
        for (size_t i = 0; i < inputs.size(); ++i)
            context.expect(commands->clearTexture(inputs[i], values[i]), "could not clear");
        commands->setPipeline(pipeline);
        for (uint32_t i = 0; i < inputs.size(); ++i)
            commands->setTexture(12 + i, inputs[i]);
        commands->setStorageTexture(stratus::kMaxStorageTextureSlots - 1, result);
        commands->dispatch(1, 1);
        commands->setStorageTexture(stratus::kMaxStorageTextureSlots - 1, {});
        for (uint32_t i = 0; i < inputs.size(); ++i)
            commands->setTexture(12 + i, {});
        device.endFrame();
    }

    Image pixels(4 * 4 * kBytesPerPixel);
    context.expect(device.readTexture(result, pixels), "could not read the slot result");
    const std::array<int, 4> expected{64, 128, 32, 255};
    bool matches = true;
    for (size_t i = 0; i < pixels.size(); ++i)
        matches &= std::abs(std::to_integer<int>(pixels[i]) - expected[i % 4]) <= kTolerance;
    if (!matches)
        stratus::logging::error("test", "the last slots gave %d %d %d %d",
                                std::to_integer<int>(pixels[0]), std::to_integer<int>(pixels[1]),
                                std::to_integer<int>(pixels[2]), std::to_integer<int>(pixels[3]));
    context.expect(matches, "cleared textures were not read back right");

    const auto small =
        stratus::createDevice({.backend = backend, .textureSlots = 4, .storageTextureSlots = 2});
    context.expect(small && small->limits().textureSlots == 4 &&
                       small->limits().storageTextureSlots == 2,
                   "lowered slot counts were not kept");
    if (small) {
        stratus::logging::setMinLevel(stratus::LogLevel::Off);
        const bool accepted = static_cast<bool>(testing::loadShader(
            *small, stratus::ShaderStage::Compute, "test_compute.slots.spv", "csSlots"));
        stratus::logging::setMinLevel(stratus::LogLevel::Info);
        context.expect(!accepted, "a shader past the slot count was accepted");
    }

    device.destroy(pipeline);
    device.destroy(shader);
    device.destroy(result);
    for (const stratus::TextureHandle input : inputs)
        device.destroy(input);
}

bool runBackend(stratus::Backend backend, const char* name, bool validation) {
    const auto device = stratus::createDevice({.backend = backend, .validation = validation});
    if (!device) {
        stratus::logging::error("test", "%s: could not create a device", name);
        return false;
    }
    Context context{*device, name};
    const auto vertex = testing::loadShader(*device, stratus::ShaderStage::Vertex,
                                            "test_sample.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(*device, stratus::ShaderStage::Fragment,
                                              "test_sample.frag.spv", "psMain");
    context.pipeline = device->createPipeline({vertex, fragment, stratus::TextureFormat::RGBA8});
    context.target = device->createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    context.nearest = device->createSampler({.minFilter = stratus::Filter::Nearest,
                                             .magFilter = stratus::Filter::Nearest,
                                             .mipFilter = stratus::Filter::Nearest});
    context.expect(context.pipeline && context.target && context.nearest,
                   "could not create the scene");
    if (!context.passed) return false;

    testMipLevels(context);
    testCube(context);
    testOtherThreadInFrame(context);
    testThreads(context);
    testGeneratedMips(context);
    testRegeneratedMips(context);
    testFormats(context);
    testCompressedMips(context);
    testUpdates(context);
    testTargets(context);
    testCompute(context);
    testSlots(context, backend);
    testMultipleTargets(context);
    testMultisample(context);
    testFloatDepth(context);
    testDepthBias(context);
    testStageLinking(context);
    testLimits(context);
    testNamesAndGroups(context);
    testDestroyAfterUpload(context);
    testSwizzle(context);
    testBlit(context);
    testReadback(context);
    testDestroyInFlight(context);
    testThreads(context);
    testWireframe(context);
    testRejected(context);
    testTimingsAndMemory(backend, name, context);
    device->waitIdle();
    return context.passed;
}

#if defined(STRATUS_HAS_D3D12)
std::vector<std::pair<std::filesystem::path, uintmax_t>>
buildCached(const std::filesystem::path& directory) {
    const std::u8string text = directory.u8string();
    const auto device =
        stratus::createDevice({.backend = stratus::Backend::D3D12,
                               .cacheDirectory = reinterpret_cast<const char*>(text.c_str())});
    if (!device) return {};
    const auto vertex =
        testing::loadShader(*device, stratus::ShaderStage::Vertex, "test_link.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(*device, stratus::ShaderStage::Fragment,
                                              "test_link.frag.spv", "psMain");
    if (!device->createPipeline(
            {.vertex = vertex, .fragment = fragment, .colorFormat = stratus::TextureFormat::RGBA8}))
        return {};
    std::vector<std::pair<std::filesystem::path, uintmax_t>> files;
    for (const auto& entry : std::filesystem::directory_iterator(directory))
        files.emplace_back(entry.path(), entry.file_size());
    std::sort(files.begin(), files.end());
    return files;
}

bool testShaderCache() {
    const auto directory = std::filesystem::temp_directory_path() / "stratus_cache_test";
    std::filesystem::remove_all(directory);
    const auto first = buildCached(directory);
    bool passed = !first.empty();
    if (passed) {
        std::filesystem::resize_file(first.front().first, first.front().second / 2);
        passed = buildCached(directory) == first;
    }
    std::filesystem::remove_all(directory);
    if (!passed)
        stratus::logging::error("test", "d3d12: the shader cache was not reused or rebuilt");
    return passed;
}
#endif

struct Case {
    stratus::Backend backend;
    const char* name;
};

const std::vector<Case> kCases{
#if defined(__APPLE__)
    {stratus::Backend::Metal, "metal"},
#else
    {stratus::Backend::Vulkan, "vulkan"},
#endif
#if defined(STRATUS_HAS_OPENGL)
    {stratus::Backend::OpenGL, "opengl"},
#if !defined(_WIN32)
    {stratus::Backend::OpenGLES, "opengles"},
#endif
#endif
#if defined(STRATUS_HAS_D3D12)
    {stratus::Backend::D3D12, "d3d12"},
#endif
};

} // namespace

int main(int argc, char** argv) {
    bool validation = false;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--validation")
            validation = true;
        else if (argument == "--slang")
            testing::g_useSlang = true;
        else
            only = argument;
    }

    bool passed = true;
    bool matched = only.empty();
    for (const Case& test : kCases) {
        if (!only.empty() && only != test.name) continue;
        matched = true;
        bool ok = runBackend(test.backend, test.name, validation);
#if defined(STRATUS_HAS_D3D12)
        if (test.backend == stratus::Backend::D3D12) ok &= testShaderCache();
#endif
        stratus::logging::info("test", "%s: %s", test.name, ok ? "passed" : "failed");
        passed &= ok;
    }

    if (!matched) stratus::logging::error("test", "no backend called %s", only.c_str());
    return passed && matched ? 0 : 1;
}
