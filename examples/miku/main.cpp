#include "example.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <stratus/log.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

constexpr size_t kPaletteSize = 256;
constexpr uint32_t kOpaqueAlpha = 0xFF000000;
constexpr float kMsPerSecond = 1000.0f;

struct Header {
    uint32_t width;
    uint32_t height;
    uint32_t frames;
    uint32_t frameMs;
};

struct Gif {
    stratus::TextureHandle texture;
    stratus::SamplerHandle sampler;
    Header header{1, 1, 1, 1};
};

struct Constants {
    std::array<float, 2> window;
    std::array<float, 2> image;
    float layer;
};

std::vector<uint32_t> decode(const std::byte* data, size_t size, Header& header) {
    std::array<uint32_t, kPaletteSize> palette{};
    constexpr size_t kPixelOffset = sizeof(Header) + sizeof(palette);
    if (size < kPixelOffset) return {};
    Header read{};
    std::memcpy(&read, data, sizeof(read));
    const size_t count = static_cast<size_t>(read.width) * read.height * read.frames;
    if (count == 0 || read.frameMs == 0 || size - kPixelOffset < count) return {};
    std::memcpy(palette.data(), data + sizeof(Header), sizeof(palette));

    std::vector<uint32_t> pixels(count);
    for (size_t i = 0; i < count; ++i)
        pixels[i] = palette[static_cast<uint8_t>(data[kPixelOffset + i])] | kOpaqueAlpha;
    header = read;
    return pixels;
}

bool loadGif(stratus::Device& device, Gif& gif) {
    const std::string path = std::string(SDL_GetBasePath()) + "assets/miku.bin";
    size_t size = 0;
    void* data = SDL_LoadFile(path.c_str(), &size);
    std::vector<uint32_t> pixels;
    if (data) {
        pixels = decode(static_cast<const std::byte*>(data), size, gif.header);
        SDL_free(data);
    }
    if (pixels.empty()) {
        stratus::logging::warn("example", "assets/miku.bin is missing or invalid");
        pixels = {kOpaqueAlpha};
    }

    gif.texture = device.createTexture({.type = stratus::TextureType::Texture2DArray,
                                        .width = gif.header.width,
                                        .height = gif.header.height,
                                        .layers = gif.header.frames,
                                        .data = std::as_bytes(std::span(pixels))});
    gif.sampler = device.createSampler({});
    return gif.texture && gif.sampler;
}

} // namespace

int main(int argc, char** argv) {
    Gif gif;
    return example::run(
        {.title = "Stratus miku",
         .shaderName = "miku",
         .background = {0.0f, 0.0f, 0.0f, 1.0f},
         .setup = [&gif](stratus::Device& device) { return loadGif(device, gif); },
         .draw =
             [&gif](stratus::CommandList& commands, const example::FrameInfo& frame) {
                 const auto elapsed = static_cast<uint64_t>(frame.seconds * kMsPerSecond);
                 const Constants constants{
                     {frame.width, frame.height},
                     {static_cast<float>(gif.header.width), static_cast<float>(gif.header.height)},
                     static_cast<float>(elapsed / gif.header.frameMs % gif.header.frames)};
                 commands.setTexture(0, gif.texture);
                 commands.setSampler(0, gif.sampler);
                 commands.setConstants(std::as_bytes(std::span(&constants, 1)));
                 commands.draw(3);
             }},
        argc, argv);
}
