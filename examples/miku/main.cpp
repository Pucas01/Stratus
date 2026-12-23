#include "example.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace {

constexpr size_t kEmptyGifWords = 4;

stratus::BufferHandle loadGif(stratus::Device& device) {
    const std::string path = std::string(SDL_GetBasePath()) + "assets/miku.bin";
    size_t size = 0;
    void* data = SDL_LoadFile(path.c_str(), &size);
    if (!data) {
        std::printf("assets/miku.bin is missing, showing a blank window\n");
        const std::array<uint32_t, kEmptyGifWords> empty{};
        return device.createBuffer({std::as_bytes(std::span(empty))});
    }
    const auto buffer = device.createBuffer({{static_cast<const std::byte*>(data), size}});
    SDL_free(data);
    return buffer;
}

} // namespace

int main(int argc, char** argv) {
    stratus::BufferHandle gif;
    return example::run(
        {.title = "Stratus miku",
         .shaderName = "miku",
         .background = {0.0f, 0.0f, 0.0f, 1.0f},
         .setup =
             [&gif](stratus::Device& device) {
                 gif = loadGif(device);
                 return static_cast<bool>(gif);
             },
         .draw =
             [&gif](stratus::CommandList& commands, const example::FrameInfo& frame) {
                 commands.setBuffer(gif);
                 commands.setConstants(std::as_bytes(std::span(&frame, 1)));
                 commands.draw(3);
             }},
        argc, argv);
}
