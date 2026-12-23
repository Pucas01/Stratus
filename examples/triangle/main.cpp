#include "example.h"

#include <SDL3/SDL_main.h>

#include <array>
#include <span>

namespace {

struct Vertex {
    std::array<float, 4> position;
    std::array<float, 4> color;
};

constexpr std::array<Vertex, 3> kVertices{{
    {{0.0f, 0.6f, 0.0f, 1.0f}, {1.0f, 0.2f, 0.2f, 1.0f}},
    {{-0.6f, -0.5f, 0.0f, 1.0f}, {0.2f, 1.0f, 0.2f, 1.0f}},
    {{0.6f, -0.5f, 0.0f, 1.0f}, {0.2f, 0.4f, 1.0f, 1.0f}},
}};

} // namespace

int main(int argc, char** argv) {
    stratus::BufferHandle vertices;
    return example::run(
        {.title = "Stratus triangle",
         .shaderName = "triangle",
         .background = {0.07f, 0.08f, 0.11f, 1.0f},
         .setup =
             [&vertices](stratus::Device& device) {
                 vertices = device.createBuffer({std::as_bytes(std::span(kVertices))});
                 return static_cast<bool>(vertices);
             },
         .draw =
             [&vertices](stratus::CommandList& commands, const example::FrameInfo&) {
                 commands.setBuffer(0, vertices);
                 commands.draw(3);
             }},
        argc, argv);
}
