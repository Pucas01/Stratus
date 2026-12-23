#include "example.h"

#include <SDL3/SDL_main.h>

int main(int argc, char** argv) {
    return example::run({.title = "Stratus triangle",
                         .shaderName = "triangle",
                         .background = {0.07f, 0.08f, 0.11f, 1.0f},
                         .setup = {},
                         .draw = [](stratus::CommandList& commands,
                                    const example::FrameInfo&) { commands.draw(3); }},
                        argc, argv);
}
