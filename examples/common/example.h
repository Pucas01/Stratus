#pragma once

#include <stratus/stratus.h>

#include <functional>
#include <string>

struct SDL_Window;

namespace example {

struct FrameInfo {
    float seconds = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
};

struct Description {
    const char* title = "";
    const char* shaderName = "";
    stratus::Color background;
    std::function<bool(stratus::Device&)> setup;
    std::function<void(stratus::CommandList&, const FrameInfo&)> draw;
};

stratus::NativeWindow nativeWindow(SDL_Window* window);
stratus::ShaderHandle loadShader(stratus::Device& device, stratus::ShaderStage stage,
                                 const std::string& file, const char* entryPoint);
int run(const Description& description, int argc, char** argv);

} // namespace example
