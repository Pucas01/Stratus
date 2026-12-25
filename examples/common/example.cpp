#include "example.h"

#include <SDL3/SDL.h>
#if defined(SDL_PLATFORM_APPLE)
#include <SDL3/SDL_metal.h>
#endif
#include <stratus/log.h>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif

#include <cstdlib>
#include <cstring>
#include <string>

namespace example {
stratus::NativeWindow nativeWindow(SDL_Window* window) {
    const SDL_PropertiesID properties = SDL_GetWindowProperties(window);
    const auto pointer = [properties](const char* name) {
        return SDL_GetPointerProperty(properties, name, nullptr);
    };
#if defined(__EMSCRIPTEN__)
    static char s_canvas[] = "#canvas";
    return {stratus::WindowSystem::HtmlCanvas, nullptr, s_canvas};
#elif defined(SDL_PLATFORM_WIN32)
    return {stratus::WindowSystem::Win32, pointer(SDL_PROP_WINDOW_WIN32_INSTANCE_POINTER),
            pointer(SDL_PROP_WINDOW_WIN32_HWND_POINTER)};
#elif defined(SDL_PLATFORM_APPLE)
    return {stratus::WindowSystem::MetalLayer, nullptr,
            SDL_Metal_GetLayer(SDL_Metal_CreateView(window))};
#elif defined(SDL_PLATFORM_ANDROID)
    return {stratus::WindowSystem::Android, nullptr,
            pointer(SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER)};
#else
    if (std::strcmp(SDL_GetCurrentVideoDriver(), "wayland") == 0)
        return {stratus::WindowSystem::Wayland, pointer(SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER),
                pointer(SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER)};
    const auto xid = static_cast<uintptr_t>(
        SDL_GetNumberProperty(properties, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0));
    return {stratus::WindowSystem::Xlib, pointer(SDL_PROP_WINDOW_X11_DISPLAY_POINTER),
            reinterpret_cast<void*>(xid)};
#endif
}

stratus::ShaderHandle loadShader(stratus::Device& device, stratus::ShaderStage stage,
                                 const std::string& file, const char* entryPoint) {
#if defined(__EMSCRIPTEN__)
    const std::string path = "/shaders/" + file.substr(0, file.rfind('.')) + ".wgsl";
#else
    const std::string path = std::string(SDL_GetBasePath()) + "shaders/" + file;
#endif
    size_t size = 0;
    void* data = SDL_LoadFile(path.c_str(), &size);
    if (!data) {
        stratus::logging::error("example", "%s", SDL_GetError());
        return {};
    }
    const auto shader =
        device.createShader({stage, {static_cast<const std::byte*>(data), size}, entryPoint});
    SDL_free(data);
    return shader;
}

namespace {

constexpr int kWindowWidth = 1280;
constexpr int kWindowHeight = 720;
constexpr int kIdleDelayMs = 16;
constexpr float kMsPerSecond = 1000.0f;

struct Options {
    int frameLimit = 0;
    bool validation = false;
#if defined(__EMSCRIPTEN__)
    stratus::Backend backend = stratus::Backend::WebGPU;
#elif defined(SDL_PLATFORM_APPLE)
    stratus::Backend backend = stratus::Backend::Metal;
#else
    stratus::Backend backend = stratus::Backend::Vulkan;
#endif
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--validation") == 0)
            options.validation = true;
        else if (std::strcmp(argv[i], "--gl") == 0)
            options.backend = stratus::Backend::OpenGL;
        else if (std::strcmp(argv[i], "--gles") == 0)
            options.backend = stratus::Backend::OpenGLES;
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
            options.frameLimit = std::atoi(argv[++i]);
    }
    return options;
}

int loop(SDL_Window* window, const Description& description, const Options& options) {
    int width = 0;
    int height = 0;
    SDL_GetWindowSizeInPixels(window, &width, &height);
    auto device = stratus::createDevice({.backend = options.backend,
                                         .window = nativeWindow(window),
                                         .width = static_cast<uint32_t>(width),
                                         .height = static_cast<uint32_t>(height),
                                         .validation = options.validation});
    if (!device) return 1;

    const std::string name = description.shaderName;
    const auto vertex =
        loadShader(*device, stratus::ShaderStage::Vertex, name + ".vert.spv", "vsMain");
    const auto fragment =
        loadShader(*device, stratus::ShaderStage::Fragment, name + ".frag.spv", "psMain");
    const auto pipeline = device->createPipeline({vertex, fragment});
    if (!pipeline) return 1;

    if (description.setup && !description.setup(*device)) return 1;

    int frames = 0;
    bool running = true;
    while (running && (options.frameLimit == 0 || frames < options.frameLimit)) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED ||
                       event.type == SDL_EVENT_WINDOW_RESTORED) {
                SDL_GetWindowSizeInPixels(window, &width, &height);
                device->resize(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
            } else if (event.type == SDL_EVENT_WINDOW_MINIMIZED) {
                device->resize(0, 0);
            }
        }

        stratus::CommandList* commands = device->beginFrame();
        if (!commands) {
            SDL_Delay(kIdleDelayMs);
            continue;
        }
        commands->beginRenderPass({.clearColor = description.background});
        commands->setPipeline(pipeline);
        description.draw(*commands, {static_cast<float>(SDL_GetTicks()) / kMsPerSecond,
                                     static_cast<float>(width), static_cast<float>(height)});
        commands->endRenderPass();
        device->endFrame();
        ++frames;
#if defined(__EMSCRIPTEN__)
        emscripten_sleep(kIdleDelayMs);
#endif
    }

    device->waitIdle();
    stratus::logging::info("example", "frames: %d", frames);
    return 0;
}

} // namespace

int run(const Description& description, int argc, char** argv) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        stratus::logging::error("example", "%s", SDL_GetError());
        return 1;
    }
    SDL_Window* window =
        SDL_CreateWindow(description.title, kWindowWidth, kWindowHeight, SDL_WINDOW_RESIZABLE);
    if (!window) {
        stratus::logging::error("example", "%s", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    const int result = loop(window, description, parse(argc, argv));
    SDL_DestroyWindow(window);
    SDL_Quit();
#if defined(__EMSCRIPTEN__)
    emscripten_force_exit(result);
#endif
    return result;
}

} // namespace example
