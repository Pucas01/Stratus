# Integration guide {#integration}

This gets a triangle on screen from your own CMake project. It uses SDL3 for the window, but any window library works.

You need CMake 3.24 and a C++20 compiler. On Linux, the OpenGL backend also needs EGL and `wayland-egl`.

## Add Stratus

Put Stratus in your project, for example as a submodule in `external/stratus`, then add it:

```cmake
add_subdirectory(external/stratus)
find_package(SDL3 REQUIRED CONFIG)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE stratus::stratus SDL3::SDL3)

get_property(slang_runtime GLOBAL PROPERTY STRATUS_SLANG_RUNTIME)
if(slang_runtime)
    add_custom_command(TARGET app POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${slang_runtime} "$<TARGET_FILE_DIR:app>"
        VERBATIM)
endif()
```

The last block copies the Slang libraries next to your program on Windows and macOS.

| Option | Default in your project | What it does |
|---|---|---|
| `STRATUS_SLANG` | On, always off on the web | Compile shaders at runtime |
| `STRATUS_OPENGL` | On, always off on Apple and the web | Build the OpenGL and OpenGL ES backend |
| `STRATUS_D3D12` | On, Windows only | Build the Direct3D 12 backend |
| `STRATUS_IMGUI` | Off, not available on the web | Build the `stratus::imgui` library |
| `STRATUS_WEBGL` | Off, Emscripten only | Build the WebGL 2 backend next to WebGPU |
| `STRATUS_BACKENDS` | On | Build the built-in backends. Off to [supply your own](#custom) |
| `STRATUS_SLANG_TARGET` | Empty | CMake target of a Slang you built |

## Draw a triangle

```cpp
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#if defined(SDL_PLATFORM_APPLE)
#include <SDL3/SDL_metal.h>
#endif
#include <stratus/shader_compiler.h>
#include <stratus/stratus.h>

constexpr const char* kShader = R"(
struct Varyings {
    float4 position : SV_Position;
    float3 color : COLOR0;
};

Varyings vsMain(uint vertex : SV_VertexID) {
    const float2 corners[3] = {float2(0.0, 0.6), float2(-0.6, -0.5), float2(0.6, -0.5)};
    const float3 colors[3] = {float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)};
    Varyings output;
    output.position = float4(corners[vertex], 0.0, 1.0);
    output.color = colors[vertex];
    return output;
}

float4 psMain(Varyings input) : SV_Target0 {
    return float4(input.color, 1.0);
}
)";

stratus::NativeWindow nativeWindow(SDL_Window* window) {
    const SDL_PropertiesID properties = SDL_GetWindowProperties(window);
    const auto pointer = [properties](const char* name) {
        return SDL_GetPointerProperty(properties, name, nullptr);
    };
#if defined(SDL_PLATFORM_WIN32)
    return {stratus::WindowSystem::Win32, pointer(SDL_PROP_WINDOW_WIN32_INSTANCE_POINTER),
            pointer(SDL_PROP_WINDOW_WIN32_HWND_POINTER)};
#elif defined(SDL_PLATFORM_APPLE)
    return {stratus::WindowSystem::MetalLayer, nullptr,
            SDL_Metal_GetLayer(SDL_Metal_CreateView(window))};
#elif defined(SDL_PLATFORM_ANDROID)
    return {stratus::WindowSystem::Android, nullptr,
            pointer(SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER)};
#else
    if (SDL_strcmp(SDL_GetCurrentVideoDriver(), "wayland") == 0)
        return {stratus::WindowSystem::Wayland, pointer(SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER),
                pointer(SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER)};
    const auto id = SDL_GetNumberProperty(properties, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0);
    return {stratus::WindowSystem::Xlib, pointer(SDL_PROP_WINDOW_X11_DISPLAY_POINTER),
            reinterpret_cast<void*>(static_cast<uintptr_t>(id))};
#endif
}

int main(int, char**) {
    SDL_Init(SDL_INIT_VIDEO);
    SDL_Window* window = SDL_CreateWindow("Triangle", 1280, 720, SDL_WINDOW_RESIZABLE);
    int width = 0;
    int height = 0;
    SDL_GetWindowSizeInPixels(window, &width, &height);

#if defined(SDL_PLATFORM_APPLE)
    constexpr stratus::Backend backend = stratus::Backend::Metal;
#else
    constexpr stratus::Backend backend = stratus::Backend::Vulkan;
#endif
    auto device = stratus::createDevice({.backend = backend,
                                         .window = nativeWindow(window),
                                         .width = static_cast<uint32_t>(width),
                                         .height = static_cast<uint32_t>(height)});
    if (!device)
        return 1;

    auto compiler = stratus::createShaderCompiler({.cacheDirectory = "shader_cache"});
    const auto vertexCode = compiler->compile({stratus::ShaderStage::Vertex, kShader, "vsMain"});
    const auto fragmentCode =
        compiler->compile({stratus::ShaderStage::Fragment, kShader, "psMain"});

    const auto vertex = device->createShader({stratus::ShaderStage::Vertex, vertexCode});
    const auto fragment = device->createShader({stratus::ShaderStage::Fragment, fragmentCode});
    const auto pipeline = device->createPipeline({.vertex = vertex, .fragment = fragment});
    if (!pipeline)
        return 1;

    bool running = true;
    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
                SDL_GetWindowSizeInPixels(window, &width, &height);
                device->resize(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
            }
        }

        stratus::CommandList* commands = device->beginFrame();
        if (!commands) {
            SDL_Delay(16);
            continue;
        }
        commands->beginRenderPass({.clearColor = {0.07f, 0.08f, 0.11f, 1.0f}});
        commands->setPipeline(pipeline);
        commands->draw(3);
        commands->endRenderPass();
        device->endFrame();
    }

    device->waitIdle();
    device.reset();
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
```

Compiled shaders always use the entry point `main`, so leave `ShaderDesc::entryPoint` at its default.

## Pick a backend {#backends}

You choose the backend with `DeviceDesc::backend` when you create the device.

| Backend | Value | Where it runs |
|---|---|---|
| Vulkan | `stratus::Backend::Vulkan` | Linux, Windows, Android |
| Direct3D 12 | `stratus::Backend::D3D12` | Windows |
| Metal | `stratus::Backend::Metal` | Apple |
| OpenGL 4.3 | `stratus::Backend::OpenGL` | Linux, Windows |
| OpenGL ES 3.2 | `stratus::Backend::OpenGLES` | Linux, Android |
| WebGPU | `stratus::Backend::WebGPU` | Web, with Emscripten |
| WebGL 2 | `stratus::Backend::OpenGLES` | Web, with `STRATUS_WEBGL` |

Not every backend can do everything. See [Limitations](#limitations).

for easy switching, read it from the command line and put the result in `backend`:

```cpp
stratus::Backend chooseBackend(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (SDL_strcmp(argv[i], "--gl") == 0)
            return stratus::Backend::OpenGL;
        if (SDL_strcmp(argv[i], "--gles") == 0)
            return stratus::Backend::OpenGLES;
        if (SDL_strcmp(argv[i], "--d3d12") == 0)
            return stratus::Backend::D3D12;
    }
#if defined(SDL_PLATFORM_APPLE)
    return stratus::Backend::Metal;
#else
    return stratus::Backend::Vulkan;
#endif
}
```

`createDevice` returns `nullptr` if the backend wasn't built or can't start.

## Web {#web}

The triangle above compiles its shaders at runtime, which the web build can't do. Compile them to WGSL with `slangc` before you build:

```sh
slangc shader.slang -target wgsl -entry vsMain -stage vertex -matrix-layout-column-major -o vertex.wgsl
slangc shader.slang -target wgsl -entry psMain -stage fragment -matrix-layout-column-major -o fragment.wgsl
```

Load those files into `ShaderDesc::code` and set `ShaderDesc::entryPoint` to the function name, here `vsMain` and `psMain`. Give vertex inputs the semantics `ATTRIB0`, `ATTRIB1` and so on to set their locations.

Point the device at a canvas by its CSS selector:

```cpp
static char canvas[] = "#canvas";
auto device = stratus::createDevice({.backend = stratus::Backend::WebGPU,
                                     .window = {stratus::WindowSystem::HtmlCanvas, nullptr, canvas},
                                     .width = width,
                                     .height = height});
```

Call `emscripten_sleep` once per frame so the browser can show it. Build with `emcmake cmake`; linking `stratus::stratus` adds the Emscripten flags it needs.

## Limitations {#limitations}

| Backend | Compute and storage textures | Ray queries | Storage buffers | Wireframe | Runtime shaders |
|---|---|---|---|---|---|
| Vulkan | If the adapter can | If the adapter can | Yes | If the adapter can | Yes |
| Metal | Yes | If the adapter can | Yes | Yes | Yes |
| Direct3D 12 | Yes | No | Yes | Yes | Yes |
| OpenGL 4.3 | No | No | Yes | Yes | Yes |
| OpenGL ES 3.2 | No | No | Yes | No | Yes |
| WebGPU | No | No | Yes | No | No |
| WebGL 2 | No | No | No | No | No |

Check at runtime with stratus::Device::supportsCompute, stratus::Device::supportsWireframe,
stratus::Device::supportsDepthClamp, stratus::Device::supportsFormat and stratus::Device::limits.

Some backends have further gaps:

- WebGPU has no texture swizzles.
- WebGL 2 has no texture swizzles and cannot read depth textures back.
- OpenGL ES is not available on Windows. OpenGL and OpenGL ES are not built on Apple platforms.

No backend has these:

- 3D textures
- Geometry, tessellation or mesh shaders
- Indirect draws

## Custom backend {#custom}

You can run your own backend behind the Stratus API, for a graphics API Stratus does not cover.
Derive from stratus::Device and stratus::CommandList, and create your device yourself instead of
calling stratus::createDevice.

To build Stratus without its own backends:

```cmake
set(STRATUS_BACKENDS OFF)
add_subdirectory(external/stratus)
```

Slang has no release for every platform. If yours has none, build Slang yourself and set
`STRATUS_SLANG_TARGET` to its CMake target.

### Shaders

Tell the compiler how to turn its output into the bytes your `createShader` takes, before you
create the compiler:

```cpp
std::vector<std::byte> buildShader(std::span<const std::byte> code, stratus::ShaderStage stage);

stratus::setCustomShaders({.input = stratus::ShaderFormat::SpirV,
                           .extension = "myshader",
                           .version = 1,
                           .build = &buildShader});
auto compiler = stratus::createShaderCompiler({.cacheDirectory = "shader_cache"});
```

`build` receives SPIR-V 1.5, or GLSL 4.60 if `input` is `stratus::ShaderFormat::Glsl`. Return an
empty vector when it fails. The result is cached, so raise `version` whenever `build` starts
producing different output.

## Next

- Pass data to shaders with stratus::CommandList::setBuffer, setUniformBuffer and setConstants.
- Turn on blending and depth testing in stratus::PipelineDesc.
- See the [examples](https://github.com/Pucas01/Stratus/tree/main/examples) for vertex buffers and textures.
