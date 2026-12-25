# Contributing to Stratus

## Building

Needs CMake 3.24, Ninja and a C++20 compiler. The OpenGL backend also needs EGL and `wayland-egl` on Linux, and downloads the Khronos GL headers on Windows; turn it off with `-DSTRATUS_OPENGL=OFF`. The D3D12 backend is built on Windows; turn it off with `-DSTRATUS_D3D12=OFF`. CMake downloads Vulkan-Headers, volk, vk-bootstrap, Vulkan Memory Allocator and SPIRV-Cross. The triangle example also needs SDL3.

Runtime shader compiling uses [Slang](https://github.com/shader-slang/slang).

> [!NOTE]
> Slang has no Android or iOS release, so the first configure for either builds it from source.

The [Dear ImGui](https://github.com/ocornut/imgui) renderer is a separate library, `stratus::imgui`, built with `-DSTRATUS_IMGUI=ON`.

```sh
cmake -B build --preset dev
cmake --build build
./build/triangle
./build/miku
```

The miku example plays an animated GIF in a shader. (mikudayo)

The examples use Vulkan. Pass `--gl` or `--gles` to use OpenGL 4.3 or OpenGL ES 3.2 instead.

Pass `--validation` to turn on the Vulkan validation layers, if they are installed, or OpenGL debug output.

### Web

Needs Emscripten and a `slangc`. Serve the build folder and open `triangle.html` in a browser with WebGPU.

```sh
emcmake cmake -B build-web -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATUS_SLANGC=/path/to/slangc
cmake --build build-web
python3 -m http.server -d build-web
```

`render_test.html` runs the render test and logs `EXIT 0` to the console when it passes. To run it headlessly with Node 22 or newer:

```sh
node tests/web_test.mjs build-web chromium
```

## Tests

```sh
ctest --test-dir build
```

It tests it!

## API docs

With [Doxygen](https://www.doxygen.nl) installed, build the reference from the public headers:

```sh
cmake --build build --target docs
```

Open `build/docs/html/index.html`. Document new public API with `///` comments in the header.

## Code style

- C++ code goes in the `stratus` namespace, with a sub namespace per area such as `stratus::vulkan`.
- Functions and variables are camelCase. Private members start with `m_`, file statics with `s_`.
- Don't prefix function names.
- Log through `stratus::logging`.
- Keep comments to a minimum, if your code needs a comment its probably not very readable. Doxygen comments are the exception ofc.

Layout is set by `.clang-format`. Run `cmake --build build --target format` before committing, or `format-check` to check without changing files.
