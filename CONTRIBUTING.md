# Contributing to Stratus

## Building

Needs CMake 3.24, Ninja, a C++20 compiler, the Vulkan headers and loader, and `dxc`. CMake downloads vk-bootstrap and Vulkan Memory Allocator. The triangle example also needs SDL3.

```sh
cmake -B build --preset dev
cmake --build build
./build/triangle
./build/miku
```

The miku example plays an animated GIF in a shader. (mikudayo)

Pass `--validation` to turn on the Vulkan validation layers, if they are installed.


## Code style

- C++ code goes in the `stratus` namespace, with a sub namespace per area such as `stratus::vulkan`.
- Functions and variables are camelCase. Private members start with `m_`, file statics with `s_`.
- Don't prefix function names.
- Keep comments to a minimum, if your code needs a comment its probably not very readable

Layout is set by `.clang-format`. Run `cmake --build build --target format` before committing, or `format-check` to check without changing files.
