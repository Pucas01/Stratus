<h1 align="center">
  <img src="assets/logo.svg" alt="Stratus" width="480">
</h1>

Stratus is a small, blazingly fast C++20 graphics library.

### Why use stratus

Use it if you want to control how things get drawn without writing raw Vulkan (fair) or/and need runtime shaders (optional).

- **Speed.** Its fast.
- **Control.** You set up your own pipelines, render passes and binding slots.
- **Runtime shaders.** Hand [Slang](https://github.com/shader-slang/slang) or HLSL to `ShaderCompiler::compile` at runtime and use that on any backend.
- **Less boilerplate.** Stratus deals with the swapchain, memory, image layouts and barriers.
- **Windowing.** Use whatever window library you like, or run without a window. There's an optional [Dear ImGui](https://github.com/ocornut/imgui) renderer if you want one. For React-style UI, [creact](https://github.com/getcreact/Creact) works through the [creact-stratus](https://github.com/Linifadomra/creact-stratus) backend.

### Platforms

- Linux
- Windows
- macOS
- iOS
- Android
- Web (Emscripten)

### Backends

- Vulkan
- D3D12
- Metal
- OpenGL
- OpenGL ES
- WebGPU
- WebGL 2

You can also turn these off and [plug in your own](https://pucas01.github.io/Stratus/integration.html#custom).

### Limitations

The [per-backend table](https://pucas01.github.io/Stratus/integration.html#limitations) has the details.

Read the [docs](https://pucas01.github.io/Stratus/) to get started. See [CONTRIBUTING.md](CONTRIBUTING.md) to build it and run the examples.

### License

Stratus is licensed under the [MIT](LICENSE). This does not cover [`examples/miku/miku.bin`](examples/miku/NOTICE.md).
