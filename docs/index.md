# Stratus {#mainpage}

\htmlonly
<div class="hero">
  <img src="logo.svg" alt="Stratus">
  <p>A small C++ graphics library.</p>
</div>
\endhtmlonly

Stratus runs on Vulkan, D3D12, Metal, OpenGL, OpenGL ES and WebGPU, on Linux, Windows, macOS, iOS, Android and the web.

Use Stratus if you want a graphics library with a lot of control and simple runtime shader compiling.

## A frame

A stratus::Device owns your resources and hands you a stratus::CommandList once per frame.

```cpp
#include <stratus/stratus.h>

void drawFrame(stratus::Device& device, stratus::PipelineHandle pipeline) {
    stratus::CommandList* commands = device.beginFrame();
    if (!commands)
        return;
    commands->beginRenderPass({.clearColor = {0.07f, 0.08f, 0.11f, 1.0f}});
    commands->setPipeline(pipeline);
    commands->draw(3);
    commands->endRenderPass();
    device.endFrame();
}
```

New to Stratus? Follow the @ref integration "integration guide".

## Where to look

| To | Start at |
|---|---|
| Open a device | stratus::createDevice and stratus::DeviceDesc |
| Make buffers and textures | stratus::Device |
| Record drawing | stratus::CommandList |
| Set up blending and depth | stratus::PipelineDesc |
| Compile Slang shaders | stratus::ShaderCompiler |
| Draw Dear ImGui | stratus::imgui::Renderer |

Building the library and running the examples is covered in [Contributing](CONTRIBUTING.md).
