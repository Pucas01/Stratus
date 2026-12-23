#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace stratus {

enum class Backend {
    Vulkan,
};

enum class ShaderStage {
    Vertex,
    Fragment,
};

enum class WindowSystem {
    Win32,
    Xlib,
    Wayland,
    Android,
    MetalLayer,
};

struct NativeWindow {
    WindowSystem system = WindowSystem::Win32;
    void* display = nullptr;
    void* window = nullptr;
};

inline constexpr uint32_t kMaxConstantBytes = 128;

struct ShaderHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

struct PipelineHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

struct BufferHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

struct Color {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 1.0f;
};

struct DeviceDesc {
    Backend backend = Backend::Vulkan;
    NativeWindow window;
    uint32_t width = 0;
    uint32_t height = 0;
    bool validation = false;
    bool vsync = true;
};

struct BufferDesc {
    std::span<const std::byte> data;
};

struct ShaderDesc {
    ShaderStage stage = ShaderStage::Vertex;
    std::span<const std::byte> code;
    const char* entryPoint = "main";
};

struct PipelineDesc {
    ShaderHandle vertex;
    ShaderHandle fragment;
};

class CommandList {
public:
    virtual ~CommandList() = default;

    virtual void beginRenderPass(const Color& clear) = 0;
    virtual void endRenderPass() = 0;
    virtual void setPipeline(PipelineHandle pipeline) = 0;
    virtual void setBuffer(BufferHandle buffer) = 0;
    virtual void setConstants(std::span<const std::byte> data) = 0;
    virtual void draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0,
                      uint32_t firstInstance = 0) = 0;
};

class Device {
public:
    virtual ~Device() = default;

    virtual BufferHandle createBuffer(const BufferDesc& desc) = 0;
    virtual ShaderHandle createShader(const ShaderDesc& desc) = 0;
    virtual PipelineHandle createPipeline(const PipelineDesc& desc) = 0;
    virtual void destroy(BufferHandle buffer) = 0;
    virtual void destroy(ShaderHandle shader) = 0;
    virtual void destroy(PipelineHandle pipeline) = 0;

    virtual void resize(uint32_t width, uint32_t height) = 0;
    virtual CommandList* beginFrame() = 0;
    virtual void endFrame() = 0;
    virtual void waitIdle() = 0;

    virtual const char* adapterName() const = 0;
};

std::unique_ptr<Device> createDevice(const DeviceDesc& desc);

} // namespace stratus
