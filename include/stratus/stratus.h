#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace stratus {

enum class Backend {
    Vulkan,
    OpenGL,
    OpenGLES,
};

enum class ShaderStage {
    Vertex,
    Fragment,
};

enum class WindowSystem {
    None,
    Win32,
    Xlib,
    Wayland,
    Android,
    MetalLayer,
};

struct NativeWindow {
    WindowSystem system = WindowSystem::None;
    void* display = nullptr;
    void* window = nullptr;
};

enum class TextureType {
    Texture2D,
    Texture2DArray,
};

enum class TextureFormat {
    RGBA8,
};

enum class Filter {
    Nearest,
    Linear,
};

enum class AddressMode {
    Repeat,
    ClampToEdge,
};

inline constexpr uint32_t kMaxConstantBytes = 128;
inline constexpr uint32_t kMaxTextureSlots = 8;
inline constexpr uint32_t kMaxSamplerSlots = 8;
inline constexpr uint32_t kMaxBufferSlots = 4;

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

struct TextureHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

struct SamplerHandle {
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

struct TextureDesc {
    TextureType type = TextureType::Texture2D;
    TextureFormat format = TextureFormat::RGBA8;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
    bool renderTarget = false;
    std::span<const std::byte> data;
};

struct SamplerDesc {
    Filter filter = Filter::Linear;
    AddressMode address = AddressMode::ClampToEdge;
};

struct ShaderDesc {
    ShaderStage stage = ShaderStage::Vertex;
    std::span<const std::byte> code;
    const char* entryPoint = "main";
};

struct PipelineDesc {
    ShaderHandle vertex;
    ShaderHandle fragment;
    std::optional<TextureFormat> colorFormat;
};

struct RenderPassDesc {
    TextureHandle target;
    bool clear = true;
    Color clearColor;
};

class CommandList {
public:
    virtual ~CommandList() = default;

    virtual void beginRenderPass(const RenderPassDesc& desc) = 0;
    virtual void endRenderPass() = 0;
    virtual void setPipeline(PipelineHandle pipeline) = 0;
    virtual void setTexture(uint32_t slot, TextureHandle texture) = 0;
    virtual void setSampler(uint32_t slot, SamplerHandle sampler) = 0;
    virtual void setBuffer(uint32_t slot, BufferHandle buffer) = 0;
    virtual void setConstants(std::span<const std::byte> data) = 0;
    virtual void draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0,
                      uint32_t firstInstance = 0) = 0;
};

class Device {
public:
    virtual ~Device() = default;

    virtual BufferHandle createBuffer(const BufferDesc& desc) = 0;
    virtual TextureHandle createTexture(const TextureDesc& desc) = 0;
    virtual SamplerHandle createSampler(const SamplerDesc& desc) = 0;
    virtual ShaderHandle createShader(const ShaderDesc& desc) = 0;
    virtual PipelineHandle createPipeline(const PipelineDesc& desc) = 0;
    virtual void destroy(BufferHandle buffer) = 0;
    virtual void destroy(TextureHandle texture) = 0;
    virtual void destroy(SamplerHandle sampler) = 0;
    virtual void destroy(ShaderHandle shader) = 0;
    virtual void destroy(PipelineHandle pipeline) = 0;

    virtual void resize(uint32_t width, uint32_t height) = 0;
    virtual CommandList* beginFrame() = 0;
    virtual void endFrame() = 0;
    virtual bool readTexture(TextureHandle texture, std::span<std::byte> pixels) = 0;
    virtual void waitIdle() = 0;

    virtual const char* adapterName() const = 0;
};

std::unique_ptr<Device> createDevice(const DeviceDesc& desc);

} // namespace stratus
