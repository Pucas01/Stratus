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

enum class BufferUsage {
    Storage,
    Vertex,
    Index,
};

enum class IndexType {
    Uint16,
    Uint32,
};

enum class VertexFormat {
    Float,
    Float2,
    Float3,
    Float4,
    UByte4Norm,
};

inline constexpr uint32_t kMaxVertexBuffers = 4;
inline constexpr uint32_t kMaxVertexAttributes = 16;
inline constexpr uint32_t kStorageOffsetAlignment = 256;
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

struct BufferSlice {
    BufferHandle buffer;
    uint32_t offset = 0;
    explicit operator bool() const { return static_cast<bool>(buffer); }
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
    BufferUsage usage = BufferUsage::Storage;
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

struct VertexBufferLayout {
    uint32_t stride = 0;
    bool perInstance = false;
};

struct VertexAttribute {
    uint32_t location = 0;
    uint32_t buffer = 0;
    VertexFormat format = VertexFormat::Float4;
    uint32_t offset = 0;
};

struct PipelineDesc {
    ShaderHandle vertex;
    ShaderHandle fragment;
    std::optional<TextureFormat> colorFormat;
    std::span<const VertexBufferLayout> vertexBuffers;
    std::span<const VertexAttribute> attributes;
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
    virtual void setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset = 0) = 0;
    virtual BufferSlice writeTransient(std::span<const std::byte> data, BufferUsage usage) = 0;
    virtual void setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset = 0) = 0;
    virtual void setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset = 0) = 0;
    virtual void setConstants(std::span<const std::byte> data) = 0;
    virtual void draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0,
                      uint32_t firstInstance = 0) = 0;
    virtual void drawIndexed(uint32_t indexCount, uint32_t instanceCount = 1,
                             uint32_t firstIndex = 0, int32_t vertexOffset = 0,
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
