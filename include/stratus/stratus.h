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
    Metal,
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
    DepthStencil,
    R8,
    RG8,
    RGB565,
    R16F,
    RGBA16F,
    BC1,
    BC3,
    BC7,
    ASTC4x4,
    RGBA8Srgb,
    BC1Srgb,
    BC2,
    BC2Srgb,
    BC3Srgb,
    BC7Srgb,
    ASTC4x4Srgb,
    R32F,
    RG16F,
    Depth32F,
};

enum class Swizzle {
    Identity,
    Zero,
    One,
    Red,
    Green,
    Blue,
    Alpha,
};

struct ComponentMapping {
    Swizzle r = Swizzle::Identity;
    Swizzle g = Swizzle::Identity;
    Swizzle b = Swizzle::Identity;
    Swizzle a = Swizzle::Identity;
    bool operator==(const ComponentMapping&) const = default;
};

enum class Filter {
    Nearest,
    Linear,
};

enum class AddressMode {
    Repeat,
    ClampToEdge,
    MirroredRepeat,
};

enum class BufferUsage {
    Storage,
    Vertex,
    Index,
    Uniform,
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
    UInt,
    Byte4Norm,
};

enum class BlendFactor {
    Zero,
    One,
    SrcColor,
    InvSrcColor,
    SrcAlpha,
    InvSrcAlpha,
    DstColor,
    InvDstColor,
    DstAlpha,
    InvDstAlpha,
};

enum class BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
};

enum class CompareOp {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
};

enum class StencilOp {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
};

enum class PrimitiveTopology {
    Triangles,
    TriangleStrip,
    Lines,
    LineStrip,
    Points,
};

enum class FillMode {
    Solid,
    Wireframe,
};

enum class CullMode {
    None,
    Front,
    Back,
};

inline constexpr uint8_t kColorRed = 1;
inline constexpr uint8_t kColorGreen = 2;
inline constexpr uint8_t kColorBlue = 4;
inline constexpr uint8_t kColorAlpha = 8;
inline constexpr uint8_t kColorAll = kColorRed | kColorGreen | kColorBlue | kColorAlpha;

inline constexpr uint32_t kMaxVertexBuffers = 4;
inline constexpr uint32_t kMaxVertexAttributes = 16;
inline constexpr uint32_t kStorageOffsetAlignment = 256;
inline constexpr uint32_t kMaxConstantBytes = 128;
inline constexpr uint32_t kMaxTextureSlots = 8;
inline constexpr uint32_t kMaxSamplerSlots = 8;
inline constexpr uint32_t kMaxBufferSlots = 4;
inline constexpr uint32_t kMaxUniformSlots = 8;
inline constexpr uint32_t kMaxUniformBytes = 65536;
inline constexpr uint32_t kUniformOffsetAlignment = 256;
inline constexpr uint32_t kMaxColorTargets = 4;
inline constexpr uint32_t kFullMipChain = 0;
inline constexpr float kMaxLod = 1000.0f;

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

struct ReadbackHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

enum class ReadbackStatus {
    Pending,
    Ready,
    Failed,
};

struct SamplerHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

struct Viewport {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float minDepth = 0.0f;
    float maxDepth = 1.0f;
};

struct Rect {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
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
    uint32_t mipLevels = 1;
    bool generateMipmaps = false;
    ComponentMapping swizzle{};
    uint32_t samples = 1;
};

struct TextureRegion {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layer = 0;
    uint32_t mipLevel = 0;
};

uint32_t fullMipCount(uint32_t width, uint32_t height);
size_t textureBytes(TextureFormat format, uint32_t width, uint32_t height);

struct SamplerDesc {
    Filter minFilter = Filter::Linear;
    Filter magFilter = Filter::Linear;
    AddressMode addressU = AddressMode::ClampToEdge;
    AddressMode addressV = AddressMode::ClampToEdge;
    Filter mipFilter = Filter::Linear;
    float maxAnisotropy = 1.0f;
    float lodBias = 0.0f;
    float minLod = 0.0f;
    float maxLod = kMaxLod;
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

struct BlendState {
    bool enabled = false;
    BlendFactor srcColor = BlendFactor::SrcAlpha;
    BlendFactor dstColor = BlendFactor::InvSrcAlpha;
    BlendOp colorOp = BlendOp::Add;
    BlendFactor srcAlpha = BlendFactor::One;
    BlendFactor dstAlpha = BlendFactor::InvSrcAlpha;
    BlendOp alphaOp = BlendOp::Add;
};

struct ColorTarget {
    TextureFormat format = TextureFormat::RGBA8;
    BlendState blend;
    uint8_t writeMask = kColorAll;
};

struct DepthState {
    bool test = false;
    bool write = false;
    CompareOp compare = CompareOp::LessEqual;
};

struct StencilState {
    bool enabled = false;
    CompareOp compare = CompareOp::Always;
    StencilOp fail = StencilOp::Keep;
    StencilOp depthFail = StencilOp::Keep;
    StencilOp pass = StencilOp::Keep;
    uint8_t readMask = 0xFF;
    uint8_t writeMask = 0xFF;
};

struct PipelineDesc {
    ShaderHandle vertex;
    ShaderHandle fragment;
    std::optional<TextureFormat> colorFormat;
    std::span<const VertexBufferLayout> vertexBuffers;
    std::span<const VertexAttribute> attributes;
    bool depthStencil = false;
    BlendState blend;
    DepthState depth;
    StencilState stencil;
    CullMode cull = CullMode::None;
    uint8_t colorWriteMask = kColorAll;
    PrimitiveTopology topology = PrimitiveTopology::Triangles;
    TextureFormat depthFormat = TextureFormat::DepthStencil;
    std::span<const ColorTarget> extraTargets;
    FillMode fill = FillMode::Solid;
    bool depthClip = true;
    uint32_t samples = 1;
};

struct RenderPassDesc {
    TextureHandle target;
    bool clear = true;
    Color clearColor;
    TextureHandle depthStencil;
    bool clearDepthStencil = true;
    float clearDepth = 1.0f;
    uint8_t clearStencil = 0;
    std::span<const TextureHandle> extraTargets;
    TextureHandle resolveTarget;
};

struct BlitDesc {
    TextureHandle source;
    TextureHandle target;
    Rect sourceArea;
    Rect targetArea;
    Filter filter = Filter::Linear;
    bool flipX = false;
    bool flipY = false;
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
    virtual void setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset = 0) = 0;
    virtual BufferSlice writeTransient(std::span<const std::byte> data, BufferUsage usage) = 0;
    virtual void setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset = 0) = 0;
    virtual void setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset = 0) = 0;
    virtual void setConstants(std::span<const std::byte> data) = 0;
    virtual void setStencilReference(uint8_t reference) = 0;
    virtual bool updateTexture(TextureHandle texture, const TextureRegion& region,
                               std::span<const std::byte> data) = 0;
    virtual bool generateMipmaps(TextureHandle texture) = 0;
    virtual bool blit(const BlitDesc& desc) = 0;
    virtual ReadbackHandle readback(TextureHandle texture, std::span<const Rect> areas = {}) = 0;
    virtual void setViewport(const Viewport& viewport) = 0;
    virtual void setScissor(const Rect& scissor) = 0;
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
    virtual bool updateBuffer(BufferHandle buffer, uint32_t offset,
                              std::span<const std::byte> data) = 0;
    virtual TextureHandle createTexture(const TextureDesc& desc) = 0;
    virtual SamplerHandle createSampler(const SamplerDesc& desc) = 0;
    virtual ShaderHandle createShader(const ShaderDesc& desc) = 0;
    virtual PipelineHandle createPipeline(const PipelineDesc& desc) = 0;
    virtual void destroy(BufferHandle buffer) = 0;
    virtual void destroy(TextureHandle texture) = 0;
    virtual void destroy(SamplerHandle sampler) = 0;
    virtual void destroy(ShaderHandle shader) = 0;
    virtual void destroy(PipelineHandle pipeline) = 0;
    virtual void destroy(ReadbackHandle readback) = 0;

    virtual bool supportsFormat(TextureFormat format) const = 0;
    virtual bool supportsWireframe() const = 0;
    virtual bool supportsDepthClamp() const = 0;
    virtual uint32_t maxSamples() const = 0;
    virtual void resize(uint32_t width, uint32_t height) = 0;
    virtual void setVsync(bool vsync) = 0;
    virtual CommandList* beginFrame() = 0;
    virtual void endFrame() = 0;
    virtual bool readTexture(TextureHandle texture, std::span<std::byte> pixels) = 0;
    virtual ReadbackStatus collectReadback(ReadbackHandle readback,
                                           std::span<std::byte> pixels) = 0;
    virtual void waitIdle() = 0;

    virtual const char* adapterName() const = 0;
};

std::unique_ptr<Device> createDevice(const DeviceDesc& desc);

} // namespace stratus
