#pragma once

/// @file stratus.h
/// @brief Devices, resources and command recording.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

/// @brief Graphics library over Vulkan, Metal, D3D12, OpenGL, OpenGL ES and WebGPU.
namespace stratus {

/// @brief Graphics API a Device runs on.
enum class Backend {
    Vulkan,
    OpenGL,
    OpenGLES,
    Metal,
    D3D12,
    /// In the browser through Emscripten.
    WebGPU,
};

/// @brief Pipeline stage a shader runs in.
enum class ShaderStage {
    Vertex,
    Fragment,
    /// Needs Device::supportsCompute.
    Compute,
};

/// @brief Kind of native window passed to createDevice.
enum class WindowSystem {
    /// No window: the device is headless and draws only into render targets.
    None,
    Win32,
    Xlib,
    Wayland,
    Android,
    MetalLayer,
    /// window is the CSS selector of a canvas, as a C string.
    HtmlCanvas,
};

/// @brief Platform handles of the window to present into.
struct NativeWindow {
    WindowSystem system = WindowSystem::None;
    /// Display connection, on window systems that have one.
    void* display = nullptr;
    /// Window, surface or layer handle.
    void* window = nullptr;
};

/// @brief Shape of a texture.
enum class TextureType {
    Texture2D,
    Texture2DArray,
    /// Six square layers, in the order +X, -X, +Y, -Y, +Z, -Z. Sampled only.
    Cube,
};

/// @brief Pixel format of a texture. Check Device::supportsFormat for compressed formats.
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
    /// Sampled or storage only.
    R32Uint,
    RG32F,
    RGBA32F,
    /// Sampled or storage only.
    R16Snorm,
};

/// @brief Source of one channel when a texture is sampled.
enum class Swizzle {
    Identity,
    Zero,
    One,
    Red,
    Green,
    Blue,
    Alpha,
};

/// @brief Channel swizzle of a sampled texture. Render targets cannot be swizzled.
struct ComponentMapping {
    Swizzle r = Swizzle::Identity;
    Swizzle g = Swizzle::Identity;
    Swizzle b = Swizzle::Identity;
    Swizzle a = Swizzle::Identity;
    bool operator==(const ComponentMapping&) const = default;
};

/// @brief Texture filtering mode.
enum class Filter {
    Nearest,
    Linear,
};

/// @brief Behaviour of texture coordinates outside 0 to 1.
enum class AddressMode {
    Repeat,
    ClampToEdge,
    MirroredRepeat,
};

/// @brief What a buffer is bound as.
enum class BufferUsage {
    Storage,
    Vertex,
    Index,
    Uniform,
};

/// @brief Size of one index.
enum class IndexType {
    Uint16,
    Uint32,
};

/// @brief Data type of a vertex attribute.
enum class VertexFormat {
    Float,
    Float2,
    Float3,
    Float4,
    UByte4Norm,
    UInt,
    Byte4Norm,
};

/// @brief Multiplier applied to a blend input.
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

/// @brief Operation that combines the two blend inputs.
enum class BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
};

/// @brief Comparison used by the depth and stencil tests.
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

/// @brief Change made to the stencil value.
enum class StencilOp {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
};

/// @brief How vertices are assembled into primitives.
enum class PrimitiveTopology {
    Triangles,
    TriangleStrip,
    Lines,
    LineStrip,
    Points,
};

/// @brief How polygons are rasterized.
enum class FillMode {
    Solid,
    Wireframe,
};

/// @brief Faces to discard. Front faces are counter-clockwise.
enum class CullMode {
    None,
    Front,
    Back,
};

/// @name Color write mask bits
/// @{
inline constexpr uint8_t kColorRed = 1;
inline constexpr uint8_t kColorGreen = 2;
inline constexpr uint8_t kColorBlue = 4;
inline constexpr uint8_t kColorAlpha = 8;
inline constexpr uint8_t kColorAll = kColorRed | kColorGreen | kColorBlue | kColorAlpha;

/// @}
/// @brief Vertex buffer slots in a pipeline.
inline constexpr uint32_t kMaxVertexBuffers = 8;
/// @brief Vertex attributes in a pipeline.
inline constexpr uint32_t kMaxVertexAttributes = 16;
/// @brief Required alignment of a storage buffer offset.
inline constexpr uint32_t kStorageOffsetAlignment = 256;
/// @brief Largest block CommandList::setConstants accepts.
inline constexpr uint32_t kMaxConstantBytes = 128;
/// @brief Most texture binding slots a device can have. See DeviceLimits::textureSlots.
inline constexpr uint32_t kMaxTextureSlots = 16;
/// @brief Sampler binding slots.
inline constexpr uint32_t kMaxSamplerSlots = 8;
/// @brief Storage buffer binding slots.
inline constexpr uint32_t kMaxBufferSlots = 4;
/// @brief Most storage texture binding slots. See DeviceLimits::storageTextureSlots.
inline constexpr uint32_t kMaxStorageTextureSlots = 12;
/// @brief Set 2 binding of the shader's acceleration structure.
inline constexpr uint32_t kAccelerationStructureBinding = 16;
/// @brief Uniform buffer binding slots.
inline constexpr uint32_t kMaxUniformSlots = 8;
/// @brief Upper bound on the size of one uniform block. An adapter may allow less.
inline constexpr uint32_t kMaxUniformBytes = 65536;
/// @brief Required alignment of a uniform buffer offset.
inline constexpr uint32_t kUniformOffsetAlignment = 256;
/// @brief Color targets in one render pass.
inline constexpr uint32_t kMaxColorTargets = 4;
/// @brief TextureDesc::mipLevels value that allocates every level.
inline constexpr uint32_t kFullMipChain = 0;
/// @brief SamplerDesc::maxLod value that leaves the level of detail unclamped.
inline constexpr float kMaxLod = 1000.0f;

/// @brief Handle to a shader. An id of 0 is invalid.
struct ShaderHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

/// @brief Handle to a pipeline. An id of 0 is invalid.
struct PipelineHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

/// @brief Handle to a buffer. An id of 0 is invalid.
struct BufferHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

/// @brief Handle to a texture. An id of 0 is invalid.
struct TextureHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

/// @brief Handle to an acceleration structure. An id of 0 is invalid.
struct AccelerationStructureHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

/// @brief Handle to a pending readback. An id of 0 is invalid.
struct ReadbackHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

/// @brief Result of Device::collectReadback.
enum class ReadbackStatus {
    Pending,
    Ready,
    Failed,
};

/// @brief Handle to a sampler. An id of 0 is invalid.
struct SamplerHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

/// @brief Area of the target that clip space maps to, from the top left, in pixels.
struct Viewport {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float minDepth = 0.0f;
    float maxDepth = 1.0f;
};

/// @brief Pixel rectangle, from the top left.
struct Rect {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

/// @brief Part of a transient buffer, returned by CommandList::writeTransient.
struct BufferSlice {
    BufferHandle buffer;
    uint32_t offset = 0;
    explicit operator bool() const { return static_cast<bool>(buffer); }
};

/// @brief RGBA color with components from 0 to 1.
struct Color {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 1.0f;
};

/// @brief Options for createDevice.
struct DeviceDesc {
    Backend backend = Backend::Vulkan;
    /// Leave empty for a headless device.
    NativeWindow window;
    /// Window width in pixels.
    uint32_t width = 0;
    /// Window height in pixels.
    uint32_t height = 0;
    /// Vulkan validation layers, OpenGL debug output or the D3D12 debug layer.
    bool validation = false;
    bool vsync = true;
    /// Let the page show through premultiplied alpha. WebGPU and WebGL only.
    bool transparent = false;
    /// Measure the GPU time of each frame and debug group, for Device::timings.
    bool gpuTimings = false;
    /// Folder for compiled shaders and pipelines, used by D3D12, Metal and OpenGL.
    const char* cacheDirectory = nullptr;
    /// Texture binding slots, from 1 to kMaxTextureSlots. Lower it if the app needs fewer.
    uint32_t textureSlots = kMaxTextureSlots;
    /// Storage texture binding slots, from 1 to kMaxStorageTextureSlots.
    uint32_t storageTextureSlots = kMaxStorageTextureSlots;
};

/// @brief Options for Device::createBuffer.
struct BufferDesc {
    /// Initial contents. Its size is the size of the buffer and cannot be zero.
    std::span<const std::byte> data;
    BufferUsage usage = BufferUsage::Storage;
    /// name shown in graphics debuggers such as RenderDoc. Optional.
    const char* name = nullptr;
};

/// @brief Options for Device::createTexture.
struct TextureDesc {
    TextureType type = TextureType::Texture2D;
    TextureFormat format = TextureFormat::RGBA8;
    uint32_t width = 0;
    uint32_t height = 0;
    /// Layer count. Above one needs TextureType::Texture2DArray. A cube map takes six.
    uint32_t layers = 1;
    /// Required to draw into the texture or read it back. Color targets have one mip level.
    bool renderTarget = false;
    /// Lets compute shaders write the texture. Needs Device::supportsStorage.
    bool storage = false;
    /// Tightly packed levels, largest first. Only the first when generateMipmaps is set.
    std::span<const std::byte> data;
    /// Number of levels, or kFullMipChain.
    uint32_t mipLevels = 1;
    bool generateMipmaps = false;
    ComponentMapping swizzle{};
    /// Above one makes a multisampled render target, which takes no data.
    uint32_t samples = 1;
    /// Keep a render target in tile memory only, without backing RAM, where supported.
    bool memoryless = false;
    /// name shown in graphics debuggers such as RenderDoc. Optional.
    const char* name = nullptr;
};

/// @brief Rectangle of one layer and mip level. Compressed formats need 4x4 block alignment.
struct TextureRegion {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layer = 0;
    uint32_t mipLevel = 0;
};

/// @brief Number of mip levels from this size down to 1x1.
uint32_t fullMipCount(uint32_t width, uint32_t height);
/// @brief Byte size of one tightly packed layer of one level.
size_t textureBytes(TextureFormat format, uint32_t width, uint32_t height);

/// @brief Options for Device::createSampler.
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

/// @brief Options for Device::createShader.
struct ShaderDesc {
    ShaderStage stage = ShaderStage::Vertex;
    /// SPIR-V, which OpenGL, Metal and D3D12 translate. WGSL on WebGPU.
    std::span<const std::byte> code;
    const char* entryPoint = "main";
};

/// @brief Stride and step rate of one vertex buffer slot.
struct VertexBufferLayout {
    uint32_t stride = 0;
    bool perInstance = false;
};

/// @brief One vertex shader input.
struct VertexAttribute {
    uint32_t location = 0;
    /// Index into PipelineDesc::vertexBuffers.
    uint32_t buffer = 0;
    VertexFormat format = VertexFormat::Float4;
    uint32_t offset = 0;
};

/// @brief Blending of one color target.
struct BlendState {
    bool enabled = false;
    BlendFactor srcColor = BlendFactor::SrcAlpha;
    BlendFactor dstColor = BlendFactor::InvSrcAlpha;
    BlendOp colorOp = BlendOp::Add;
    BlendFactor srcAlpha = BlendFactor::One;
    BlendFactor dstAlpha = BlendFactor::InvSrcAlpha;
    BlendOp alphaOp = BlendOp::Add;
};

/// @brief Format and blending of a color target after the first.
struct ColorTarget {
    TextureFormat format = TextureFormat::RGBA8;
    BlendState blend;
    uint8_t writeMask = kColorAll;
};

/// @brief Depth test and write.
struct DepthState {
    bool test = false;
    bool write = false;
    CompareOp compare = CompareOp::LessEqual;
    /// Added to the depth of every fragment, in steps of the smallest depth difference.
    float bias = 0.0f;
    /// Added bias that grows with how steeply the surface is angled.
    float slopeBias = 0.0f;
};

/// @brief Stencil test, applied to both faces.
struct StencilState {
    bool enabled = false;
    CompareOp compare = CompareOp::Always;
    StencilOp fail = StencilOp::Keep;
    StencilOp depthFail = StencilOp::Keep;
    StencilOp pass = StencilOp::Keep;
    uint8_t readMask = 0xFF;
    uint8_t writeMask = 0xFF;
};

/// @brief Options for Device::createPipeline. It has to match the render pass it is used in.
struct PipelineDesc {
    ShaderHandle vertex;
    ShaderHandle fragment;
    /// Format of the first color target. Leave empty to draw to the window.
    std::optional<TextureFormat> colorFormat;
    std::span<const VertexBufferLayout> vertexBuffers;
    std::span<const VertexAttribute> attributes;
    /// Set when the render pass has a depth texture.
    bool depthStencil = false;
    BlendState blend;
    DepthState depth;
    StencilState stencil;
    CullMode cull = CullMode::None;
    uint8_t colorWriteMask = kColorAll;
    PrimitiveTopology topology = PrimitiveTopology::Triangles;
    TextureFormat depthFormat = TextureFormat::DepthStencil;
    /// Color targets after the first.
    std::span<const ColorTarget> extraTargets;
    FillMode fill = FillMode::Solid;
    /// Clear to clamp depth instead. Needs Device::supportsDepthClamp.
    bool depthClip = true;
    /// Sample count of the targets. The window always has one.
    uint32_t samples = 1;
    /// name shown in graphics debuggers such as RenderDoc. Optional.
    const char* name = nullptr;
};

/// @brief Options for Device::createComputePipeline.
struct ComputePipelineDesc {
    ShaderHandle shader;
    /// name shown in graphics debuggers such as RenderDoc. Optional.
    const char* name = nullptr;
};

/// @brief Targets and load behaviour of a render pass.
struct RenderPassDesc {
    /// First color target. Leave empty for the window.
    TextureHandle target;
    /// Clear the color targets instead of keeping their contents.
    bool clear = true;
    Color clearColor;
    /// Depth texture of the same size and sample count, or empty.
    TextureHandle depthStencil;
    bool clearDepthStencil = true;
    float clearDepth = 1.0f;
    uint8_t clearStencil = 0;
    /// Color targets after the first.
    std::span<const TextureHandle> extraTargets;
    /// Receives the resolved samples of a multisampled first target.
    TextureHandle resolveTarget;
    /// Drop the depth and stencil contents when the pass ends.
    bool discardDepthStencil = false;
    /// Drop the multisampled target after resolving it.
    bool discardMultisample = false;
};

/// @brief A texture copy, scaled when the two areas differ in size.
struct BlitDesc {
    TextureHandle source;
    /// Destination. Leave empty for the window.
    TextureHandle target;
    /// Zero width and height select the whole texture.
    Rect sourceArea;
    /// Zero width and height select the whole target.
    Rect targetArea;
    Filter filter = Filter::Linear;
    bool flipX = false;
    bool flipY = false;
};

/// @brief Commands of one frame, returned by Device::beginFrame.
///
/// Shader bindings are numbered as `[[vk::binding(slot, set)]]`: set 0 holds textures,
/// set 1 samplers, set 2 storage buffers and set 3 uniform buffers. Compute shaders also
/// take storage textures in set 2, at binding kMaxBufferSlots + slot.
class CommandList {
public:
    virtual ~CommandList() = default;

    /// @brief Starts a render pass and resets the viewport, scissor, pipeline and stencil
    /// reference.
    virtual void beginRenderPass(const RenderPassDesc& desc) = 0;
    /// @brief Ends the current render pass.
    virtual void endRenderPass() = 0;
    /// @brief Opens a named group of commands, shown in graphics debuggers.
    ///
    /// Groups nest. One opened inside a render pass closes in that pass, and one opened outside
    /// closes outside. Groups left open are closed when the pass or frame ends.
    virtual void pushGroup(const char* name) = 0;
    /// @brief Closes the last group opened.
    virtual void popGroup() = 0;
    /// @brief Binds a pipeline whose targets match the current pass.
    virtual void setPipeline(PipelineHandle pipeline) = 0;
    /// @brief Binds a texture to a slot in set 0.
    virtual void setTexture(uint32_t slot, TextureHandle texture) = 0;
    /// @brief Binds a sampler to a slot in set 1.
    virtual void setSampler(uint32_t slot, SamplerHandle sampler) = 0;
    /// @brief Binds a storage buffer to a slot in set 2.
    /// @param offset Multiple of kStorageOffsetAlignment.
    virtual void setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset = 0) = 0;
    /// @brief Binds one level of a storage texture for the next dispatch.
    virtual void setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel = 0);
    /// @brief Runs the bound compute pipeline. Call outside a render pass.
    ///
    /// The counts are thread groups. Later commands see what the shader wrote. A texture bound
    /// as storage cannot be sampled by the same dispatch.
    virtual void dispatch(uint32_t groupsX, uint32_t groupsY = 1, uint32_t groupsZ = 1);
    /// @brief Binds a uniform buffer to a slot in set 3.
    /// @param offset Multiple of kUniformOffsetAlignment.
    virtual void setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset = 0) = 0;
    /// @brief Copies data into memory that lasts until the frame is done.
    /// @return The slice to bind, or an empty one on failure.
    virtual BufferSlice writeTransient(std::span<const std::byte> data, BufferUsage usage) = 0;
    /// @brief Binds a BufferUsage::Vertex buffer.
    virtual void setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset = 0) = 0;
    /// @brief Binds a BufferUsage::Index buffer.
    virtual void setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset = 0) = 0;
    /// @brief Sets push constants.
    /// @param data At most kMaxConstantBytes, in multiples of four bytes.
    virtual void setConstants(std::span<const std::byte> data) = 0;
    /// @brief Sets the value the stencil test compares against.
    virtual void setStencilReference(uint8_t reference) = 0;
    /// @brief Replaces a region of a texture. Call outside a render pass.
    /// @param data Tightly packed, exactly the size of the region.
    virtual bool updateTexture(TextureHandle texture, const TextureRegion& region,
                               std::span<const std::byte> data) = 0;
    /// @brief Rebuilds the levels below the first. Call outside a render pass.
    virtual bool generateMipmaps(TextureHandle texture) = 0;
    /// @brief Fills every level and layer of a storage texture. Call outside a render pass.
    ///
    /// For R32Uint the red channel is taken as a whole number.
    virtual bool clearTexture(TextureHandle texture, Color value = {0.0f, 0.0f, 0.0f, 0.0f});
    /// @brief Sets this frame's triangles, 9 floats each. Once per frame, outside a pass.
    virtual bool buildAccelerationStructure(AccelerationStructureHandle structure,
                                            std::span<const float> positions,
                                            uint32_t opaqueTriangles = UINT32_MAX);
    /// @brief Binds a structure built this frame for ray queries.
    virtual void setAccelerationStructure(AccelerationStructureHandle structure);
    /// @brief Copies one texture into another or into the window. Call outside a render pass.
    ///
    /// Depth is copied whole, between textures of one format and size.
    virtual bool blit(const BlitDesc& desc) = 0;
    /// @brief Records a copy of a render target for the CPU. Call outside a render pass.
    /// @param areas Rectangles to copy, packed one after another. Empty copies everything.
    /// @return A handle to pass to Device::collectReadback.
    virtual ReadbackHandle readback(TextureHandle texture, std::span<const Rect> areas = {}) = 0;
    /// @brief Sets the viewport of the current pass.
    virtual void setViewport(const Viewport& viewport) = 0;
    /// @brief Limits drawing to a rectangle of the current pass.
    virtual void setScissor(const Rect& scissor) = 0;
    /// @brief Draws without an index buffer.
    virtual void draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0,
                      uint32_t firstInstance = 0) = 0;
    /// @brief Draws using the bound index buffer.
    virtual void drawIndexed(uint32_t indexCount, uint32_t instanceCount = 1,
                             uint32_t firstIndex = 0, int32_t vertexOffset = 0,
                             uint32_t firstInstance = 0) = 0;
};

/// @brief Largest sizes the adapter takes. Returned by Device::limits.
struct DeviceLimits {
    /// Width and height of a 2D texture or render target.
    uint32_t maxTextureSize = 0;
    /// Width and height of one face of a cube map.
    uint32_t maxCubeSize = 0;
    /// Layers of a 2D array texture.
    uint32_t maxTextureLayers = 0;
    /// Size of one uniform block, at most kMaxUniformBytes.
    uint32_t maxUniformBytes = 0;
    /// Highest SamplerDesc::maxAnisotropy. 1 means there is no anisotropic filtering.
    float maxAnisotropy = 1.0f;
    /// Texture slots this device has. Less than DeviceDesc::textureSlots where the adapter
    /// cannot give as many.
    uint32_t textureSlots = 0;
    /// Storage texture slots this device has. 0 without compute shaders.
    uint32_t storageTextureSlots = 0;
    /// Compute shaders can trace rays. Vulkan and Metal only.
    bool rayQuery = false;
    /// Shaders can read storage buffers. False on WebGL.
    bool storageBuffers = true;
};

/// @brief GPU time of one frame or debug group.
struct GpuTiming {
    std::string name;
    /// Nesting level. The whole frame is 0.
    uint32_t depth = 0;
    double milliseconds = 0.0;
};

/// @brief GPU memory in use. Returned by Device::memoryStats.
struct MemoryStats {
    /// Bytes asked for by buffers, counting the ones Stratus makes for itself.
    uint64_t bufferBytes = 0;
    /// Bytes of texel data in textures, without driver padding.
    uint64_t textureBytes = 0;
    /// Video memory the whole process uses, or 0 where the driver does not say.
    uint64_t usedBytes = 0;
    /// Video memory the process can use before it slows down, or 0 where unknown.
    uint64_t budgetBytes = 0;
};

/// @brief Owns the GPU resources and records frames. Made by createDevice.
///
/// Failures are reported through stratus::logging and by an empty handle or false.
class Device {
public:
    virtual ~Device() = default;

    /// @brief Creates a buffer with its initial contents.
    virtual BufferHandle createBuffer(const BufferDesc& desc) = 0;
    /// @brief Writes into a buffer immediately.
    ///
    /// Do not overwrite bytes that a frame still in flight reads.
    virtual bool updateBuffer(BufferHandle buffer, uint32_t offset,
                              std::span<const std::byte> data) = 0;
    /// @brief Creates a texture.
    virtual TextureHandle createTexture(const TextureDesc& desc) = 0;
    /// @brief Creates a sampler.
    virtual SamplerHandle createSampler(const SamplerDesc& desc) = 0;
    /// @brief Creates a shader from SPIR-V, or WGSL on WebGPU.
    virtual ShaderHandle createShader(const ShaderDesc& desc) = 0;
    /// @brief Creates a pipeline. Its shaders can be destroyed afterwards.
    virtual PipelineHandle createPipeline(const PipelineDesc& desc) = 0;
    /// @brief Creates a compute pipeline. Bind it with CommandList::setPipeline.
    virtual PipelineHandle createComputePipeline(const ComputePipelineDesc& desc);
    /// @name Destruction
    /// Resources are released once the GPU is done with them.
    /// @{
    /// @brief Makes room for that many opaque and non-opaque triangles.
    /// Needs DeviceLimits::rayQuery.
    virtual AccelerationStructureHandle createAccelerationStructure(uint32_t maxOpaque,
                                                                    uint32_t maxNonOpaque = 0);
    virtual void destroy(AccelerationStructureHandle structure);
    virtual void destroy(BufferHandle buffer) = 0;
    virtual void destroy(TextureHandle texture) = 0;
    virtual void destroy(SamplerHandle sampler) = 0;
    virtual void destroy(ShaderHandle shader) = 0;
    virtual void destroy(PipelineHandle pipeline) = 0;
    /// Drops a readback that will not be collected.
    virtual void destroy(ReadbackHandle readback) = 0;

    /// @}
    /// @brief Whether textures of this format can be created.
    virtual bool supportsFormat(TextureFormat format) const = 0;
    /// @brief Whether compute pipelines work. Only Vulkan, D3D12 and Metal have them.
    virtual bool supportsCompute() const { return false; }
    /// @brief Whether storage textures of this format can be created.
    virtual bool supportsStorage(TextureFormat) const { return false; }
    /// @brief Whether FillMode::Wireframe works.
    virtual bool supportsWireframe() const = 0;
    /// @brief Whether PipelineDesc::depthClip can be turned off.
    virtual bool supportsDepthClamp() const = 0;
    /// @brief Highest sample count for render targets.
    virtual uint32_t maxSamples() const = 0;
    /// @brief Size limits of the adapter.
    virtual const DeviceLimits& limits() const = 0;
    /// @brief GPU times of a recently finished frame, the frame first and its groups in the order
    /// they opened.
    ///
    /// Empty without DeviceDesc::gpuTimings or where the adapter cannot measure. The values are a
    /// few frames old.
    virtual std::vector<GpuTiming> timings() = 0;
    /// @brief Current memory use. Walks every resource, so do not call it for each draw.
    virtual MemoryStats memoryStats() = 0;
    /// @brief Call when the window changes size.
    virtual void resize(uint32_t width, uint32_t height) = 0;
    /// @brief Replaces the native window, or releases it with a null handle. Call outside a frame.
    /// @return False if unsupported or the surface could not be created.
    virtual bool setWindow(const NativeWindow&) { return false; }
    /// @brief Turns waiting for vertical blank on or off.
    virtual void setVsync(bool vsync) = 0;
    /// @brief Starts a frame.
    /// @return The command list, or nullptr when there is nothing to draw into, such as a minimized
    /// window, or when the device is lost. Skip the frame then.
    virtual CommandList* beginFrame() = 0;
    /// @brief Records parts of the frame, on several threads where the backend can.
    virtual bool record(uint32_t parts,
                        const std::function<void(CommandList& list, uint32_t part)>& draw) = 0;
    /// @brief Submits the frame and presents it to the window.
    /// @return False if there was no frame, or it could not be submitted or presented.
    virtual bool endFrame() = 0;
    /// @brief Whether the GPU or driver dropped the device.
    ///
    /// A lost device cannot be used again. Destroy it, create a new one and create every resource
    /// again. OpenGL and OpenGL ES does not report it.
    virtual bool isLost() const = 0;
    /// @brief Reads a whole render target and waits for the GPU. Call outside a frame.
    virtual bool readTexture(TextureHandle texture, std::span<std::byte> pixels) = 0;
    /// @brief Fetches a readback without waiting. Ready frees the handle.
    /// @param pixels Exactly the total size of the requested areas.
    virtual ReadbackStatus collectReadback(ReadbackHandle readback,
                                           std::span<std::byte> pixels) = 0;
    /// @brief Blocks until the GPU has finished all submitted work.
    virtual void waitIdle() = 0;

    /// @brief Name of the graphics adapter.
    virtual const char* adapterName() const = 0;
};

/// @brief Creates a device on the requested backend.
/// @return nullptr if the backend is not built in or cannot start.
std::unique_ptr<Device> createDevice(const DeviceDesc& desc);

} // namespace stratus
