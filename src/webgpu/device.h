#pragma once

#include "stratus/stratus.h"
#include "texture_format.h"
#include "transient_pool.h"
#include "vertex_layout.h"

#include <webgpu/webgpu.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratus::webgpu {

inline constexpr uint32_t kConstantsBinding = kMaxUniformSlots;
inline constexpr uint32_t kBindGroups = 4;

enum class BindingKind {
    Texture,
    Sampler,
    Uniform,
    ReadStorage,
    Storage,
};

struct Binding {
    uint32_t group = 0;
    uint32_t slot = 0;
    BindingKind kind = BindingKind::Texture;
    WGPUShaderStage visibility = WGPUShaderStage_None;
    WGPUTextureViewDimension dimension = WGPUTextureViewDimension_2D;
    WGPUTextureSampleType sampleType = WGPUTextureSampleType_Float;
    uint32_t samplerMask = 0;
};

struct Module {
    std::string code;
    std::vector<Binding> bindings;
};

bool reflect(std::string code, ShaderStage stage, Module& module);

class WebGPUDevice final : public Device, public CommandList {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~WebGPUDevice() override;

    BufferHandle createBuffer(const BufferDesc& desc) override;
    bool updateBuffer(BufferHandle buffer, uint32_t offset,
                      std::span<const std::byte> data) override;
    TextureHandle createTexture(const TextureDesc& desc) override;
    SamplerHandle createSampler(const SamplerDesc& desc) override;
    ShaderHandle createShader(const ShaderDesc& desc) override;
    PipelineHandle createPipeline(const PipelineDesc& desc) override;
    void destroy(BufferHandle buffer) override;
    void destroy(TextureHandle texture) override;
    void destroy(SamplerHandle sampler) override;
    void destroy(ShaderHandle shader) override;
    void destroy(PipelineHandle pipeline) override;
    void destroy(ReadbackHandle readback) override;

    bool supportsFormat(TextureFormat format) const override;
    bool supportsWireframe() const override { return false; }
    bool supportsDepthClamp() const override { return m_hasDepthClamp; }
    uint32_t maxSamples() const override { return 4; }
    const DeviceLimits& limits() const override { return m_limits; }
    std::vector<GpuTiming> timings() override { return {}; }
    MemoryStats memoryStats() override;
    void resize(uint32_t width, uint32_t height) override;
    void setVsync(bool) override {}
    CommandList* beginFrame() override;
    bool record(uint32_t parts,
                const std::function<void(CommandList&, uint32_t)>& draw) override;
    bool endFrame() override;
    bool isLost() const override { return m_lost; }
    bool readTexture(TextureHandle texture, std::span<std::byte> pixels) override;
    void waitIdle() override;
    const char* adapterName() const override { return m_adapterName.c_str(); }

    void beginRenderPass(const RenderPassDesc& desc) override;
    void endRenderPass() override;
    void pushGroup(const char* name) override;
    void popGroup() override;
    void setPipeline(PipelineHandle pipeline) override;
    void setTexture(uint32_t slot, TextureHandle texture) override;
    void setSampler(uint32_t slot, SamplerHandle sampler) override;
    void setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) override;
    void setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) override;
    BufferSlice writeTransient(std::span<const std::byte> data, BufferUsage usage) override;
    void setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) override;
    void setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) override;
    void setConstants(std::span<const std::byte> data) override;
    void setStencilReference(uint8_t reference) override;
    bool updateTexture(TextureHandle texture, const TextureRegion& region,
                       std::span<const std::byte> data) override;
    bool generateMipmaps(TextureHandle texture) override;
    bool blit(const BlitDesc& desc) override;
    ReadbackHandle readback(TextureHandle texture, std::span<const Rect> areas) override;
    ReadbackStatus collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) override;
    void setViewport(const Viewport& viewport) override;
    void setScissor(const Rect& scissor) override;
    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
              uint32_t firstInstance) override;
    void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                     int32_t vertexOffset, uint32_t firstInstance) override;

private:
    struct Buffer {
        WGPUBuffer handle = nullptr;
        BufferUsage usage = BufferUsage::Storage;
        size_t size = 0;
        std::vector<std::byte> shadow;
    };

    struct Texture {
        WGPUTexture handle = nullptr;
        WGPUTextureView view = nullptr;
        WGPUTextureView attachment = nullptr;
        WGPUTextureViewDimension dimension = WGPUTextureViewDimension_2D;
        TextureShape shape;
        bool renderTarget = false;
    };

    struct Variant {
        WGPURenderPipeline pipeline = nullptr;
        std::array<WGPUBindGroupLayout, kBindGroups> groups{};
    };

    struct Pipeline {
        WGPUShaderModule vertex = nullptr;
        WGPUShaderModule fragment = nullptr;
        std::string vertexEntry;
        std::string fragmentEntry;
        std::vector<Binding> bindings;
        PassLayout layout;
        std::vector<VertexBufferLayout> vertexBuffers;
        std::vector<VertexAttribute> attributes;
        BlendState blend;
        DepthState depth;
        StencilState stencil;
        CullMode cull = CullMode::None;
        uint8_t writeMask = kColorAll;
        PrimitiveTopology topology = PrimitiveTopology::Triangles;
        std::vector<ColorTarget> extraTargets;
        bool depthClip = true;
        std::unordered_map<uint32_t, Variant> variants;
    };

    struct Shader {
        WGPUShaderModule handle = nullptr;
        ShaderStage stage = ShaderStage::Vertex;
        std::string entry;
        std::vector<Binding> bindings;
    };

    struct Readback {
        WGPUBuffer buffer = nullptr;
        std::vector<Rect> areas;
        uint32_t texelBytes = 4;
        size_t size = 0;
        size_t staged = 0;
        uint64_t serial = 0;
        bool requested = false;
        std::shared_ptr<int> state;
        WGPUFuture future{};
    };

    struct Bound {
        uint32_t id = 0;
        uint32_t offset = 0;
    };

    WebGPUDevice() = default;

    bool init(const DeviceDesc& desc);
    bool createDefaultResources();
    bool wait(WGPUFuture future, uint64_t timeoutNanoseconds = UINT64_MAX);
    void pushErrors();
    bool popErrors(const char* what);
    BufferHandle allocateBuffer(size_t size, BufferUsage usage, std::span<const std::byte> data,
                                bool shadow);
    void configureSurface();
    WGPUTextureView surfaceView();
    bool buildVariant(Pipeline& pipeline, uint32_t mask, Variant& variant);
    void releaseVariant(Variant& variant);
    bool prepareDraw();
    bool bindGroups(const Pipeline& pipeline, const Variant& variant);
    void forgetBindGroups();
    uint32_t unfilterableMask(const Pipeline& pipeline) const;
    bool isTarget(uint32_t texture) const;
    WGPURenderPipeline blitPipeline(WGPUTextureFormat format);
    void blitPass(WGPUCommandEncoder encoder, WGPUTextureView source, WGPUTextureView target,
                  WGPUTextureFormat format, const std::array<float, 4>& area, const Rect& to,
                  Filter filter, bool clear);
    void encodeMipmaps(WGPUCommandEncoder encoder, const Texture& texture);
    bool startReadback(WGPUCommandEncoder encoder, const Texture& texture,
                       std::span<const Rect> areas, Readback& readback);
    void requestMap(Readback& readback);
    bool finishReadback(Readback& readback, std::span<std::byte> pixels);
    WGPUTextureFormat textureFormat(TextureFormat format) const;

    WGPUInstance m_instance = nullptr;
    WGPUAdapter m_adapter = nullptr;
    WGPUDevice m_device = nullptr;
    WGPUQueue m_queue = nullptr;
    WGPUSurface m_surface = nullptr;
    WGPUTextureFormat m_surfaceFormat = WGPUTextureFormat_RGBA8Unorm;
    WGPUCommandEncoder m_encoder = nullptr;
    WGPURenderPassEncoder m_pass = nullptr;
    WGPUTexture m_surfaceTexture = nullptr;
    WGPUTextureView m_surfaceView = nullptr;
    std::string m_adapterName;
    std::string m_canvas;
    DeviceLimits m_limits;
    bool m_headless = true;
    bool m_transparent = false;
    bool m_lost = false;
    bool m_hasDepthClamp = false;
    bool m_hasDepth32Stencil = false;
    bool m_hasBc = false;
    bool m_hasAstc = false;
    bool m_hasFloatFilter = false;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_nextWidth = 0;
    uint32_t m_nextHeight = 0;
    bool m_surfaceDirty = true;

    uint32_t m_nextId = 1;
    uint64_t m_frameSerial = 0;
    std::unordered_map<uint32_t, Buffer> m_buffers;
    std::unordered_map<uint32_t, Texture> m_textures;
    std::unordered_map<uint32_t, WGPUSampler> m_samplers;
    std::unordered_map<uint32_t, Shader> m_shaders;
    std::unordered_map<uint32_t, Pipeline> m_pipelines;
    std::unordered_map<uint32_t, Readback> m_readbacks;
    std::unordered_map<uint32_t, WGPURenderPipeline> m_blitPipelines;
    TransientPool m_transient;
    std::unordered_map<std::string, WGPUBindGroup> m_bindGroups;

    TextureHandle m_defaultTexture;
    TextureHandle m_defaultTextureArray;
    TextureHandle m_defaultTextureCube;
    SamplerHandle m_defaultSampler;
    SamplerHandle m_nearestSampler;
    BufferHandle m_defaultBuffer;
    BufferHandle m_defaultUniform;

    PassLayout m_passLayout;
    std::vector<uint32_t> m_targets;
    uint32_t m_depthTarget = 0;
    uint32_t m_passWidth = 0;
    uint32_t m_passHeight = 0;
    uint32_t m_pipeline = 0;
    WGPURenderPipeline m_applied = nullptr;
    bool m_dirty = true;
    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<Bound, kMaxBufferSlots> m_boundBuffers{};
    std::array<Bound, kMaxUniformSlots> m_boundUniforms{};
    std::array<Bound, kMaxVertexBuffers> m_vertexBindings{};
    std::array<Bound, kMaxVertexBuffers> m_setVertices{};
    std::array<WGPUBindGroup, kBindGroups> m_setGroups{};
    Bound m_setIndex;
    IndexType m_setIndexType = IndexType::Uint16;
    Bound m_indexBinding;
    IndexType m_indexType = IndexType::Uint16;
    std::array<std::byte, kMaxConstantBytes> m_constants{};
    BufferSlice m_constantSlice;
    bool m_constantsDirty = true;
    uint32_t m_groupsInPass = 0;
    uint32_t m_groupsOutside = 0;
};

inline WGPUStringView view(const char* text) {
    return {text, WGPU_STRLEN};
}

} // namespace stratus::webgpu
