#pragma once

#include "debug_groups.h"
#include "gpu_timer.h"
#include "metal/translate.h"
#include "stratus/stratus.h"
#include "texture_format.h"
#include "transient_pool.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <atomic>
#include <memory>

#include <array>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratus::metal {

inline constexpr uint32_t kFramesInFlight = 2;
inline constexpr MTL::PixelFormat kWindowFormat = MTL::PixelFormatBGRA8Unorm;

template <typename T> NS::SharedPtr<T> own(T* object) {
    return NS::TransferPtr(object);
}

template <typename T> NS::SharedPtr<T> keep(T* object) {
    return NS::RetainPtr(object);
}

class AutoreleasePool {
public:
    AutoreleasePool() : m_pool(NS::AutoreleasePool::alloc()->init()) {}
    ~AutoreleasePool() { m_pool->release(); }
    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;

private:
    NS::AutoreleasePool* m_pool;
};

bool check(const void* object, NS::Error* error, const char* what);
MTL::PixelFormat pixelFormat(TextureFormat format);

class MetalDevice final : public Device, public CommandList {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~MetalDevice() override;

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
    bool supportsWireframe() const override { return true; }
    bool supportsDepthClamp() const override { return true; }
    uint32_t maxSamples() const override;
    const DeviceLimits& limits() const override { return m_limits; }
    std::vector<GpuTiming> timings() override;
    MemoryStats memoryStats() override;
    void resize(uint32_t width, uint32_t height) override;
    void setVsync(bool vsync) override;
    CommandList* beginFrame() override;
    bool endFrame() override;
    bool isLost() const override;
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
    void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                     int32_t vertexOffset, uint32_t firstInstance) override;
    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
              uint32_t firstInstance) override;

private:
    struct Buffer {
        NS::SharedPtr<MTL::Buffer> handle;
        BufferUsage usage = BufferUsage::Storage;
        size_t size = 0;
        bool transient = false;
    };

    struct Texture {
        NS::SharedPtr<MTL::Texture> handle;
        bool renderTarget = false;
        bool depth = false;
        TextureShape shape;
        NS::SharedPtr<MTL::Texture> resolved;
    };

    struct Shader {
        NS::SharedPtr<MTL::Function> function;
        ShaderStage stage = ShaderStage::Vertex;
    };

    struct Pipeline {
        NS::SharedPtr<MTL::RenderPipelineState> state;
        NS::SharedPtr<MTL::DepthStencilState> depthStencil;
        PassLayout layout;
        uint32_t vertexSlots = 0;
        MTL::PrimitiveType primitive = MTL::PrimitiveTypeTriangle;
        MTL::CullMode cull = MTL::CullModeNone;
        MTL::TriangleFillMode fill = MTL::TriangleFillModeFill;
        MTL::DepthClipMode depthClip = MTL::DepthClipModeClip;
        float depthBias = 0.0f;
        float slopeBias = 0.0f;
    };

    struct Readback {
        NS::SharedPtr<MTL::Buffer> buffer;
        NS::SharedPtr<MTL::CommandBuffer> commands;
    };

    struct VertexBinding {
        uint32_t buffer = 0;
        uint32_t offset = 0;
    };

    MetalDevice() = default;

    BufferHandle makeBuffer(const BufferDesc& desc);
    TextureHandle makeTexture(const TextureDesc& desc);
    PipelineHandle makePipeline(const PipelineDesc& desc);
    void emitPushGroup(const char* name);
    void emitPopGroup();

    bool init(const DeviceDesc& desc);
    bool createDefaultResources();
    bool createBlitLibrary();
    MTL::RenderPipelineState* blitPipeline(MTL::PixelFormat format);
    BufferHandle allocateBuffer(size_t size, BufferUsage usage, bool transient);
    void watch(MTL::CommandBuffer* commands, const char* what);
    bool submitOnce(const std::function<void(MTL::BlitCommandEncoder*)>& record, bool wait = false);
    uint32_t sampleCounts() const;
    bool clearSamples(MTL::Texture* texture);
    MTL::Texture* resolveSamples(Texture& texture);
    void attachResolve(MTL::RenderPassColorAttachmentDescriptor* color, TextureHandle target);
    void recordReadback(MTL::BlitCommandEncoder* encoder, const Texture& texture,
                        MTL::Buffer* buffer, std::span<const Rect> areas);
    void resetBindings();
    void flushBindings();
    bool prepareDraw();
    bool isTarget(uint32_t texture) const;

    std::recursive_mutex m_mutex;
    std::string m_adapterName;

    NS::SharedPtr<MTL::Device> m_device;
    NS::SharedPtr<MTL::CommandQueue> m_queue;
    NS::SharedPtr<CA::MetalLayer> m_layer;
    NS::SharedPtr<CA::MetalDrawable> m_drawable;
    NS::SharedPtr<MTL::CommandBuffer> m_commands;
    NS::SharedPtr<MTL::RenderCommandEncoder> m_encoder;
    NS::SharedPtr<MTL::Library> m_blitLibrary;
    std::unordered_map<uint32_t, NS::SharedPtr<MTL::RenderPipelineState>> m_blitPipelines;

    std::array<NS::SharedPtr<MTL::CommandBuffer>, kFramesInFlight> m_submitted;
    std::array<TransientPool, kFramesInFlight> m_transient;
    std::array<TransientPool, kFramesInFlight> m_staging;
    uint32_t m_frameIndex = 0;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_headless = false;
    DebugGroups m_groups;
    std::vector<GpuTiming> m_timings;
    bool m_gpuTimings = false;
    DeviceLimits m_limits;
    bool m_recording = false;
    std::shared_ptr<std::atomic<bool>> m_lost = std::make_shared<std::atomic<bool>>(false);

    uint32_t m_target = 0;
    std::array<uint32_t, kMaxColorTargets - 1> m_extraTargets{};
    uint32_t m_depthTarget = 0;
    uint32_t m_resolveTarget = 0;
    PassLayout m_passLayout;
    uint32_t m_passWidth = 0;
    uint32_t m_passHeight = 0;
    bool m_emptyScissor = false;

    uint32_t m_pipeline = 0;
    bool m_pipelineMatchesPass = false;
    std::array<VertexBinding, kMaxVertexBuffers> m_vertexBuffers{};
    uint32_t m_vertexSlots = 0;
    uint32_t m_indexBuffer = 0;
    uint32_t m_indexOffset = 0;
    IndexType m_indexType = IndexType::Uint16;

    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundBuffers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundOffsets{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniforms{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniformOffsets{};
    std::array<std::byte, kMaxConstantBytes> m_constants{};
    bool m_dirty = true;

    TextureHandle m_defaultTexture;
    SamplerHandle m_defaultSampler;
    BufferHandle m_defaultBuffer;
    BufferHandle m_defaultUniform;
    std::unordered_map<uint32_t, Texture> m_textures;
    std::unordered_map<uint32_t, NS::SharedPtr<MTL::SamplerState>> m_samplers;
    std::unordered_map<uint32_t, Buffer> m_buffers;
    std::unordered_map<uint32_t, Shader> m_shaders;
    std::unordered_map<uint32_t, Pipeline> m_pipelines;
    std::unordered_map<uint32_t, Readback> m_readbacks;
    uint32_t m_nextId = 1;
};

} // namespace stratus::metal
