#pragma once

#include "debug_groups.h"
#include "gpu_timer.h"
#include "handle_table.h"
#include "metal/translate.h"
#include "stratus/stratus.h"
#include "texture_format.h"
#include "transient_pool.h"
#include "worker_pool.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace stratus::metal {

inline constexpr uint32_t kFramesInFlight = 3;
inline constexpr MTL::PixelFormat kWindowFormat = MTL::PixelFormatBGRA8Unorm;

template <typename T> NS::SharedPtr<T> own(T* object) {
    return NS::TransferPtr(object);
}

template <typename T> NS::SharedPtr<T> keep(T* object) {
    return NS::RetainPtr(object);
}

inline NS::String* metalString(const char* text) {
    return NS::String::string(text, NS::UTF8StringEncoding);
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

template <typename Fn> void forEachBit(uint32_t mask, Fn&& fn) {
    while (mask) {
        fn(static_cast<uint32_t>(std::countr_zero(mask)));
        mask &= mask - 1;
    }
}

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
    bool storage = false;
    bool memoryless = false;
    TextureType type = TextureType::Texture2D;
    TextureShape shape;
    NS::SharedPtr<MTL::Texture> resolved;
    std::vector<NS::SharedPtr<MTL::Texture>> mipViews;
};

struct Shader {
    NS::SharedPtr<MTL::Function> function;
    ShaderStage stage = ShaderStage::Vertex;
    ResourceMask used;
    uint32_t localSizeX = 1;
    uint32_t localSizeY = 1;
    uint32_t localSizeZ = 1;
};

struct Pipeline {
    NS::SharedPtr<MTL::RenderPipelineState> state;
    NS::SharedPtr<MTL::DepthStencilState> depthStencil;
    NS::SharedPtr<MTL::ComputePipelineState> computeState;
    PassLayout layout;
    ResourceMask vertexMask;
    ResourceMask fragmentMask;
    ResourceMask computeMask;
    uint32_t vertexSlots = 0;
    MTL::PrimitiveType primitive = MTL::PrimitiveTypeTriangle;
    MTL::CullMode cull = MTL::CullModeNone;
    MTL::TriangleFillMode fill = MTL::TriangleFillModeFill;
    MTL::DepthClipMode depthClip = MTL::DepthClipModeClip;
    float depthBias = 0.0f;
    float slopeBias = 0.0f;
    MTL::Size threadgroupSize{1, 1, 1};
    bool compute = false;
};

struct Readback {
    NS::SharedPtr<MTL::Buffer> buffer;
    NS::SharedPtr<MTL::CommandBuffer> commands;
};

struct SceneFrame {
    NS::SharedPtr<MTL::Buffer> vertices;
    NS::SharedPtr<MTL::Buffer> instances;
};

struct Scene {
    uint32_t maxOpaque = 0;
    uint32_t maxNonOpaque = 0;
    std::array<SceneFrame, kFramesInFlight> frames;
    NS::SharedPtr<MTL::Buffer> scratch;
    NS::SharedPtr<MTL::AccelerationStructure> bottom;
    NS::SharedPtr<MTL::AccelerationStructure> top;
    uint64_t builtFrame = 0;
};

struct BufferBinding {
    uint32_t id = 0;
    uint32_t offset = 0;
    MTL::Buffer* handle = nullptr;
};

struct StorageBinding {
    uint32_t texture = 0;
    uint32_t mipLevel = 0;
};

struct DirtyMask {
    uint32_t textures = 0;
    uint32_t samplers = 0;
    uint32_t storageBuffers = 0;
    uint32_t uniformBuffers = 0;
    uint32_t boundConstantBytes = 0;

    void markAll() {
        textures = ~0u;
        samplers = ~0u;
        storageBuffers = ~0u;
        uniformBuffers = ~0u;
        boundConstantBytes = 0;
    }

    bool anyFor(const ResourceMask& used) const {
        return (textures & used.textures) != 0 || (samplers & used.samplers) != 0 ||
               (storageBuffers & used.storageBuffers) != 0 ||
               (uniformBuffers & used.uniformBuffers) != 0 ||
               used.constantBytes > boundConstantBytes;
    }

    ResourceMask take(const ResourceMask& used) {
        const ResourceMask active{
            .textures = textures & used.textures,
            .samplers = samplers & used.samplers,
            .storageBuffers = storageBuffers & used.storageBuffers,
            .uniformBuffers = uniformBuffers & used.uniformBuffers,
            .constantBytes = used.constantBytes > boundConstantBytes ? used.constantBytes : 0,
        };
        textures &= ~used.textures;
        samplers &= ~used.samplers;
        storageBuffers &= ~used.storageBuffers;
        uniformBuffers &= ~used.uniformBuffers;
        if (active.constantBytes) boundConstantBytes = active.constantBytes;
        return active;
    }
};

class MetalDevice;

class Recorder : public CommandList {
public:
    Recorder(MetalDevice& owner, bool isFrameList) : m_owner(owner), m_isFrameList(isFrameList) {}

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
    void setViewport(const Viewport& viewport) override;
    void setScissor(const Rect& scissor) override;
    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
              uint32_t firstInstance) override;
    void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                     int32_t vertexOffset, uint32_t firstInstance) override;

    bool beginBuffer();
    void resetState();
    void endPart();
    NS::SharedPtr<MTL::CommandBuffer> takeBuffer();

protected:
    virtual void emitPushGroup(const char* name);
    virtual void emitPopGroup();
    virtual void endActiveEncoders() {}
    std::unique_lock<std::recursive_mutex> lockFrame();
    void clearPipeline() {
        m_pipeline = 0;
        m_activePipeline = nullptr;
        m_pipelineMatchesPass = false;
    }
    void markDirty(uint32_t DirtyMask::* field, uint32_t mask) {
        m_dirtyVertex.*field |= mask;
        m_dirtyFragment.*field |= mask;
        m_dirtyCompute.*field |= mask;
    }
    void attachResolve(MTL::RenderPassColorAttachmentDescriptor* color, TextureHandle target,
                       bool discardMultisample);
    MTL::Texture* resolveTextureBinding(uint32_t slot, bool checkTargets) const;
    MTL::SamplerState* resolveSamplerBinding(uint32_t slot) const;
    template <typename SetTexture, typename SetSampler, typename SetBuffer, typename SetBytes>
    void bindResources(const ResourceMask& mask, bool checkTargets, SetTexture&& setTexture,
                       SetSampler&& setSampler, SetBuffer&& setBuffer, SetBytes&& setBytes);
    bool setBufferSlot(uint32_t slot, uint32_t alignment, BufferUsage usage, BufferHandle buffer,
                       uint32_t offset, std::span<BufferBinding> bindings, const char* kind);
    void resetBindings();
    void flushBindings(const Pipeline& pipeline);
    bool prepareDraw();
    bool isTarget(uint32_t texture) const;

    MetalDevice& m_owner;
    const bool m_isFrameList;
    NS::SharedPtr<MTL::CommandBuffer> m_commands;
    NS::SharedPtr<MTL::RenderCommandEncoder> m_encoder;
    DebugGroups m_groups;
    uint32_t m_target = 0;
    std::array<uint32_t, kMaxColorTargets - 1> m_extraTargets{};
    uint32_t m_depthTarget = 0;
    uint32_t m_resolveTarget = 0;
    PassLayout m_passLayout;
    uint32_t m_passWidth = 0;
    uint32_t m_passHeight = 0;
    bool m_emptyScissor = false;
    bool m_hasViewport = false;
    Viewport m_viewport{};
    bool m_hasScissor = false;
    MTL::ScissorRect m_scissor{};
    bool m_hasStencilReference = false;
    uint8_t m_stencilReference = 0;
    uint32_t m_pipeline = 0;
    uint32_t m_computePipeline = 0;
    const Pipeline* m_activePipeline = nullptr;
    bool m_pipelineMatchesPass = false;
    std::array<MTL::Buffer*, kConstantBufferIndex> m_encodedVertexBuffers{};
    std::array<MTL::Buffer*, kConstantBufferIndex> m_encodedFragmentBuffers{};
    std::array<MTL::Buffer*, kConstantBufferIndex> m_encodedComputeBuffers{};
    std::array<BufferBinding, kMaxVertexBuffers> m_vertexBuffers{};
    uint32_t m_vertexSlots = 0;
    BufferBinding m_indexBuffer{};
    IndexType m_indexType = IndexType::Uint16;
    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<BufferBinding, kMaxBufferSlots> m_boundBuffers{};
    std::array<BufferBinding, kMaxUniformSlots> m_boundUniforms{};
    std::array<StorageBinding, kMaxStorageTextureSlots> m_boundStorageTextures{};
    uint32_t m_boundScene = 0;
    std::array<std::byte, kMaxConstantBytes> m_constants{};
    DirtyMask m_dirtyVertex;
    DirtyMask m_dirtyFragment;
    DirtyMask m_dirtyCompute;
    uint32_t m_dirtyVertexBuffers = 0;
    uint32_t m_dirtyStorageTextures = 0;
    bool m_dirtyScene = false;
    std::array<TransientPool, kFramesInFlight> m_transient;
};

class MetalDevice final : public Device, public Recorder {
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
    PipelineHandle createComputePipeline(const ComputePipelineDesc& desc) override;
    AccelerationStructureHandle createAccelerationStructure(uint32_t maxOpaque,
                                                            uint32_t maxNonOpaque) override;
    void destroy(AccelerationStructureHandle structure) override;
    void destroy(BufferHandle buffer) override;
    void destroy(TextureHandle texture) override;
    void destroy(SamplerHandle sampler) override;
    void destroy(ShaderHandle shader) override;
    void destroy(PipelineHandle pipeline) override;
    void destroy(ReadbackHandle readback) override;

    bool supportsFormat(TextureFormat format) const override;
    bool supportsCompute() const override { return true; }
    bool supportsStorage(TextureFormat format) const override;
    bool supportsWireframe() const override { return true; }
    bool supportsDepthClamp() const override { return true; }
    uint32_t maxSamples() const override;
    const DeviceLimits& limits() const override { return m_limits; }
    std::vector<GpuTiming> timings() override;
    MemoryStats memoryStats() override;
    void resize(uint32_t width, uint32_t height) override;
    void setVsync(bool vsync) override;
    CommandList* beginFrame() override;
    bool record(uint32_t parts,
                const std::function<void(CommandList&, uint32_t)>& draw) override;
    bool endFrame() override;
    bool isLost() const override;
    bool readTexture(TextureHandle texture, std::span<std::byte> pixels) override;
    void waitIdle() override;
    const char* adapterName() const override { return m_adapterName.c_str(); }

    void pushGroup(const char* name) override;
    void popGroup() override;
    void setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel) override;
    void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) override;
    bool updateTexture(TextureHandle texture, const TextureRegion& region,
                       std::span<const std::byte> data) override;
    bool generateMipmaps(TextureHandle texture) override;
    bool clearTexture(TextureHandle texture, Color value) override;
    bool buildAccelerationStructure(AccelerationStructureHandle structure,
                                    std::span<const float> positions,
                                    uint32_t opaqueTriangles) override;
    void setAccelerationStructure(AccelerationStructureHandle structure) override;
    bool blit(const BlitDesc& desc) override;
    ReadbackHandle readback(TextureHandle texture, std::span<const Rect> areas) override;
    ReadbackStatus collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) override;

private:
    friend class Recorder;

    MetalDevice() : Recorder(*this, true) {}

    BufferHandle makeBuffer(const BufferDesc& desc);
    TextureHandle makeTexture(const TextureDesc& desc);
    void emitPushGroup(const char* name) override;
    void emitPopGroup() override;
    void endActiveEncoders() override {
        endComputePass();
        endBlitPass();
    }
    bool splitSubmit(std::span<const NS::SharedPtr<MTL::CommandBuffer>> parts);
    bool canSample() const { return m_encoder ? m_supportsDrawTimers : m_supportsStageTimers; }

    bool init(const DeviceDesc& desc);
    void initBinaryArchive(const char* cacheDirectory);
    void saveBinaryArchive();
    void initTimers();
    void sampleTimestamp(uint32_t queryIndex);
    void resolveFrameTimers(uint32_t frameIndex, MTL::CommandBuffer* previous);
    bool createDefaultResources();
    bool createBlitLibrary();
    bool createEmptyScene();
    MTL::RenderPipelineState* blitPipeline(MTL::PixelFormat format);
    BufferHandle allocateBuffer(size_t size, BufferUsage usage, bool transient,
                                MTL::ResourceOptions options);
    BufferBinding stageUpload(std::span<const std::byte> data);
    bool uploadBuffer(MTL::Buffer* dest, uint32_t offset, std::span<const std::byte> data);
    template <typename Descriptor> void recordArchive(Descriptor* descriptor);
    void watch(MTL::CommandBuffer* commands, const char* what);
    bool submitOnce(const std::function<void(MTL::BlitCommandEncoder*)>& record, bool wait = false,
                    size_t stagedBytes = 0);
    bool flushUploads(bool wait = false);
    bool clearSamples(MTL::Texture* texture);
    MTL::Texture* resolveSamples(Texture& texture);
    void recordReadback(MTL::BlitCommandEncoder* encoder, const Texture& texture,
                        MTL::Buffer* buffer, std::span<const Rect> areas);
    MTL::Texture* acquireWindowTexture();
    MTL::ComputeCommandEncoder* ensureComputeEncoder(MTL::ComputePipelineState* pipeline);
    MTL::BlitCommandEncoder* ensureBlitEncoder();
    void endComputePass();
    void endBlitPass();

    std::recursive_mutex m_mutex;
    std::string m_adapterName;

    NS::SharedPtr<MTL::Device> m_device;
    NS::SharedPtr<MTL::CommandQueue> m_queue;
    NS::SharedPtr<CA::MetalLayer> m_layer;
    NS::SharedPtr<CA::MetalDrawable> m_drawable;
    NS::SharedPtr<MTL::ComputeCommandEncoder> m_computeEncoder;
    NS::SharedPtr<MTL::BlitCommandEncoder> m_blitEncoder;
    NS::SharedPtr<MTL::CommandBuffer> m_pendingUploads;
    NS::SharedPtr<MTL::BlitCommandEncoder> m_pendingBlit;
    size_t m_pendingUploadBytes = 0;
    uint32_t m_pendingUploadCount = 0;
    MTL::ComputePipelineState* m_computePipelineHandle = nullptr;
    NS::SharedPtr<MTL::Library> m_blitLibrary;
    NS::SharedPtr<MTL::SamplerState> m_blitSamplerNearest;
    NS::SharedPtr<MTL::SamplerState> m_blitSamplerLinear;
    NS::SharedPtr<MTL::ComputePipelineState> m_copyBytes;
    NS::SharedPtr<MTL::ComputePipelineState> m_clearFloat2D;
    NS::SharedPtr<MTL::ComputePipelineState> m_clearFloat2DArray;
    NS::SharedPtr<MTL::ComputePipelineState> m_clearUint2D;
    NS::SharedPtr<MTL::ComputePipelineState> m_clearUint2DArray;
    std::vector<std::pair<MTL::PixelFormat, NS::SharedPtr<MTL::RenderPipelineState>>>
        m_blitPipelines;

    NS::SharedPtr<MTL::BinaryArchive> m_binaryArchive;
    std::filesystem::path m_archivePath;
    bool m_archiveDirty = false;

    std::array<NS::SharedPtr<MTL::CommandBuffer>, kFramesInFlight> m_submitted;
    std::array<TransientPool, kFramesInFlight> m_staging;
    std::array<NS::SharedPtr<MTL::CounterSampleBuffer>, kFramesInFlight> m_counterBuffers;
    std::array<TimerSpans, kFramesInFlight> m_timerSpans;
    std::array<MTL::Timestamp, kFramesInFlight> m_frameCpuStart{};
    std::array<MTL::Timestamp, kFramesInFlight> m_frameGpuStart{};
    bool m_supportsStageTimers = false;
    bool m_supportsDrawTimers = false;
    uint32_t m_frameIndex = 0;
    uint64_t m_frameNumber = 0;
    std::array<NS::SharedPtr<MTL::CommandBuffer>, kFramesInFlight> m_firstSubmitted;
    std::vector<std::string> m_openGroups;
    std::vector<std::unique_ptr<Recorder>> m_workers;
    size_t m_workersUsed = 0;
    bool m_splitting = false;
    WorkerPool m_pool;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_layerDirty = true;
    bool m_headless = false;
    std::vector<GpuTiming> m_timings;
    bool m_gpuTimings = false;
    DeviceLimits m_limits;
    uint32_t m_sampleCounts = 0;
    bool m_recording = false;
    std::shared_ptr<std::atomic<bool>> m_lost = std::make_shared<std::atomic<bool>>(false);






    TextureHandle m_defaultTexture;
    TextureHandle m_defaultStorageTexture;
    SamplerHandle m_defaultSampler;
    BufferHandle m_defaultBuffer;
    BufferHandle m_defaultUniform;
    MTL::Texture* m_defaultTextureHandle = nullptr;
    MTL::Texture* m_defaultStorageTextureHandle = nullptr;
    MTL::SamplerState* m_defaultSamplerHandle = nullptr;
    MTL::Buffer* m_defaultBufferHandle = nullptr;
    MTL::Buffer* m_defaultUniformHandle = nullptr;
    NS::SharedPtr<MTL::AccelerationStructure> m_emptyScene;

    HandleTable<Texture> m_textures;
    HandleTable<NS::SharedPtr<MTL::SamplerState>> m_samplers;
    HandleTable<Buffer> m_buffers;
    HandleTable<Shader> m_shaders;
    HandleTable<Pipeline> m_pipelines;
    HandleTable<Readback> m_readbacks;
    HandleTable<Scene> m_scenes;
};

template <typename SetTexture, typename SetSampler, typename SetBuffer, typename SetBytes>
void Recorder::bindResources(const ResourceMask& mask, bool checkTargets,
                                SetTexture&& setTexture, SetSampler&& setSampler,
                                SetBuffer&& setBuffer, SetBytes&& setBytes) {
    forEachBit(mask.textures,
               [&](uint32_t slot) { setTexture(resolveTextureBinding(slot, checkTargets), slot); });
    forEachBit(mask.samplers,
               [&](uint32_t slot) { setSampler(resolveSamplerBinding(slot), slot); });
    forEachBit(mask.storageBuffers, [&](uint32_t slot) {
        const BufferBinding& binding = m_boundBuffers[slot];
        setBuffer(binding.handle ? binding.handle : m_owner.m_defaultBufferHandle,
                  binding.handle ? binding.offset : 0, kStorageBufferBase + slot);
    });
    forEachBit(mask.uniformBuffers, [&](uint32_t slot) {
        const BufferBinding& binding = m_boundUniforms[slot];
        setBuffer(binding.handle ? binding.handle : m_owner.m_defaultUniformHandle,
                  binding.handle ? binding.offset : 0, kUniformBufferBase + slot);
    });
    if (mask.constantBytes) setBytes(m_constants.data(), mask.constantBytes, kConstantBufferIndex);
}

} // namespace stratus::metal
