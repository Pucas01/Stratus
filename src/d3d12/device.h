#pragma once

#include "d3d12/descriptors.h"
#include "debug_groups.h"
#include "gpu_timer.h"
#include "handle_table.h"
#include "stratus/stratus.h"
#include "texture_format.h"
#include "transient_pool.h"
#include "worker_pool.h"

#include <dxgi1_6.h>
#include <filesystem>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace stratus::d3d12 {

inline constexpr uint32_t kFramesInFlight = 2;
inline constexpr uint32_t kSwapBuffers = 3;
inline constexpr DXGI_FORMAT kWindowFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
inline constexpr D3D12_RESOURCE_STATES kSampled =
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

inline constexpr UINT kTextureTableRoot = 0;
inline constexpr UINT kSamplerTableRoot = 1;
inline constexpr UINT kUniformRoot = 2;
inline constexpr UINT kStorageRoot = kUniformRoot + kMaxUniformSlots;
inline constexpr UINT kConstantRoot = kStorageRoot + kMaxBufferSlots;
inline constexpr UINT kVertexInfoRoot = kConstantRoot + 1;
inline constexpr UINT kRootCount = kVertexInfoRoot + 1;
inline constexpr UINT kImageRoot = kConstantRoot + 1;
inline constexpr UINT kComputeRootCount = kImageRoot + 1;

bool check(HRESULT result, const char* what);
void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after,
                UINT subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
DXGI_FORMAT viewFormat(TextureFormat format);

struct Buffer {
    ComPtr<ID3D12Resource> resource;
    std::byte* mapped = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS address = 0;
    BufferUsage usage = BufferUsage::Storage;
    size_t size = 0;
    bool transient = false;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    uint64_t stateEpoch = 0;
};

struct Texture {
    ComPtr<ID3D12Resource> resource;
    ComPtr<ID3D12Resource> resolved;
    TextureShape shape;
    TextureType type = TextureType::Texture2D;
    UINT mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    D3D12_CPU_DESCRIPTOR_HANDLE srv{};
    D3D12_CPU_DESCRIPTOR_HANDLE rtv{};
    D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
    std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> uavs;
    bool storage = false;
    bool renderTarget = false;
    bool depth = false;
};

struct Shader {
    ComPtr<ID3DBlob> code;
    std::string source;
    std::map<std::string, ComPtr<ID3DBlob>> linked;
    ShaderStage stage = ShaderStage::Vertex;
};

struct Pipeline {
    ComPtr<ID3D12PipelineState> state;
    PassLayout layout;
    std::array<uint32_t, kMaxVertexBuffers> strides{};
    uint32_t vertexSlots = 0;
    D3D12_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    bool compute = false;
};

struct ReadbackRegion {
    size_t offset = 0;
    size_t rowPitch = 0;
    size_t rowBytes = 0;
    uint32_t rows = 0;
};

struct Readback {
    ComPtr<ID3D12Resource> buffer;
    std::vector<ReadbackRegion> regions;
    size_t size = 0;
    uint64_t frame = 0;
};

struct Frame {
    ComPtr<ID3D12CommandAllocator> allocator;
    uint64_t value = 0;
    TransientPool staging;
};

struct Memory {
    TransientPool transient;
    GpuDescriptors views;
    GpuDescriptors samplers;
    std::map<std::array<uint32_t, kMaxSamplerSlots>, D3D12_GPU_DESCRIPTOR_HANDLE> samplerTables;
    size_t samplerPage = 0;
};

struct StagingChunk {
    ComPtr<ID3D12Resource> buffer;
    std::byte* mapped = nullptr;
    size_t used = 0;
};

struct StagingSlice {
    ID3D12Resource* buffer = nullptr;
    std::byte* mapped = nullptr;
    size_t offset = 0;
};

struct Submission {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    std::vector<ComPtr<IUnknown>> keep;
    std::vector<std::unique_ptr<GpuDescriptors>> views;
    std::vector<StagingChunk> chunks;
    size_t stagedBytes = 0;
    uint32_t count = 0;
    uint64_t value = 0;
};

struct BlitSource {
    ID3D12Resource* resource = nullptr;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    UINT mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    UINT level = 0;
    UINT layer = 0;
};

class D3D12Device;

enum Dirty : uint32_t {
    kDirtyTextures = 1u << 0,
    kDirtySamplers = 1u << 1,
    kDirtyStorage = 1u << 2,
    kDirtyUniforms = 1u << 3,
    kDirtyConstants = 1u << 4,
    kDirtyAll = (1u << 5) - 1,
};
constexpr uint32_t kAllVertexSlots = (1u << kMaxVertexBuffers) - 1;

class Recorder : public CommandList {
public:
    Recorder(D3D12Device& owner, bool isFrameList) : m_owner(owner), m_isFrameList(isFrameList) {}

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

    bool createList();
    bool beginList();
    ID3D12CommandList* finishList();

protected:
    virtual void emitPushGroup(const char* name);
    virtual void emitPopGroup();
    std::unique_lock<std::recursive_mutex> lockFrame();
    void initMemory(UINT views, UINT samplers);
    void resetState();
    void resetMemory();
    void resetBindings();
    bool isTarget(uint32_t texture) const;
    void require(Buffer& buffer, D3D12_RESOURCE_STATES state);
    Buffer& boundBuffer(uint32_t id, BufferUsage usage, BufferHandle fallback, uint32_t& offset);
    void copyTextures(const DescriptorTable& table);
    bool samplerTable(D3D12_GPU_DESCRIPTOR_HANDLE& samplers);
    void markAllDirty();
    bool flushTables();
    void flushVertexBuffers(const Pipeline& pipeline);
    bool flushBindings(const Pipeline& pipeline);
    bool prepareDraw();

    D3D12Device& m_owner;
    const bool m_isFrameList;
    ComPtr<ID3D12GraphicsCommandList> m_list;
    std::array<ComPtr<ID3D12CommandAllocator>, kFramesInFlight> m_allocators;
    std::array<Memory, kFramesInFlight> m_memory;
    DebugGroups m_groups;
    uint32_t m_computePipeline = 0;
    std::array<uint32_t, kMaxStorageTextureSlots> m_boundStorage{};
    std::array<uint32_t, kMaxStorageTextureSlots> m_boundStorageLevels{};
    bool m_inPass = false;
    PassLayout m_passLayout;
    uint32_t m_passWidth = 0;
    uint32_t m_passHeight = 0;
    uint32_t m_target = 0;
    uint32_t m_depthTarget = 0;
    uint32_t m_resolveTarget = 0;
    std::array<uint32_t, kMaxColorTargets - 1> m_extraTargets{};
    uint32_t m_pipeline = 0;
    bool m_pipelineMatchesPass = false;
    bool m_emptyScissor = false;
    uint32_t m_dirty = kDirtyAll;
    uint32_t m_dirtyVertexSlots = kAllVertexSlots;
    std::array<ID3D12DescriptorHeap*, 2> m_heaps{};
    D3D12_GPU_DESCRIPTOR_HANDLE m_textureTable{};
    D3D12_GPU_DESCRIPTOR_HANDLE m_samplerTable{};
    D3D12_INDEX_BUFFER_VIEW m_indexView{};
    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundBuffers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundOffsets{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniforms{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniformOffsets{};
    std::array<std::pair<uint32_t, uint32_t>, kMaxVertexBuffers> m_vertexBuffers{};
    uint32_t m_vertexSlots = 0;
    uint32_t m_indexBuffer = 0;
    IndexType m_indexType = IndexType::Uint16;
    uint32_t m_indexOffset = 0;
    std::array<uint32_t, kMaxConstantBytes / sizeof(uint32_t)> m_constants{};
};

class D3D12Device final : public Device, public Recorder {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~D3D12Device() override;

    BufferHandle createBuffer(const BufferDesc& desc) override;
    bool updateBuffer(BufferHandle buffer, uint32_t offset,
                      std::span<const std::byte> data) override;
    TextureHandle createTexture(const TextureDesc& desc) override;
    SamplerHandle createSampler(const SamplerDesc& desc) override;
    ShaderHandle createShader(const ShaderDesc& desc) override;
    PipelineHandle createPipeline(const PipelineDesc& desc) override;
    PipelineHandle createComputePipeline(const ComputePipelineDesc& desc) override;
    bool supportsCompute() const override { return true; }
    bool supportsStorage(TextureFormat format) const override;
    void setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel) override;
    void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) override;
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
    bool record(uint32_t parts,
                const std::function<void(CommandList&, uint32_t)>& draw) override;
    bool endFrame() override;
    bool isLost() const override;
    bool readTexture(TextureHandle texture, std::span<std::byte> pixels) override;
    ReadbackStatus collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) override;
    void waitIdle() override;
    const char* adapterName() const override { return m_adapterName.c_str(); }

    void pushGroup(const char* name) override;
    void popGroup() override;
    bool updateTexture(TextureHandle texture, const TextureRegion& region,
                       std::span<const std::byte> data) override;
    bool generateMipmaps(TextureHandle texture) override;
    bool clearTexture(TextureHandle texture, Color value) override;
    bool blit(const BlitDesc& desc) override;
    ReadbackHandle readback(TextureHandle texture, std::span<const Rect> areas) override;

private:
    friend class Recorder;

    D3D12Device() : Recorder(*this, true) {}

    bool splitSubmit(const std::vector<ID3D12CommandList*>& parts);

    BufferHandle makeBuffer(const BufferDesc& desc);
    TextureHandle makeTexture(const TextureDesc& desc);
    PipelineHandle makePipeline(const PipelineDesc& desc);
    PipelineHandle makeComputePipeline(const ComputePipelineDesc& desc);
    bool isStorageBound(uint32_t texture) const;
    void emitPushGroup(const char* name) override;
    void emitPopGroup() override;
    bool createTimers();
    void beginTiming();
    void endTiming();
    void writeTimestamp(std::optional<uint32_t> query);

    bool init(const DeviceDesc& desc);
    bool createRootSignatures();
    bool createSwapchain(void* window);
    bool acquireBackBuffers();
    bool createDefaultResources();
    void reportMessages() const;
    void retire(IUnknown* object);
    void collectGarbage();
    void waitFor(ID3D12Fence* fence, uint64_t value) const;

    ComPtr<ID3D12Resource> allocate(D3D12_HEAP_TYPE heap, size_t size,
                                    D3D12_RESOURCE_STATES state) const;
    BufferHandle allocateBuffer(size_t size, BufferUsage usage, bool transient);
    BufferSlice reserveStaging(size_t size, size_t& offset);

    bool submitOnce(const std::function<bool(Submission&)>& record, bool wait);
    bool flushUploads(bool wait);
    bool stage(Submission& submission, size_t size, StagingSlice& slice);
    void recycle(Submission& submission);
    uint32_t sampleCounts() const;
    void createViews(Texture& texture);
    void releaseViews(Texture& texture);
    ID3D12PipelineState* blitPipeline(DXGI_FORMAT format);
    bool drawBlit(ID3D12GraphicsCommandList* list, GpuDescriptors& views, const BlitSource& source,
                  D3D12_CPU_DESCRIPTOR_HANDLE target, DXGI_FORMAT targetFormat, const Rect& area,
                  const std::array<float, 4>& uv, bool linear);
    bool recordMipmaps(ID3D12GraphicsCommandList* list, GpuDescriptors& views,
                       const Texture& texture);
    ID3D12Resource* resolveSamples(Texture& texture);
    bool recordReadback(ID3D12GraphicsCommandList* list, const Texture& texture,
                        std::span<const Rect> areas, Readback& readback);


    mutable std::recursive_mutex m_mutex;
    std::string m_adapterName;
    bool m_validation = false;
    bool m_headless = true;
    std::vector<GpuTiming> m_timings;
    bool m_gpuTimings = false;
    double m_millisecondsPerTick = 0.0;
    std::array<ComPtr<ID3D12QueryHeap>, kFramesInFlight> m_queryHeaps;
    std::array<ComPtr<ID3D12Resource>, kFramesInFlight> m_queryResults;
    std::array<TimerSpans, kFramesInFlight> m_spans;
    ComPtr<IDXGIAdapter3> m_adapter;
    DeviceLimits m_limits;
    std::filesystem::path m_cacheDirectory;

    ComPtr<IDXGIFactory4> m_factory;
    ComPtr<ID3D12Device> m_device;
    ComPtr<ID3D12CommandQueue> m_queue;
    ComPtr<ID3D12InfoQueue> m_infoQueue;
    ComPtr<ID3D12RootSignature> m_rootSignature;
    ComPtr<ID3D12RootSignature> m_computeSignature;
    D3D12_CPU_DESCRIPTOR_HANDLE m_nullStorage{};
    ComPtr<ID3D12RootSignature> m_blitSignature;
    ComPtr<ID3DBlob> m_blitVertex;
    ComPtr<ID3DBlob> m_blitFragment;
    std::map<DXGI_FORMAT, ComPtr<ID3D12PipelineState>> m_blitPipelines;

    ComPtr<ID3D12Fence> m_frameFence;
    ComPtr<ID3D12Fence> m_uploadFence;
    HANDLE m_event = nullptr;
    uint64_t m_frameValue = 0;
    uint64_t m_uploadValue = 0;
    uint64_t m_epoch = 0;
    std::vector<std::string> m_openGroups;
    std::vector<std::unique_ptr<Recorder>> m_workers;
    size_t m_workersUsed = 0;
    bool m_splitting = false;
    WorkerPool m_pool;

    CpuDescriptors m_viewDescriptors;
    CpuDescriptors m_samplerDescriptors;
    CpuDescriptors m_rtvDescriptors;
    CpuDescriptors m_dsvDescriptors;
    D3D12_CPU_DESCRIPTOR_HANDLE m_scratchRtv{};

    ComPtr<IDXGISwapChain3> m_swapchain;
    std::array<ComPtr<ID3D12Resource>, kSwapBuffers> m_backBuffers;
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, kSwapBuffers> m_backViews{};
    uint32_t m_backIndex = 0;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_swapWidth = 0;
    uint32_t m_swapHeight = 0;
    UINT m_swapFlags = 0;
    bool m_vsync = true;

    HandleTable<Buffer> m_buffers;
    HandleTable<Texture> m_textures;
    HandleTable<D3D12_CPU_DESCRIPTOR_HANDLE> m_samplers;
    HandleTable<Shader> m_shaders;
    HandleTable<Pipeline> m_pipelines;
    HandleTable<Readback> m_readbacks;
    std::vector<std::pair<uint64_t, ComPtr<IUnknown>>> m_garbage;
    std::vector<Submission> m_submissions;
    std::optional<Submission> m_pending;
    std::vector<StagingChunk> m_freeChunks;
    std::array<Frame, kFramesInFlight> m_frames;
    uint32_t m_frameIndex = 0;

    TextureHandle m_defaultTexture;
    SamplerHandle m_defaultSampler;
    BufferHandle m_defaultBuffer;
    BufferHandle m_defaultUniform;

    bool m_recording = false;

};

} // namespace stratus::d3d12
