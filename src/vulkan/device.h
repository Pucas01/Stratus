#pragma once

#include "debug_groups.h"
#include "gpu_timer.h"
#include "handle_table.h"
#include "platform/iplatform.h"
#include "stratus/stratus.h"
#include "texture_format.h"
#include "transient_pool.h"

#include <VkBootstrap.h>
#include <vk_mem_alloc.h>
#include <volk.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratus::vulkan {

inline constexpr uint32_t kFramesInFlight = 2;
inline constexpr uint32_t kSetsPerPool = 256;

using BindingKey = std::array<uint32_t, std::max(kMaxTextureSlots, kMaxSamplerSlots)>;

struct BindingKeyHash {
    size_t operator()(const BindingKey& key) const {
        const auto words = std::bit_cast<std::array<uint64_t, sizeof(BindingKey) / 8>>(key);
        uint64_t hash = 0xCBF29CE484222325;
        for (const uint64_t word : words)
            hash = (hash ^ word) * 0x100000001B3;
        return static_cast<size_t>(hash ^ (hash >> 32));
    }
};

using SetCache = std::unordered_map<BindingKey, VkDescriptorSet, BindingKeyHash>;

enum BindGroup : uint32_t {
    kTextureGroup,
    kSamplerGroup,
    kBufferGroup,
    kUniformGroup,
    kBindGroupCount,
};
inline constexpr uint32_t kAllGroups = (1u << kBindGroupCount) - 1;
inline constexpr uint32_t kRebindUniforms = 1u << kBindGroupCount;
inline constexpr VkShaderStageFlags kConstantStages =
    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

bool check(VkResult result, const char* what);

static_assert(kAccelerationStructureBinding == kMaxBufferSlots + kMaxStorageTextureSlots);
VkFormat textureFormat(TextureFormat format);
VkImageAspectFlags depthAspects(VkFormat format);
void transition(VkCommandBuffer commands, VkImage image, uint32_t layers, VkImageLayout from,
                VkImageLayout to, VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT,
                uint32_t baseLevel = 0, uint32_t levels = 1);

class VulkanDevice final : public Device, public CommandList {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~VulkanDevice() override;

    BufferHandle createBuffer(const BufferDesc& desc) override;
    bool updateBuffer(BufferHandle buffer, uint32_t offset,
                      std::span<const std::byte> data) override;
    TextureHandle createTexture(const TextureDesc& desc) override;
    SamplerHandle createSampler(const SamplerDesc& desc) override;
    ShaderHandle createShader(const ShaderDesc& desc) override;
    PipelineHandle createPipeline(const PipelineDesc& desc) override;
    PipelineHandle createComputePipeline(const ComputePipelineDesc& desc) override;
    void destroy(BufferHandle buffer) override;
    void destroy(TextureHandle texture) override;
    void destroy(SamplerHandle sampler) override;
    void destroy(ShaderHandle shader) override;
    void destroy(PipelineHandle pipeline) override;
    void destroy(ReadbackHandle readback) override;

    bool supportsFormat(TextureFormat format) const override;
    bool supportsCompute() const override { return m_hasCompute; }
    bool supportsStorage(TextureFormat format) const override;
    bool supportsWireframe() const override { return m_hasWireframe; }
    bool supportsDepthClamp() const override { return m_hasDepthClamp; }
    uint32_t maxSamples() const override { return std::bit_floor(m_sampleCounts); }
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
    void setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel) override;
    void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) override;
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
    bool clearTexture(TextureHandle texture, Color value) override;
    AccelerationStructureHandle createAccelerationStructure(uint32_t maxOpaque,
                                                            uint32_t maxNonOpaque) override;
    void destroy(AccelerationStructureHandle structure) override;
    bool buildAccelerationStructure(AccelerationStructureHandle structure,
                                    std::span<const float> positions,
                                    uint32_t opaqueTriangles) override;
    void setAccelerationStructure(AccelerationStructureHandle structure) override;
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
    struct Staging {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        std::byte* mapped = nullptr;
        size_t size = 0;
    };

    struct Upload {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::function<void()> release;
    };

    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore imageAcquired = VK_NULL_HANDLE;
        std::vector<VkDescriptorPool> descriptorPools;
        size_t activePool = 0;
    };

    struct RayBuffer {
        VkBuffer handle = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceAddress address = 0;
        std::byte* mapped = nullptr;
    };

    struct SceneFrame {
        RayBuffer vertices;
        RayBuffer instances;
    };

    struct Scene {
        std::array<SceneFrame, kFramesInFlight> frames;
        RayBuffer bottomStorage;
        RayBuffer topStorage;
        RayBuffer scratch;
        VkAccelerationStructureKHR bottom = VK_NULL_HANDLE;
        VkAccelerationStructureKHR top = VK_NULL_HANDLE;
        uint64_t builtFrame = 0;
        uint32_t maxOpaque = 0;
        uint32_t maxNonOpaque = 0;
    };

    struct Buffer {
        VkBuffer handle = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        BufferUsage usage = BufferUsage::Storage;
        size_t size = 0;
        bool transient = false;
        bool coherent = false;
        std::byte* mapped = nullptr;
    };

    struct Texture {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView attachmentView = VK_NULL_HANDLE;
        std::vector<VkImageView> storageViews;
        VkExtent2D extent{};
        bool renderTarget = false;
        bool depth = false;
        TextureShape shape;
        VkImage resolved = VK_NULL_HANDLE;
        VmaAllocation resolvedAllocation = VK_NULL_HANDLE;
    };

    struct Readback {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        size_t size = 0;
        bool depth24 = false;
        uint32_t frame = 0;
        uint64_t serial = 0;
    };

    struct Pipeline {
        VkPipeline handle = VK_NULL_HANDLE;
        PassLayout layout;
        uint32_t vertexSlots = 0;
        bool compute = false;
        bool tracesRays = false;
        uint32_t uniformSlots = 1;
    };

    struct Shader {
        VkShaderModule module = VK_NULL_HANDLE;
        ShaderStage stage = ShaderStage::Vertex;
        std::string entryPoint;
        bool tracesRays = false;
        uint32_t uniformSlots = 1;
    };

    VulkanDevice() = default;

    BufferHandle makeBuffer(const BufferDesc& desc);
    TextureHandle makeTexture(const TextureDesc& desc);
    PipelineHandle makePipeline(const PipelineDesc& desc);
    PipelineHandle makeComputePipeline(const ComputePipelineDesc& desc);
    template <typename Handle> void setName(VkObjectType type, Handle object, const char* name);
    void emitPushGroup(const char* name);
    void emitPopGroup();
    bool createTimers();
    void beginTiming();
    void writeTimestamp(std::optional<uint32_t> query);

    bool init(const DeviceDesc& desc);
    bool createFrames();
    bool createLayouts();
    bool createDefaultResources();
    bool acquireImage(const Frame& frame);
    bool createReadback(const Texture& texture, size_t size, Readback& readback);
    void recordReadback(VkCommandBuffer commands, const Texture& texture, VkBuffer buffer,
                        std::span<const Rect> areas);
    bool copyReadback(const Readback& readback, std::span<std::byte> pixels);
    bool isComplete(const Readback& readback) const;
    void retire(std::function<void()> release);
    void releaseRetired(uint32_t frame);
    bool presentImage();
    TextureHandle createDepthTexture(const TextureDesc& desc);
    bool submitOnce(const std::function<void(VkCommandBuffer)>& record,
                    std::function<void()> release = {}, bool wait = false, size_t stagedBytes = 0);
    bool flushUploads(bool wait = false);
    bool submitPending(bool wait);
    Staging acquireStaging(size_t size);
    void releaseStaging(const Staging& staging);
    bool uploadTexture(VkImage image, const Staging& staging, size_t stagedBytes,
                       const TextureShape& shape, bool generate);
    void collectUploads();
    VkResult watch(VkResult result);
    void markLost();
    void resetBindings();
    bool flushBindings();
    uint32_t sampledTexture(uint32_t slot, bool compute) const;
    uint32_t boundSampler(uint32_t slot) const;
    VkDescriptorSet cachedSet(uint32_t group);
    bool prepareDraw();
    bool isTarget(uint32_t texture) const;
    VkFormat depthFormatFor(TextureFormat format) const;
    VkImageView bindDepthStencil(TextureHandle texture, VkExtent2D extent);
    void chooseDepthFormat();
    bool supportsSamples(const VkImageCreateInfo& info) const;
    TextureHandle createMultisampled(const TextureShape& shape);
    VkImageView bindResolve(TextureHandle texture);
    bool createResolved(Texture& texture);
    void resolveSamples(VkCommandBuffer commands, const Texture& texture);
    bool writeMapped(const Buffer& buffer, size_t offset, std::span<const std::byte> data);
    BufferHandle allocateBuffer(size_t size, BufferUsage usage, bool transient,
                                bool staging = false);
    bool canGenerateMipmaps(VkFormat format) const;
    VkDescriptorSet allocateSet(VkDescriptorSetLayout layout);
    void writeSet(uint32_t group, VkDescriptorSet set, bool compute = false,
                  uint32_t uniformSlots = 1);
    void writeStorageTextures(VkDescriptorSet set);
    bool createRayBuffer(RayBuffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage,
                         bool mapped);
    void destroyScene(Scene& scene);
    void writeAccelerationStructure(VkDescriptorSet set);
    bool isSceneBuilt() const;
    bool bindCompute();
    bool isStorageBound(uint32_t texture) const;
    bool createStorageViews(Texture& texture, const VkImageViewCreateInfo& info);
    bool createAllocator();
    bool recreateSwapchain();
    void destroySwapchainViews();
    void transitionImage(VkImageLayout layout);

    std::recursive_mutex m_mutex;
    std::shared_mutex m_shaderMutex;
    std::mutex m_uploadMutex;
    std::mutex m_queueMutex;
    std::vector<Upload> m_uploads;
    VkCommandBuffer m_pendingUploads = VK_NULL_HANDLE;
    std::vector<std::function<void()>> m_pendingReleases;
    size_t m_pendingBytes = 0;
    std::vector<VkFence> m_idleFences;
    std::unique_ptr<platform::IPlatform> m_platform;
    VkExtent2D m_requestedExtent{};
    std::atomic<bool> m_lost = false;
    bool m_vsync = true;
    bool m_headless = false;
    DebugGroups m_groups;
    std::vector<GpuTiming> m_timings;
    bool m_gpuTimings = false;
    double m_millisecondsPerTick = 0.0;
    uint64_t m_timestampMask = 0;
    std::array<VkQueryPool, kFramesInFlight> m_queryPools{};
    std::array<TimerSpans, kFramesInFlight> m_spans;
    bool m_hasMemoryBudget = false;
    DeviceLimits m_limits;
    bool m_inPass = false;
    bool m_hasBc = false;
    bool m_hasAstc = false;
    float m_maxAnisotropy = 1.0f;
    float m_maxLodBias = 0.0f;
    std::string m_adapterName;

    vkb::Instance m_instance;
    vkb::Device m_device;
    vkb::Swapchain m_swapchain;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    VkQueue m_presentQueue = VK_NULL_HANDLE;
    uint32_t m_graphicsFamily = 0;

    std::vector<VkImage> m_images;
    std::vector<VkImageView> m_imageViews;
    std::vector<VkSemaphore> m_renderFinished;
    std::array<Frame, kFramesInFlight> m_frames{};
    uint32_t m_frameIndex = 0;
    uint64_t m_frameSerial = 0;
    std::array<uint64_t, kFramesInFlight> m_slotSerials{};
    HandleTable<Readback> m_readbacks;
    std::array<std::vector<std::function<void()>>, kFramesInFlight> m_retired;
    std::vector<std::function<void()>> m_retiredOutsideFrame;
    std::array<TransientPool, kFramesInFlight> m_transient;
    std::array<TransientPool, kFramesInFlight> m_staging;
    uint32_t m_imageIndex = 0;
    VkImageLayout m_imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    std::atomic<bool> m_swapchainDirty = false;
    bool m_compositorRotates = false;
    bool m_recording = false;
    uint32_t m_target = 0;
    std::array<uint32_t, kMaxColorTargets - 1> m_extraTargets{};
    PassLayout m_passLayout;
    bool m_hasIndependentBlend = false;
    bool m_hasWireframe = false;
    bool m_hasCompute = false;
    bool m_hasStorageFormats = false;
    uint32_t groupSlots(uint32_t group) const;
    bool insideSlots(std::span<const uint32_t> words, bool& tracesRays,
                     uint32_t& uniformSlots) const;
    uint32_t m_computePipeline = 0;
    std::array<uint32_t, kMaxStorageTextureSlots> m_boundStorage{};
    std::array<uint32_t, kMaxStorageTextureSlots> m_boundStorageLevels{};
    TextureHandle m_defaultStorage;
    bool m_hasDepthClamp = false;
    bool m_pipelineMatchesPass = false;
    uint32_t m_pipeline = 0;
    uint32_t m_vertexSlots = 0;
    bool m_hasIndexBuffer = false;
    bool m_passHasDepth = false;
    VkExtent2D m_passExtent{};
    uint32_t m_depthTarget = 0;
    uint32_t m_resolveTarget = 0;
    VkSampleCountFlags m_sampleCounts = VK_SAMPLE_COUNT_1_BIT;
    VkFormat m_depthFormat = VK_FORMAT_UNDEFINED;

    std::array<VkPipelineLayout, kMaxUniformSlots> m_pipelineLayouts{};
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    std::array<VkDescriptorSetLayout, kUniformGroup> m_setLayouts{};
    std::array<VkDescriptorSetLayout, kMaxUniformSlots> m_uniformLayouts{};
    VkCommandPool m_uploadPool = VK_NULL_HANDLE;
    std::mutex m_stagingMutex;
    std::unordered_map<size_t, std::vector<Staging>> m_freeStaging;
    size_t m_freeStagingBytes = 0;
    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundBuffers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundOffsets{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniforms{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniformOffsets{};
    std::array<bool, kMaxUniformSlots> m_uniformDynamic{};
    std::array<size_t, kMaxUniformSlots> m_uniformSizes{};
    size_t m_maxUniformRange = 0;
    uint32_t m_dirty = 0;
    std::array<uint32_t, kMaxUniformSlots> m_dynamicOffsets{};
    std::array<VkDescriptorSet, kMaxUniformSlots> m_uniformSets{};
    uint32_t m_uniformCount = 1;
    SetCache m_textureSets;
    SetCache m_samplerSets;
    uint32_t m_neededSlots = 0;
    uint32_t m_textureCount = 0;
    TextureHandle m_defaultTexture;
    SamplerHandle m_defaultSampler;
    BufferHandle m_defaultBuffer;
    BufferHandle m_defaultUniform;
    HandleTable<Scene> m_scenes;
    uint32_t m_boundScene = 0;
    HandleTable<Texture> m_textures;
    HandleTable<VkSampler> m_samplers;
    HandleTable<Buffer> m_buffers;
    HandleTable<Shader> m_shaders;
    HandleTable<Pipeline> m_pipelines;
};

} // namespace stratus::vulkan
