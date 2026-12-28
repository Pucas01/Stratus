#pragma once

#include "debug_groups.h"
#include "handle_table.h"
#include "stratus/stratus.h"
#include "texture_format.h"
#include "transient_pool.h"

#include <volk.h>

#include <algorithm>
#include <array>
#include <bit>
#include <mutex>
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

struct GroupInfo {
    VkDescriptorType type;
    uint32_t slots;
};

inline constexpr std::array<GroupInfo, kBindGroupCount> kGroups{{
    {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTextureSlots},
    {VK_DESCRIPTOR_TYPE_SAMPLER, kMaxSamplerSlots},
    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxBufferSlots},
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kMaxUniformSlots},
}};

class VulkanDevice;

class Recorder : public CommandList {
public:
    Recorder(VulkanDevice& owner, bool isFrameList) : m_owner(owner), m_isFrameList(isFrameList) {}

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

    bool createSecondary();
    bool beginSecondary();
    VkCommandBuffer finishSecondary();
    void destroyRecorder();

protected:
    struct Descriptors {
        std::vector<VkDescriptorPool> pools;
        size_t active = 0;
    };

    virtual void emitPushGroup(const char* name);
    virtual void emitPopGroup();
    std::unique_lock<std::recursive_mutex> lockFrame();
    void resetBindings();
    void resetFrameMemory();
    bool flushBindings();
    uint32_t sampledTexture(uint32_t slot, bool compute) const;
    uint32_t boundSampler(uint32_t slot) const;
    VkDescriptorSet cachedSet(uint32_t group);
    VkDescriptorSet allocateSet(VkDescriptorSetLayout layout);
    void writeSet(uint32_t group, VkDescriptorSet set, bool compute = false,
                  uint32_t uniformSlots = 1);
    bool prepareDraw();
    bool isTarget(uint32_t texture) const;
    bool isStorageBound(uint32_t texture) const;
    VkImageView bindDepthStencil(TextureHandle texture, VkExtent2D extent);
    VkImageView bindResolve(TextureHandle texture);

    VulkanDevice& m_owner;
    const bool m_isFrameList;
    bool m_pending = false;
    VkCommandBuffer m_commands = VK_NULL_HANDLE;
    std::array<VkCommandPool, kFramesInFlight> m_pools{};
    std::array<VkCommandBuffer, kFramesInFlight> m_secondaries{};
    std::array<Descriptors, kFramesInFlight> m_descriptors;
    std::array<TransientPool, kFramesInFlight> m_transient;
    DebugGroups m_groups;
    bool m_inPass = false;
    uint32_t m_target = 0;
    std::array<uint32_t, kMaxColorTargets - 1> m_extraTargets{};
    PassLayout m_passLayout;
    uint32_t m_computePipeline = 0;
    std::array<uint32_t, kMaxStorageTextureSlots> m_boundStorage{};
    std::array<uint32_t, kMaxStorageTextureSlots> m_boundStorageLevels{};
    bool m_pipelineMatchesPass = false;
    uint32_t m_pipeline = 0;
    uint32_t m_vertexSlots = 0;
    bool m_hasIndexBuffer = false;
    bool m_passHasDepth = false;
    VkExtent2D m_passExtent{};
    uint32_t m_depthTarget = 0;
    uint32_t m_resolveTarget = 0;
    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundBuffers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundOffsets{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniforms{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniformOffsets{};
    std::array<bool, kMaxUniformSlots> m_uniformDynamic{};
    std::array<size_t, kMaxUniformSlots> m_uniformSizes{};
    uint32_t m_dirty = 0;
    std::array<uint32_t, kMaxUniformSlots> m_dynamicOffsets{};
    std::array<VkDescriptorSet, kMaxUniformSlots> m_uniformSets{};
    uint32_t m_uniformCount = 1;
    SetCache m_textureSets;
    SetCache m_samplerSets;
    uint32_t m_neededSlots = 0;
    uint32_t m_textureCount = 0;
    uint32_t m_boundScene = 0;
};

} // namespace stratus::vulkan
