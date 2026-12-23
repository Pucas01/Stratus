#pragma once

#include "platform/iplatform.h"
#include "stratus/rhi.h"

#include <VkBootstrap.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratus::vulkan {

inline constexpr uint32_t kFramesInFlight = 2;
inline constexpr uint32_t kMaxBuffers = 64;
inline constexpr VkShaderStageFlags kConstantStages =
    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

bool check(VkResult result, const char* what);

class VulkanDevice final : public Device, public CommandList {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~VulkanDevice() override;

    BufferHandle createBuffer(const BufferDesc& desc) override;
    ShaderHandle createShader(const ShaderDesc& desc) override;
    PipelineHandle createPipeline(const PipelineDesc& desc) override;
    void destroy(BufferHandle buffer) override;
    void destroy(ShaderHandle shader) override;
    void destroy(PipelineHandle pipeline) override;

    void resize(uint32_t width, uint32_t height) override;
    CommandList* beginFrame() override;
    void endFrame() override;
    void waitIdle() override;
    const char* adapterName() const override { return m_adapterName.c_str(); }

    void beginRenderPass(const Color& clear) override;
    void endRenderPass() override;
    void setPipeline(PipelineHandle pipeline) override;
    void setBuffer(BufferHandle buffer) override;
    void setConstants(std::span<const std::byte> data) override;
    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
              uint32_t firstInstance) override;

private:
    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore imageAcquired = VK_NULL_HANDLE;
    };

    struct Buffer {
        VkBuffer handle = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    struct Shader {
        VkShaderModule module = VK_NULL_HANDLE;
        ShaderStage stage = ShaderStage::Vertex;
        std::string entryPoint;
    };

    VulkanDevice() = default;

    bool init(const DeviceDesc& desc);
    bool createFrames();
    bool createLayouts();
    bool createAllocator();
    bool recreateSwapchain();
    void destroySwapchainViews();
    void transitionImage(VkImageLayout layout);

    std::unique_ptr<platform::IPlatform> m_platform;
    VkExtent2D m_requestedExtent{};
    bool m_vsync = true;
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
    uint32_t m_imageIndex = 0;
    VkImageLayout m_imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool m_swapchainDirty = false;

    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    std::unordered_map<uint32_t, Buffer> m_buffers;
    std::unordered_map<uint32_t, Shader> m_shaders;
    std::unordered_map<uint32_t, VkPipeline> m_pipelines;
    uint32_t m_nextId = 1;
};

} // namespace stratus::vulkan
