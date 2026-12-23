#include "device.h"
#include "platform/platform_factory.h"

#include <cstdio>

namespace stratus::vulkan {

bool check(VkResult result, const char* what) {
    if (result == VK_SUCCESS) return true;
    std::fprintf(stderr, "[stratus] %s failed (VkResult %d)\n", what, static_cast<int>(result));
    return false;
}

std::unique_ptr<Device> VulkanDevice::create(const DeviceDesc& desc) {
    std::unique_ptr<VulkanDevice> device(new VulkanDevice());
    if (!device->init(desc)) return nullptr;
    return device;
}

bool VulkanDevice::init(const DeviceDesc& desc) {
    m_platform = platform::createPlatform();
    const char* platformExtension = m_platform->vulkanSurfaceExtension(desc.window.system);
    if (!platformExtension || !desc.window.window) {
        std::fprintf(stderr, "[stratus] %s does not support this window system\n",
                     m_platform->name());
        return false;
    }
    m_requestedExtent = {desc.width, desc.height};
    m_vsync = desc.vsync;

    vkb::InstanceBuilder instanceBuilder;
    instanceBuilder.set_engine_name("Stratus")
        .require_api_version(1, 3, 0)
        .enable_extension(VK_KHR_SURFACE_EXTENSION_NAME)
        .enable_extension(platformExtension);
    if (desc.validation) instanceBuilder.request_validation_layers().use_default_debug_messenger();

    auto instance = instanceBuilder.build();
    if (!instance) {
        std::fprintf(stderr, "[stratus] instance: %s\n", instance.error().message().c_str());
        return false;
    }
    m_instance = instance.value();

    m_surface = m_platform->createVulkanSurface(m_instance.instance, desc.window);
    if (!m_surface) return false;

    VkPhysicalDeviceVulkan13Features features13{};
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;

    auto physical = vkb::PhysicalDeviceSelector(m_instance)
                        .set_surface(m_surface)
                        .set_minimum_version(1, 3)
                        .set_required_features_13(features13)
                        .select();
    if (!physical) {
        std::fprintf(stderr, "[stratus] adapter: %s\n", physical.error().message().c_str());
        return false;
    }
    m_adapterName = physical.value().name;

    auto device = vkb::DeviceBuilder(physical.value()).build();
    if (!device) {
        std::fprintf(stderr, "[stratus] device: %s\n", device.error().message().c_str());
        return false;
    }
    m_device = device.value();

    auto graphicsQueue = m_device.get_queue(vkb::QueueType::graphics);
    auto presentQueue = m_device.get_queue(vkb::QueueType::present);
    if (!graphicsQueue || !presentQueue) {
        std::fprintf(stderr, "[stratus] no graphics or present queue\n");
        return false;
    }
    m_graphicsQueue = graphicsQueue.value();
    m_presentQueue = presentQueue.value();
    m_graphicsFamily = m_device.get_queue_index(vkb::QueueType::graphics).value();

    return createAllocator() && createLayouts() && createFrames() && recreateSwapchain();
}

bool VulkanDevice::createAllocator() {
    VmaAllocatorCreateInfo info{};
    info.instance = m_instance.instance;
    info.physicalDevice = m_device.physical_device.physical_device;
    info.device = m_device.device;
    info.vulkanApiVersion = VK_API_VERSION_1_3;
    return check(vmaCreateAllocator(&info, &m_allocator), "vmaCreateAllocator");
}

bool VulkanDevice::createLayouts() {
    const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                               kConstantStages, nullptr};
    VkDescriptorSetLayoutCreateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setInfo.bindingCount = 1;
    setInfo.pBindings = &binding;
    if (!check(vkCreateDescriptorSetLayout(m_device.device, &setInfo, nullptr, &m_setLayout),
               "vkCreateDescriptorSetLayout"))
        return false;

    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxBuffers};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = kMaxBuffers;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &size;
    if (!check(vkCreateDescriptorPool(m_device.device, &poolInfo, nullptr, &m_descriptorPool),
               "vkCreateDescriptorPool"))
        return false;

    const VkPushConstantRange constants{kConstantStages, 0, kMaxConstantBytes};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &m_setLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &constants;
    return check(vkCreatePipelineLayout(m_device.device, &layoutInfo, nullptr, &m_pipelineLayout),
                 "vkCreatePipelineLayout");
}

bool VulkanDevice::createFrames() {
    for (Frame& frame : m_frames) {
        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = m_graphicsFamily;
        if (!check(vkCreateCommandPool(m_device.device, &poolInfo, nullptr, &frame.pool),
                   "vkCreateCommandPool"))
            return false;

        VkCommandBufferAllocateInfo allocateInfo{};
        allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocateInfo.commandPool = frame.pool;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        if (!check(vkAllocateCommandBuffers(m_device.device, &allocateInfo, &frame.commands),
                   "vkAllocateCommandBuffers"))
            return false;

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (!check(vkCreateFence(m_device.device, &fenceInfo, nullptr, &frame.fence),
                   "vkCreateFence"))
            return false;

        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (!check(
                vkCreateSemaphore(m_device.device, &semaphoreInfo, nullptr, &frame.imageAcquired),
                "vkCreateSemaphore"))
            return false;
    }
    return true;
}

VulkanDevice::~VulkanDevice() {
    if (m_device.device) {
        vkDeviceWaitIdle(m_device.device);
        for (auto& [id, pipeline] : m_pipelines)
            vkDestroyPipeline(m_device.device, pipeline, nullptr);
        for (auto& [id, shader] : m_shaders)
            vkDestroyShaderModule(m_device.device, shader.module, nullptr);
        for (auto& [id, buffer] : m_buffers)
            vmaDestroyBuffer(m_allocator, buffer.handle, buffer.allocation);
        vkDestroyPipelineLayout(m_device.device, m_pipelineLayout, nullptr);
        vkDestroyDescriptorPool(m_device.device, m_descriptorPool, nullptr);
        vkDestroyDescriptorSetLayout(m_device.device, m_setLayout, nullptr);
        if (m_allocator) vmaDestroyAllocator(m_allocator);
        for (Frame& frame : m_frames) {
            vkDestroySemaphore(m_device.device, frame.imageAcquired, nullptr);
            vkDestroyFence(m_device.device, frame.fence, nullptr);
            vkDestroyCommandPool(m_device.device, frame.pool, nullptr);
        }
        destroySwapchainViews();
        vkb::destroy_swapchain(m_swapchain);
        vkb::destroy_device(m_device);
    }
    if (m_surface) vkb::destroy_surface(m_instance, m_surface);
    if (m_instance.instance) vkb::destroy_instance(m_instance);
}

void VulkanDevice::waitIdle() {
    vkDeviceWaitIdle(m_device.device);
}

} // namespace stratus::vulkan
