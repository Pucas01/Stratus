#include "device.h"
#include "platform/platform_factory.h"
#include "stratus/log.h"

#include <algorithm>

namespace stratus::vulkan {

namespace {

std::mutex g_devicesMutex;
uint32_t g_devices = 0;

VKAPI_ATTR VkBool32 VKAPI_CALL logValidation(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data,
                                             void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        logging::error("vk", "%s", data->pMessage);
    else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        logging::warn("vk", "%s", data->pMessage);
    else
        logging::info("vk", "%s", data->pMessage);
    return VK_FALSE;
}

} // namespace

bool check(VkResult result, const char* what) {
    if (result == VK_SUCCESS) return true;
    logging::error("vk", "%s failed (VkResult %d)", what, static_cast<int>(result));
    return false;
}

std::unique_ptr<Device> VulkanDevice::create(const DeviceDesc& desc) {
    std::unique_ptr<VulkanDevice> device(new VulkanDevice());
    if (!device->init(desc)) return nullptr;
    return device;
}

bool VulkanDevice::init(const DeviceDesc& desc) {
    m_gpuTimings = desc.gpuTimings;
    m_headless = desc.window.system == WindowSystem::None;
    m_platform = platform::createPlatform();
    const char* platformExtension =
        m_headless ? nullptr : m_platform->vulkanSurfaceExtension(desc.window.system);
    if (!m_headless && (!platformExtension || !desc.window.window)) {
        logging::error("vk", "%s does not support this window system", m_platform->name());
        return false;
    }
    m_requestedExtent = {desc.width, desc.height};
    m_vsync = desc.vsync;

    if (volkInitialize() != VK_SUCCESS) {
        logging::error("vk", "no Vulkan loader found");
        return false;
    }

    vkb::InstanceBuilder instanceBuilder(vkGetInstanceProcAddr);
    instanceBuilder.set_engine_name("Stratus").require_api_version(1, 3, 0);
    if (m_headless)
        instanceBuilder.set_headless();
    else
        instanceBuilder.enable_extension(VK_KHR_SURFACE_EXTENSION_NAME)
            .enable_extension(platformExtension);
    if (desc.validation) {
        instanceBuilder.request_validation_layers().set_debug_callback(logValidation);
    } else {
        const auto system = vkb::SystemInfo::get_system_info(vkGetInstanceProcAddr);
        if (system && system.value().debug_utils_available)
            instanceBuilder.enable_extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    auto instance = instanceBuilder.build();
    if (!instance) {
        logging::error("vk", "instance: %s", instance.error().message().c_str());
        return false;
    }
    m_instance = instance.value();
    volkLoadInstance(m_instance.instance);

    if (!m_headless) {
        m_window = desc.window;
        m_surface = m_platform->createVulkanSurface(m_instance.instance, desc.window);
        if (!m_surface) return false;
    }

    VkPhysicalDeviceVulkan13Features features13{};
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;

    vkb::PhysicalDeviceSelector selector(m_instance);
    selector.set_minimum_version(1, 3).set_required_features_13(features13);
    if (!m_headless) selector.set_surface(m_surface);
    auto physical = selector.select();
    if (!physical) {
        logging::error("vk", "adapter: %s", physical.error().message().c_str());
        return false;
    }
    VkPhysicalDeviceFeatures optional{};
    optional.largePoints = VK_TRUE;
    physical.value().enable_features_if_present(optional);

    VkPhysicalDeviceFeatures independent{};
    independent.independentBlend = VK_TRUE;
    m_hasIndependentBlend = physical.value().enable_features_if_present(independent);
    VkPhysicalDeviceFeatures storageFormats{};
    storageFormats.shaderStorageImageExtendedFormats = VK_TRUE;
    m_hasStorageFormats = physical.value().enable_features_if_present(storageFormats);
    VkPhysicalDeviceFeatures lines{};
    lines.fillModeNonSolid = VK_TRUE;
    m_hasWireframe = physical.value().enable_features_if_present(lines);
    VkPhysicalDeviceFeatures clamp{};
    clamp.depthClamp = VK_TRUE;
    m_hasDepthClamp = physical.value().enable_features_if_present(clamp);
    VkPhysicalDeviceFeatures bc{};
    bc.textureCompressionBC = VK_TRUE;
    m_hasBc = physical.value().enable_features_if_present(bc);
    VkPhysicalDeviceFeatures astc{};
    astc.textureCompressionASTC_LDR = VK_TRUE;
    m_hasAstc = physical.value().enable_features_if_present(astc);
    VkPhysicalDeviceFeatures anisotropy{};
    anisotropy.samplerAnisotropy = VK_TRUE;
    const VkPhysicalDeviceLimits& limits = physical.value().properties.limits;
    if (physical.value().enable_features_if_present(anisotropy))
        m_maxAnisotropy = limits.maxSamplerAnisotropy;
    m_maxLodBias = limits.maxSamplerLodBias;
    m_sampleCounts = limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts &
                     limits.framebufferStencilSampleCounts;
    m_maxUniformRange = std::min<size_t>(limits.maxUniformBufferRange, kMaxUniformBytes);
    m_limits = {limits.maxImageDimension2D, limits.maxImageDimensionCube,
                limits.maxImageArrayLayers, static_cast<uint32_t>(m_maxUniformRange),
                m_maxAnisotropy};
    m_adapterName = physical.value().name;
    m_hasMemoryBudget =
        physical.value().enable_extension_if_present(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    VkPhysicalDeviceBufferDeviceAddressFeatures addresses{};
    addresses.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    addresses.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR structures{};
    structures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    structures.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR queries{};
    queries.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    queries.rayQuery = VK_TRUE;
    const std::vector<const char*> rayExtensions{VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                                                 VK_KHR_RAY_QUERY_EXTENSION_NAME,
                                                 VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
    const bool rayQuery = physical.value().enable_extensions_if_present(rayExtensions) &&
                          physical.value().enable_extension_features_if_present(addresses) &&
                          physical.value().enable_extension_features_if_present(structures) &&
                          physical.value().enable_extension_features_if_present(queries);
    logging::info("vk", "using %s", m_adapterName.c_str());

    auto device = vkb::DeviceBuilder(physical.value()).build();
    if (!device) {
        logging::error("vk", "device: %s", device.error().message().c_str());
        return false;
    }
    m_device = device.value();
    {
        const std::lock_guard lock(g_devicesMutex);
        if (++g_devices == 1)
            volkLoadDevice(m_device.device);
        else
            volkLoadInstance(m_instance.instance);
    }

    auto graphicsQueue = m_device.get_queue(vkb::QueueType::graphics);
    if (!graphicsQueue) {
        logging::error("vk", "no graphics queue");
        return false;
    }
    m_graphicsQueue = graphicsQueue.value();
    if (!m_headless) {
        auto presentQueue = m_device.get_queue(vkb::QueueType::present);
        if (!presentQueue) {
            logging::error("vk", "no present queue");
            return false;
        }
        m_presentQueue = presentQueue.value();
        m_presentFamily = m_device.get_queue_index(vkb::QueueType::present).value();
    }
    m_graphicsFamily = m_device.get_queue_index(vkb::QueueType::graphics).value();
    m_hasCompute = m_device.queue_families[m_graphicsFamily].queueFlags & VK_QUEUE_COMPUTE_BIT;

    const VkPhysicalDeviceLimits& deviceLimits = m_device.physical_device.properties.limits;
    m_limits.textureSlots = resolveSlots(desc.textureSlots, kMaxTextureSlots,
                                         std::min(deviceLimits.maxPerStageDescriptorSampledImages,
                                                  deviceLimits.maxDescriptorSetSampledImages),
                                         "texture", "vk");
    m_limits.storageTextureSlots =
        m_hasCompute ? resolveSlots(desc.storageTextureSlots, kMaxStorageTextureSlots,
                                    std::min(deviceLimits.maxPerStageDescriptorStorageImages,
                                             deviceLimits.maxDescriptorSetStorageImages),
                                    "storage texture", "vk")
                     : 0;

    m_limits.rayQuery = rayQuery && m_hasCompute;

    chooseDepthFormat();

    return createAllocator() && createLayouts() && createFrames() && createTimers() &&
           createDefaultResources() && (m_headless || recreateSwapchain());
}

void VulkanDevice::chooseDepthFormat() {
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(m_device.physical_device.physical_device,
                                        VK_FORMAT_D24_UNORM_S8_UINT, &properties);
    const bool supported =
        properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    m_depthFormat = supported ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool VulkanDevice::createAllocator() {
    constexpr VkDeviceSize kAllocatorBlockBytes = 32 * 1024 * 1024;
    VmaAllocatorCreateInfo info{};
    info.preferredLargeHeapBlockSize = kAllocatorBlockBytes;
    info.instance = m_instance.instance;
    info.physicalDevice = m_device.physical_device.physical_device;
    info.device = m_device.device;
    info.vulkanApiVersion = VK_API_VERSION_1_3;
    if (m_limits.rayQuery) info.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    VmaVulkanFunctions functions{};
    functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    info.pVulkanFunctions = &functions;
    if (m_hasMemoryBudget) info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    return check(vmaCreateAllocator(&info, &m_allocator), "vmaCreateAllocator");
}

bool VulkanDevice::createFrames() {
    VkCommandPoolCreateInfo uploadInfo{};
    uploadInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    uploadInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    uploadInfo.queueFamilyIndex = m_graphicsFamily;
    if (!check(vkCreateCommandPool(m_device.device, &uploadInfo, nullptr, &m_uploadPool),
               "vkCreateCommandPool"))
        return false;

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
        flushUploads();
        vkDeviceWaitIdle(m_device.device);
        collectUploads();
        for (uint32_t frame = 0; frame < kFramesInFlight; ++frame)
            releaseRetired(frame);
        for (const std::function<void()>& release : m_retiredOutsideFrame)
            release();
        m_readbacks.forEach([this](Readback& readback) {
            vmaDestroyBuffer(m_allocator, readback.buffer, readback.allocation);
        });
        m_pipelines.forEach([this](Pipeline& pipeline) {
            vkDestroyPipeline(m_device.device, pipeline.handle, nullptr);
        });
        m_shaders.forEach([this](Shader& shader) {
            vkDestroyShaderModule(m_device.device, shader.module, nullptr);
        });
        m_buffers.forEach([this](Buffer& buffer) {
            vmaDestroyBuffer(m_allocator, buffer.handle, buffer.allocation);
        });
        m_textures.forEach([this](Texture& texture) {
            vkDestroyImageView(m_device.device, texture.attachmentView, nullptr);
            vkDestroyImageView(m_device.device, texture.view, nullptr);
            for (VkImageView view : texture.storageViews)
                vkDestroyImageView(m_device.device, view, nullptr);
            vmaDestroyImage(m_allocator, texture.image, texture.allocation);
            vmaDestroyImage(m_allocator, texture.resolved, texture.resolvedAllocation);
        });
        m_scenes.forEach([this](Scene& scene) { destroyScene(scene); });
        m_samplers.forEach(
            [this](VkSampler sampler) { vkDestroySampler(m_device.device, sampler, nullptr); });
        for (VkPipelineLayout layout : m_pipelineLayouts)
            vkDestroyPipelineLayout(m_device.device, layout, nullptr);
        for (VkDescriptorSetLayout layout : m_uniformLayouts)
            vkDestroyDescriptorSetLayout(m_device.device, layout, nullptr);
        for (VkDescriptorSetLayout layout : m_setLayouts)
            vkDestroyDescriptorSetLayout(m_device.device, layout, nullptr);
        for (VkQueryPool pool : m_queryPools)
            vkDestroyQueryPool(m_device.device, pool, nullptr);
        vkDestroyCommandPool(m_device.device, m_uploadPool, nullptr);
        for (VkFence fence : m_idleFences)
            vkDestroyFence(m_device.device, fence, nullptr);
        for (const auto& [size, free] : m_freeStaging)
            for (const Staging& staging : free)
                vmaDestroyBuffer(m_allocator, staging.buffer, staging.allocation);
        if (m_allocator) vmaDestroyAllocator(m_allocator);
        for (const std::unique_ptr<Recorder>& worker : m_workers)
            worker->destroyRecorder();
        destroyRecorder();
        for (Frame& frame : m_frames) {
            vkDestroySemaphore(m_device.device, frame.imageAcquired, nullptr);
            vkDestroyFence(m_device.device, frame.fence, nullptr);
            vkDestroyCommandPool(m_device.device, frame.pool, nullptr);
        }
        destroySwapchainViews();
        if (!m_headless) vkb::destroy_swapchain(m_swapchain);
        vkb::destroy_device(m_device);
        const std::lock_guard lock(g_devicesMutex);
        --g_devices;
    }
    if (m_surface) vkb::destroy_surface(m_instance, m_surface);
    if (m_instance.instance) vkb::destroy_instance(m_instance);
}

void VulkanDevice::markLost() {
    if (!m_lost.exchange(true)) logging::error("vk", "the device is lost");
}

VkResult VulkanDevice::watch(VkResult result) {
    if (result == VK_ERROR_DEVICE_LOST) markLost();
    return result;
}

bool VulkanDevice::isLost() const {
    return m_lost;
}

void VulkanDevice::waitIdle() {
    const std::lock_guard lock(m_mutex);
    flushUploads();
    {
        const std::lock_guard queue(m_queueMutex);
        watch(vkDeviceWaitIdle(m_device.device));
    }
    collectUploads();
    for (uint32_t frame = 0; frame < kFramesInFlight; ++frame)
        if (!m_recording || frame != m_frameIndex) releaseRetired(frame);
    for (const std::function<void()>& release : m_retiredOutsideFrame)
        release();
    m_retiredOutsideFrame.clear();
}

void VulkanDevice::retire(std::function<void()> release) {
    std::vector<std::function<void()>>& list =
        m_recording ? m_retired[m_frameIndex] : m_retiredOutsideFrame;
    list.push_back(std::move(release));
    m_dirty = kAllGroups;
}

void VulkanDevice::releaseRetired(uint32_t frame) {
    for (const std::function<void()>& release : m_retired[frame])
        release();
    m_retired[frame].clear();
}

} // namespace stratus::vulkan
