#include "device.h"
#include "stratus/log.h"

namespace stratus::vulkan {

void VulkanDevice::resize(uint32_t width, uint32_t height) {
    const std::lock_guard lock(m_mutex);
    if (m_headless) return;
    m_requestedExtent = {width, height};
    m_swapchainDirty = true;
}

void VulkanDevice::setVsync(bool vsync) {
    const std::lock_guard lock(m_mutex);
    if (m_headless || m_vsync == vsync) return;
    m_vsync = vsync;
    m_swapchainDirty = true;
}

bool VulkanDevice::setWindow(const NativeWindow& window) {
    const std::lock_guard lock(m_mutex);
    if (m_headless) return false;
    if (m_recording) {
        logging::error("vk", "the window cannot be replaced during a frame");
        return false;
    }
    releaseSurface();
    m_window = window;
    m_surfaceLost = false;
    return !window.window || createSurface();
}

bool VulkanDevice::createSurface() {
    m_surface = m_platform->createVulkanSurface(m_instance.instance, m_window);
    if (!m_surface) return false;

    VkBool32 presentable = VK_FALSE;
    if (!check(vkGetPhysicalDeviceSurfaceSupportKHR(m_device.physical_device.physical_device,
                                                    m_presentFamily, m_surface, &presentable),
               "vkGetPhysicalDeviceSurfaceSupportKHR") ||
        !presentable) {
        logging::error("vk", "the adapter cannot present to the new window");
        releaseSurface();
        return false;
    }
    m_swapchainDirty = true;
    return true;
}

void VulkanDevice::releaseSurface() {
    if (!m_surface) return;
    {
        const std::lock_guard queue(m_queueMutex);
        vkDeviceWaitIdle(m_device.device);
    }
    destroySwapchainViews();
    vkb::destroy_swapchain(m_swapchain);
    m_swapchain = {};
    vkb::destroy_surface(m_instance, m_surface);
    m_surface = VK_NULL_HANDLE;
}

void VulkanDevice::destroySwapchainViews() {
    for (VkImageView view : m_imageViews)
        vkDestroyImageView(m_device.device, view, nullptr);
    for (VkSemaphore semaphore : m_renderFinished)
        vkDestroySemaphore(m_device.device, semaphore, nullptr);
    m_imageViews.clear();
    m_renderFinished.clear();
    m_images.clear();
}

bool VulkanDevice::recreateSwapchain() {
    VkSurfaceCapabilitiesKHR capabilities{};
    const VkResult queried = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
        m_device.physical_device.physical_device, m_surface, &capabilities);
    if (queried == VK_ERROR_SURFACE_LOST_KHR) {
        m_surfaceLost = true;
        return false;
    }
    if (!check(queried, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")) return false;

    const VkExtent2D extent = m_requestedExtent;
    if (extent.width == 0 || extent.height == 0 || capabilities.maxImageExtent.width == 0 ||
        capabilities.maxImageExtent.height == 0) {
        m_swapchainDirty = true;
        return true;
    }

    {
        const std::lock_guard queue(m_queueMutex);
        vkDeviceWaitIdle(m_device.device);
    }

    vkb::SwapchainBuilder builder(m_device, m_surface);
    const bool identity = capabilities.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    if (identity) builder.set_pre_transform_flags(VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);

    auto swapchain =
        builder.set_desired_extent(extent.width, extent.height)
            .add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT)
            .set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
            .set_desired_present_mode(m_vsync ? VK_PRESENT_MODE_FIFO_KHR
                                              : VK_PRESENT_MODE_IMMEDIATE_KHR)
            .add_fallback_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
            .set_old_swapchain(m_swapchain)
            .build();
    if (!swapchain) {
        logging::error("vk", "swapchain: %s", swapchain.error().message().c_str());
        return false;
    }

    destroySwapchainViews();
    vkb::destroy_swapchain(m_swapchain);
    m_swapchain = swapchain.value();
    m_images = m_swapchain.get_images().value();
    m_imageViews = m_swapchain.get_image_views().value();

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    m_renderFinished.resize(m_images.size(), VK_NULL_HANDLE);
    for (VkSemaphore& semaphore : m_renderFinished) {
        if (!check(vkCreateSemaphore(m_device.device, &semaphoreInfo, nullptr, &semaphore),
                   "vkCreateSemaphore"))
            return false;
    }

    m_compositorRotates =
        identity && capabilities.currentTransform != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    m_swapchainDirty = false;
    return true;
}

} // namespace stratus::vulkan
