#include "platform/impl/platform_android.h"
#include "platform/impl/vulkan_surface.h"

#include <vulkan/vulkan_android.h>

namespace stratus::platform::impl {

const char* PlatformAndroid::name() const {
    return "android";
}

const char* PlatformAndroid::vulkanSurfaceExtension(WindowSystem system) const {
    return system == WindowSystem::Android ? VK_KHR_ANDROID_SURFACE_EXTENSION_NAME : nullptr;
}

VkSurfaceKHR PlatformAndroid::createVulkanSurface(VkInstance instance,
                                                  const NativeWindow& window) const {
    if (window.system != WindowSystem::Android) return VK_NULL_HANDLE;
    VkAndroidSurfaceCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
    info.window = static_cast<ANativeWindow*>(window.window);
    return createSurface<PFN_vkCreateAndroidSurfaceKHR>(instance, "vkCreateAndroidSurfaceKHR",
                                                        info);
}

} // namespace stratus::platform::impl
