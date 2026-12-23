#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "platform/impl/platform_windows.h"
#include "platform/impl/vulkan_surface.h"

#include <vulkan/vulkan_win32.h>

namespace stratus::platform::impl {

const char* PlatformWindows::name() const {
    return "windows";
}

const char* PlatformWindows::vulkanSurfaceExtension(WindowSystem system) const {
    return system == WindowSystem::Win32 ? VK_KHR_WIN32_SURFACE_EXTENSION_NAME : nullptr;
}

VkSurfaceKHR PlatformWindows::createVulkanSurface(VkInstance instance,
                                                  const NativeWindow& window) const {
    if (window.system != WindowSystem::Win32) return VK_NULL_HANDLE;
    VkWin32SurfaceCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
    info.hinstance = static_cast<HINSTANCE>(window.display);
    info.hwnd = static_cast<HWND>(window.window);
    return createSurface<PFN_vkCreateWin32SurfaceKHR>(instance, "vkCreateWin32SurfaceKHR", info);
}

} // namespace stratus::platform::impl
