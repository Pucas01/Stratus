#include <windows.h>

#include "platform/impl/platform_windows.h"
#include "platform/impl/vulkan_surface.h"
#include "stratus/log.h"

#if defined(STRATUS_HAS_OPENGL)
#include "platform/impl/wgl_context.h"
#endif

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

std::unique_ptr<IGlContext>
PlatformWindows::createGlContext([[maybe_unused]] const NativeWindow& window, uint32_t, uint32_t,
                                 [[maybe_unused]] const GlContextDesc& desc) const {
#if defined(STRATUS_HAS_OPENGL)
    if (window.system != WindowSystem::Win32 && window.system != WindowSystem::None) return nullptr;
    if (desc.es) {
        logging::error("platform", "OpenGL ES is not supported on Windows");
        return nullptr;
    }
    return createWglContext(window, desc);
#else
    return nullptr;
#endif
}

} // namespace stratus::platform::impl
