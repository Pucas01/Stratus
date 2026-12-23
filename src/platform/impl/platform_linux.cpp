#include "platform/impl/platform_linux.h"
#include "platform/impl/vulkan_surface.h"

#if defined(STRATUS_HAS_OPENGL)
#include "platform/impl/egl_context.h"
#endif

struct wl_display;
struct wl_surface;
#include <vulkan/vulkan_wayland.h>

#if __has_include(<X11/Xlib.h>)
#define STRATUS_HAS_XLIB 1
#include <X11/Xlib.h>
#include <vulkan/vulkan_xlib.h>
#endif

#include <cstdint>

namespace stratus::platform::impl {

const char* PlatformLinux::name() const {
    return "linux";
}

const char* PlatformLinux::vulkanSurfaceExtension(WindowSystem system) const {
    switch (system) {
        case WindowSystem::Wayland: return VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME;
#if defined(STRATUS_HAS_XLIB)
        case WindowSystem::Xlib: return VK_KHR_XLIB_SURFACE_EXTENSION_NAME;
#endif
        default: return nullptr;
    }
}

VkSurfaceKHR PlatformLinux::createVulkanSurface(VkInstance instance,
                                                const NativeWindow& window) const {
    switch (window.system) {
        case WindowSystem::Wayland: {
            VkWaylandSurfaceCreateInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
            info.display = static_cast<wl_display*>(window.display);
            info.surface = static_cast<wl_surface*>(window.window);
            return createSurface<PFN_vkCreateWaylandSurfaceKHR>(instance,
                                                                "vkCreateWaylandSurfaceKHR", info);
        }
#if defined(STRATUS_HAS_XLIB)
        case WindowSystem::Xlib: {
            VkXlibSurfaceCreateInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
            info.dpy = static_cast<Display*>(window.display);
            info.window = static_cast<Window>(reinterpret_cast<uintptr_t>(window.window));
            return createSurface<PFN_vkCreateXlibSurfaceKHR>(instance, "vkCreateXlibSurfaceKHR",
                                                             info);
        }
#endif
        default: return VK_NULL_HANDLE;
    }
}

std::unique_ptr<IGlContext>
PlatformLinux::createGlContext([[maybe_unused]] const NativeWindow& window,
                               [[maybe_unused]] uint32_t width, [[maybe_unused]] uint32_t height,
                               [[maybe_unused]] const GlContextDesc& desc) const {
#if defined(STRATUS_HAS_OPENGL)
    return createEglContext(window, width, height, desc);
#else
    return nullptr;
#endif
}

} // namespace stratus::platform::impl
