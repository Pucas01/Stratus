#pragma once

#include <vulkan/vulkan.h>

#include <cstdio>

namespace stratus::platform::impl {

template <typename CreateFunction, typename CreateInfo>
VkSurfaceKHR createSurface(VkInstance instance, const char* name, const CreateInfo& info) {
    auto function = reinterpret_cast<CreateFunction>(vkGetInstanceProcAddr(instance, name));
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!function || function(instance, &info, nullptr, &surface) != VK_SUCCESS) {
        std::fprintf(stderr, "[stratus] %s failed\n", name);
        return VK_NULL_HANDLE;
    }
    return surface;
}

} // namespace stratus::platform::impl
