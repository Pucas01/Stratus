#pragma once

#include "stratus/log.h"

#include <vulkan/vulkan.h>

namespace stratus::platform::impl {

template <typename CreateFunction, typename CreateInfo>
VkSurfaceKHR createSurface(VkInstance instance, const char* name, const CreateInfo& info) {
    auto function = reinterpret_cast<CreateFunction>(vkGetInstanceProcAddr(instance, name));
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!function || function(instance, &info, nullptr, &surface) != VK_SUCCESS) {
        logging::error("platform", "%s failed", name);
        return VK_NULL_HANDLE;
    }
    return surface;
}

} // namespace stratus::platform::impl
