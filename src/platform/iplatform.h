#pragma once

#include "stratus/rhi.h"

#include <vulkan/vulkan.h>

namespace stratus::platform {

class IPlatform {
public:
    virtual ~IPlatform() = default;

    virtual const char* name() const = 0;

    virtual const char* vulkanSurfaceExtension(WindowSystem system) const = 0;
    virtual VkSurfaceKHR createVulkanSurface(VkInstance instance,
                                             const NativeWindow& window) const = 0;
};

} // namespace stratus::platform
