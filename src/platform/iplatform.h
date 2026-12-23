#pragma once

#include "platform/gl_context.h"
#include "stratus/stratus.h"

#include <vulkan/vulkan.h>

#include <memory>

namespace stratus::platform {

class IPlatform {
public:
    virtual ~IPlatform() = default;

    virtual const char* name() const = 0;

    virtual const char* vulkanSurfaceExtension(WindowSystem system) const = 0;
    virtual VkSurfaceKHR createVulkanSurface(VkInstance instance,
                                             const NativeWindow& window) const = 0;

    virtual std::unique_ptr<IGlContext> createGlContext(const NativeWindow& window, uint32_t width,
                                                        uint32_t height,
                                                        const GlContextDesc& desc) const = 0;
};

} // namespace stratus::platform
