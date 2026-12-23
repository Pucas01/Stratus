#pragma once

#include "platform/iplatform.h"

namespace stratus::platform::impl {

class PlatformWindows final : public IPlatform {
public:
    const char* name() const override;

    const char* vulkanSurfaceExtension(WindowSystem system) const override;
    VkSurfaceKHR createVulkanSurface(VkInstance instance,
                                     const NativeWindow& window) const override;

    std::unique_ptr<IGlContext> createGlContext(const NativeWindow& window, uint32_t width,
                                                uint32_t height,
                                                const GlContextDesc& desc) const override;
};

} // namespace stratus::platform::impl
