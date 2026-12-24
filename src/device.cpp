#include "stratus/log.h"
#include "stratus/stratus.h"

#if defined(STRATUS_HAS_VULKAN)
#include "vulkan/device.h"
#endif

#if defined(STRATUS_HAS_METAL)
#include "metal/device.h"
#endif

#if defined(STRATUS_HAS_OPENGL)
#include "opengl/device.h"
#endif

namespace stratus {

std::unique_ptr<Device> createDevice(const DeviceDesc& desc) {
    switch (desc.backend) {
        case Backend::Vulkan:
#if defined(STRATUS_HAS_VULKAN)
            return vulkan::VulkanDevice::create(desc);
#else
            logging::error("device", "built without Vulkan");
            return nullptr;
#endif
        case Backend::OpenGL:
        case Backend::OpenGLES:
#if defined(STRATUS_HAS_OPENGL)
            return opengl::OpenGLDevice::create(desc);
#else
            logging::error("device", "built without OpenGL");
            return nullptr;
#endif
        case Backend::Metal:
#if defined(STRATUS_HAS_METAL)
            return metal::MetalDevice::create(desc);
#else
            logging::error("device", "built without Metal");
            return nullptr;
#endif
    }
    return nullptr;
}

} // namespace stratus
