#include "vulkan/device.h"
#include "stratus/log.h"
#include "stratus/stratus.h"

#if defined(STRATUS_HAS_OPENGL)
#include "opengl/device.h"
#endif

namespace stratus {

std::unique_ptr<Device> createDevice(const DeviceDesc& desc) {
    switch (desc.backend) {
        case Backend::Vulkan: return vulkan::VulkanDevice::create(desc);
        case Backend::OpenGL:
        case Backend::OpenGLES:
#if defined(STRATUS_HAS_OPENGL)
            return opengl::OpenGLDevice::create(desc);
#else
            logging::error("device", "built without OpenGL");
            return nullptr;
#endif
    }
    return nullptr;
}

} // namespace stratus
