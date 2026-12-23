#include "vulkan/device.h"
#include "stratus/rhi.h"

namespace stratus {

std::unique_ptr<Device> createDevice(const DeviceDesc& desc) {
    switch (desc.backend) {
        case Backend::Vulkan: return vulkan::VulkanDevice::create(desc);
    }
    return nullptr;
}

} // namespace stratus
