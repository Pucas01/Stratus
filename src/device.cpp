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

#if defined(STRATUS_HAS_D3D12)
#include "d3d12/device.h"
#endif

#if defined(STRATUS_HAS_WEBGPU)
#include "webgpu/device.h"
#endif

namespace stratus {

void CommandList::setStorageTexture(uint32_t, TextureHandle, uint32_t) {
    logging::error("device", "this backend has no storage textures");
}

bool CommandList::buildAccelerationStructure(AccelerationStructureHandle, std::span<const float>,
                                             uint32_t) {
    logging::error("device", "this backend has no ray tracing");
    return false;
}

void CommandList::setAccelerationStructure(AccelerationStructureHandle) {
    logging::error("device", "this backend has no ray tracing");
}

AccelerationStructureHandle Device::createAccelerationStructure(uint32_t, uint32_t) {
    logging::error("device", "this backend has no ray tracing");
    return {};
}

void Device::destroy(AccelerationStructureHandle) {}

bool CommandList::clearTexture(TextureHandle, Color) {
    logging::error("device", "this backend has no storage textures");
    return false;
}

void CommandList::dispatch(uint32_t, uint32_t, uint32_t) {
    logging::error("device", "this backend has no compute shaders");
}

PipelineHandle Device::createComputePipeline(const ComputePipelineDesc&) {
    logging::error("device", "this backend has no compute shaders");
    return {};
}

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
        case Backend::D3D12:
#if defined(STRATUS_HAS_D3D12)
            return d3d12::D3D12Device::create(desc);
#else
            logging::error("device", "built without D3D12");
            return nullptr;
#endif
        case Backend::WebGPU:
#if defined(STRATUS_HAS_WEBGPU)
            return webgpu::WebGPUDevice::create(desc);
#else
            logging::error("device", "built without WebGPU");
            return nullptr;
#endif
    }
    return nullptr;
}

} // namespace stratus
