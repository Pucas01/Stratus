#include "vulkan/device.h"

namespace stratus::vulkan {

template <typename Handle>
void VulkanDevice::setName(VkObjectType type, Handle object, const char* name) {
    if (!vkSetDebugUtilsObjectNameEXT || !object) return;
    VkDebugUtilsObjectNameInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = type;
    info.objectHandle = reinterpret_cast<uint64_t>(object);
    info.pObjectName = name;
    vkSetDebugUtilsObjectNameEXT(m_device.device, &info);
}

BufferHandle VulkanDevice::createBuffer(const BufferDesc& desc) {
    const BufferHandle handle = makeBuffer(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        setName(VK_OBJECT_TYPE_BUFFER, m_buffers.at(handle.id).handle, desc.name);
    }
    return handle;
}

TextureHandle VulkanDevice::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        const Texture& texture = m_textures.at(handle.id);
        setName(VK_OBJECT_TYPE_IMAGE, texture.image, desc.name);
        setName(VK_OBJECT_TYPE_IMAGE_VIEW, texture.view, desc.name);
    }
    return handle;
}

PipelineHandle VulkanDevice::createPipeline(const PipelineDesc& desc) {
    const PipelineHandle handle = makePipeline(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        setName(VK_OBJECT_TYPE_PIPELINE, m_pipelines.at(handle.id).handle, desc.name);
    }
    return handle;
}

void VulkanDevice::emitPushGroup(const char* name) {
    if (!vkCmdBeginDebugUtilsLabelEXT) return;
    VkDebugUtilsLabelEXT label{};
    label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    label.pLabelName = name;
    vkCmdBeginDebugUtilsLabelEXT(m_frames[m_frameIndex].commands, &label);
}

void VulkanDevice::emitPopGroup() {
    if (vkCmdEndDebugUtilsLabelEXT) vkCmdEndDebugUtilsLabelEXT(m_frames[m_frameIndex].commands);
}

void VulkanDevice::pushGroup(const char* name) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || !name) return;
    m_groups.open(m_inPass);
    emitPushGroup(name);
}

void VulkanDevice::popGroup() {
    const std::lock_guard lock(m_mutex);
    if (m_recording && m_groups.close(m_inPass, "vk")) emitPopGroup();
}

} // namespace stratus::vulkan
