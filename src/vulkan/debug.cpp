#include "texture_format.h"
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
        if (const Buffer* buffer = m_buffers.find(handle.id))
            setName(VK_OBJECT_TYPE_BUFFER, buffer->handle, desc.name);
    }
    return handle;
}

TextureHandle VulkanDevice::createTexture(const TextureDesc& desc) {
    const TextureHandle handle = makeTexture(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        if (const Texture* texture = m_textures.find(handle.id)) {
            setName(VK_OBJECT_TYPE_IMAGE, texture->image, desc.name);
            setName(VK_OBJECT_TYPE_IMAGE_VIEW, texture->view, desc.name);
        }
    }
    return handle;
}

PipelineHandle VulkanDevice::createPipeline(const PipelineDesc& desc) {
    const PipelineHandle handle = makePipeline(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        if (const Pipeline* pipeline = m_pipelines.find(handle.id))
            setName(VK_OBJECT_TYPE_PIPELINE, pipeline->handle, desc.name);
    }
    return handle;
}

PipelineHandle VulkanDevice::createComputePipeline(const ComputePipelineDesc& desc) {
    const PipelineHandle handle = makeComputePipeline(desc);
    if (handle && desc.name) {
        const std::lock_guard lock(m_mutex);
        if (const Pipeline* pipeline = m_pipelines.find(handle.id))
            setName(VK_OBJECT_TYPE_PIPELINE, pipeline->handle, desc.name);
    }
    return handle;
}

void VulkanDevice::writeTimestamp(std::optional<uint32_t> query) {
    if (query && m_queryPools[m_frameIndex])
        vkCmdWriteTimestamp2(m_frames[m_frameIndex].commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             m_queryPools[m_frameIndex], *query);
}

bool VulkanDevice::createTimers() {
    if (!m_gpuTimings) return true;
    uint32_t count = 0;
    VkPhysicalDevice physical = m_device.physical_device.physical_device;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    const uint32_t bits = families[m_graphicsFamily].timestampValidBits;
    const float period = m_device.physical_device.properties.limits.timestampPeriod;
    if (bits == 0 || period <= 0.0f) {
        logging::info("vk", "this adapter cannot time the GPU");
        return true;
    }
    m_millisecondsPerTick = static_cast<double>(period) / 1e6;
    m_timestampMask = bits >= 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = kTimerQueries;
    for (VkQueryPool& pool : m_queryPools)
        if (!check(vkCreateQueryPool(m_device.device, &info, nullptr, &pool), "vkCreateQueryPool"))
            return false;
    return true;
}

void VulkanDevice::beginTiming() {
    VkQueryPool pool = m_queryPools[m_frameIndex];
    if (!pool) return;
    TimerSpans& spans = m_spans[m_frameIndex];
    std::vector<uint64_t> ticks(spans.queries());
    if (!ticks.empty() &&
        vkGetQueryPoolResults(m_device.device, pool, 0, spans.queries(),
                              ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        for (uint64_t& tick : ticks)
            tick &= m_timestampMask;
        m_timings = spans.read(ticks, m_millisecondsPerTick);
    }
    spans.reset();
    vkCmdResetQueryPool(m_frames[m_frameIndex].commands, pool, 0, kTimerQueries);
    writeTimestamp(spans.open("frame"));
}

void VulkanDevice::emitPushGroup(const char* name) {
    writeTimestamp(m_spans[m_frameIndex].open(name));
    if (!vkCmdBeginDebugUtilsLabelEXT) return;
    VkDebugUtilsLabelEXT label{};
    label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    label.pLabelName = name;
    vkCmdBeginDebugUtilsLabelEXT(m_frames[m_frameIndex].commands, &label);
}

void VulkanDevice::emitPopGroup() {
    writeTimestamp(m_spans[m_frameIndex].close());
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

MemoryStats VulkanDevice::memoryStats() {
    const std::lock_guard lock(m_mutex);
    MemoryStats stats;
    m_buffers.forEach([&](const Buffer& buffer) { stats.bufferBytes += buffer.size; });
    m_textures.forEach([&](const Texture& texture) {
        stats.textureBytes +=
            textureDataBytes(texture.shape, texture.shape.levels) * texture.shape.samples;
    });
    if (m_allocator) {
        const VkPhysicalDeviceMemoryProperties* memory = nullptr;
        vmaGetMemoryProperties(m_allocator, &memory);
        std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
        vmaGetHeapBudgets(m_allocator, budgets.data());
        for (uint32_t heap = 0; heap < memory->memoryHeapCount; ++heap) {
            if (!(memory->memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            stats.usedBytes += budgets[heap].usage;
            stats.budgetBytes += budgets[heap].budget;
        }
    }
    return stats;
}

std::vector<GpuTiming> VulkanDevice::timings() {
    const std::lock_guard lock(m_mutex);
    return m_timings;
}

} // namespace stratus::vulkan
