#include "device.h"
#include "stratus/log.h"

#include <algorithm>

namespace stratus::vulkan {
namespace {

struct GroupInfo {
    VkDescriptorType type;
    uint32_t slots;
};

constexpr std::array<GroupInfo, kBindGroupCount> kGroups{{
    {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTextureSlots},
    {VK_DESCRIPTOR_TYPE_SAMPLER, kMaxSamplerSlots},
    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxBufferSlots},
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxUniformSlots},
}};

constexpr std::array<std::byte, 16> kDefaultBytes{};
constexpr uint32_t kOpaqueWhite = 0xFFFFFFFF;

} // namespace

bool VulkanDevice::createLayouts() {
    for (uint32_t group = 0; group < kBindGroupCount; ++group) {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t slot = 0; slot < kGroups[group].slots; ++slot)
            bindings.push_back({slot, kGroups[group].type, 1, kConstantStages, nullptr});

        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        if (!check(
                vkCreateDescriptorSetLayout(m_device.device, &info, nullptr, &m_setLayouts[group]),
                "vkCreateDescriptorSetLayout"))
            return false;
    }

    const VkPushConstantRange constants{kConstantStages, 0, kMaxConstantBytes};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = kBindGroupCount;
    layoutInfo.pSetLayouts = m_setLayouts.data();
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &constants;
    return check(vkCreatePipelineLayout(m_device.device, &layoutInfo, nullptr, &m_pipelineLayout),
                 "vkCreatePipelineLayout");
}

bool VulkanDevice::createDefaultResources() {
    m_defaultTexture = createTexture(
        {.width = 1, .height = 1, .data = std::as_bytes(std::span(&kOpaqueWhite, 1))});
    m_defaultSampler = createSampler({});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});
    return m_defaultTexture && m_defaultSampler && m_defaultBuffer && m_defaultUniform;
}

void VulkanDevice::resetBindings() {
    m_boundTextures.fill(0);
    m_boundSamplers.fill(0);
    m_boundBuffers.fill(0);
    m_boundOffsets.fill(0);
    m_boundUniforms.fill(0);
    m_boundUniformOffsets.fill(0);
    m_dirtyGroups.fill(true);

    Frame& frame = m_frames[m_frameIndex];
    for (VkDescriptorPool pool : frame.descriptorPools)
        vkResetDescriptorPool(m_device.device, pool, 0);
    frame.activePool = 0;
}

void VulkanDevice::setTexture(uint32_t slot, TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxTextureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    m_dirtyGroups[kTextureGroup] = true;
}

void VulkanDevice::setSampler(uint32_t slot, SamplerHandle sampler) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    m_dirtyGroups[kSamplerGroup] = true;
}

void VulkanDevice::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxBufferSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("vk", "storage buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundBuffers[slot] == buffer.id && m_boundOffsets[slot] == offset) return;
    m_boundBuffers[slot] = buffer.id;
    m_boundOffsets[slot] = offset;
    m_dirtyGroups[kBufferGroup] = true;
}

void VulkanDevice::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxUniformSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("vk", "uniform buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundUniforms[slot] == buffer.id && m_boundUniformOffsets[slot] == offset) return;
    m_boundUniforms[slot] = buffer.id;
    m_boundUniformOffsets[slot] = offset;
    m_dirtyGroups[kUniformGroup] = true;
}

VkDescriptorSet VulkanDevice::allocateSet(VkDescriptorSetLayout layout) {
    Frame& frame = m_frames[m_frameIndex];
    while (true) {
        const bool fresh = frame.activePool == frame.descriptorPools.size();
        if (fresh) {
            std::array<VkDescriptorPoolSize, kBindGroupCount> sizes{};
            for (uint32_t group = 0; group < kBindGroupCount; ++group)
                sizes[group] = {kGroups[group].type, kGroups[group].slots * kSetsPerPool};

            VkDescriptorPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            info.maxSets = kSetsPerPool;
            info.poolSizeCount = kBindGroupCount;
            info.pPoolSizes = sizes.data();
            VkDescriptorPool pool = VK_NULL_HANDLE;
            if (!check(vkCreateDescriptorPool(m_device.device, &info, nullptr, &pool),
                       "vkCreateDescriptorPool"))
                return VK_NULL_HANDLE;
            frame.descriptorPools.push_back(pool);
        }

        VkDescriptorSetAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        info.descriptorPool = frame.descriptorPools[frame.activePool];
        info.descriptorSetCount = 1;
        info.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        const VkResult result = vkAllocateDescriptorSets(m_device.device, &info, &set);
        if (result == VK_SUCCESS) return set;
        if (fresh ||
            (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL)) {
            check(result, "vkAllocateDescriptorSets");
            return VK_NULL_HANDLE;
        }
        ++frame.activePool;
    }
}

void VulkanDevice::writeSet(uint32_t group, VkDescriptorSet set) {
    std::array<VkDescriptorImageInfo, std::max(kMaxTextureSlots, kMaxSamplerSlots)> images{};
    std::array<VkDescriptorBufferInfo, std::max(kMaxBufferSlots, kMaxUniformSlots)> buffers{};
    const uint32_t slots = kGroups[group].slots;

    for (uint32_t slot = 0; slot < slots; ++slot) {
        if (group == kTextureGroup) {
            auto found = m_textures.find(m_boundTextures[slot]);
            if (found == m_textures.end() || isTarget(m_boundTextures[slot]) ||
                m_boundTextures[slot] == m_depthTarget)
                found = m_textures.find(m_defaultTexture.id);
            images[slot] = {VK_NULL_HANDLE, found->second.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        } else if (group == kSamplerGroup) {
            auto found = m_samplers.find(m_boundSamplers[slot]);
            if (found == m_samplers.end()) found = m_samplers.find(m_defaultSampler.id);
            images[slot] = {found->second, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        } else if (group == kUniformGroup) {
            auto found = m_buffers.find(m_boundUniforms[slot]);
            VkDeviceSize offset = m_boundUniformOffsets[slot];
            if (found == m_buffers.end() || found->second.usage != BufferUsage::Uniform) {
                found = m_buffers.find(m_defaultUniform.id);
                offset = 0;
            }
            buffers[slot] = {
                found->second.handle, offset,
                std::min<VkDeviceSize>(found->second.size - offset, m_maxUniformRange)};
        } else {
            auto found = m_buffers.find(m_boundBuffers[slot]);
            VkDeviceSize offset = m_boundOffsets[slot];
            if (found == m_buffers.end() || found->second.usage != BufferUsage::Storage) {
                found = m_buffers.find(m_defaultBuffer.id);
                offset = 0;
            }
            buffers[slot] = {found->second.handle, offset, VK_WHOLE_SIZE};
        }
    }

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.descriptorType = kGroups[group].type;
    write.descriptorCount = 1;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        write.dstBinding = slot;
        const bool buffer = group == kBufferGroup || group == kUniformGroup;
        write.pImageInfo = buffer ? nullptr : &images[slot];
        write.pBufferInfo = buffer ? &buffers[slot] : nullptr;
        vkUpdateDescriptorSets(m_device.device, 1, &write, 0, nullptr);
    }
}

bool VulkanDevice::flushBindings() {
    for (uint32_t group = 0; group < kBindGroupCount; ++group) {
        if (!m_dirtyGroups[group]) continue;
        const VkDescriptorSet set = allocateSet(m_setLayouts[group]);
        if (!set) return false;
        writeSet(group, set);
        vkCmdBindDescriptorSets(m_frames[m_frameIndex].commands, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_pipelineLayout, group, 1, &set, 0, nullptr);
        m_dirtyGroups[group] = false;
    }
    return true;
}

} // namespace stratus::vulkan
