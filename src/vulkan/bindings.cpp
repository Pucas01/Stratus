#include "device.h"
#include "stratus/log.h"

#include <algorithm>
#include <unordered_map>

namespace stratus::vulkan {
namespace {

constexpr std::array<std::byte, 16> kDefaultBytes{};
constexpr uint32_t kOpaqueWhite = 0xFFFFFFFF;

} // namespace

uint32_t VulkanDevice::groupSlots(uint32_t group) const {
    return group == kTextureGroup ? m_limits.textureSlots : kGroups[group].slots;
}

bool VulkanDevice::insideSlots(std::span<const uint32_t> words, bool& tracesRays,
                               uint32_t& uniformSlots) const {
    constexpr size_t kHeaderWords = 5;
    constexpr uint32_t kOpDecorate = 71;
    constexpr uint32_t kBinding = 33;
    constexpr uint32_t kDescriptorSet = 34;

    std::unordered_map<uint32_t, uint32_t> bindings;
    std::unordered_map<uint32_t, uint32_t> sets;
    for (size_t at = kHeaderWords; at < words.size();) {
        const uint32_t length = words[at] >> 16;
        if (length == 0 || length > words.size() - at) break;
        if ((words[at] & 0xFFFF) == kOpDecorate && length == 4) {
            if (words[at + 2] == kBinding) bindings[words[at + 1]] = words[at + 3];
            if (words[at + 2] == kDescriptorSet) sets[words[at + 1]] = words[at + 3];
        }
        at += length;
    }
    for (const auto& [id, binding] : bindings) {
        const auto set = sets.find(id);
        if (set == sets.end()) continue;
        if (set->second == kUniformGroup && binding < kMaxUniformSlots)
            uniformSlots = std::max(uniformSlots, binding + 1);
        const uint32_t end = set->second == kTextureGroup ? m_limits.textureSlots
                             : set->second == kBufferGroup
                                 ? kMaxBufferSlots + m_limits.storageTextureSlots
                                 : UINT32_MAX;
        if (binding < end) continue;
        if (set->second == kBufferGroup && binding == kAccelerationStructureBinding &&
            m_limits.rayQuery) {
            tracesRays = true;
            continue;
        }
        logging::error("vk", "shader binding (%u, %u) is past the slots this device has", binding,
                       set->second);
        return false;
    }
    return true;
}

bool VulkanDevice::createLayouts() {
    for (uint32_t group = 0; group < kUniformGroup; ++group) {
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t slot = 0; slot < groupSlots(group); ++slot)
            bindings.push_back({slot, kGroups[group].type, 1, kConstantStages, nullptr});
        if (group == kBufferGroup)
            for (uint32_t slot = 0; slot < m_limits.storageTextureSlots; ++slot)
                bindings.push_back({kMaxBufferSlots + slot, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                    VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        if (group == kBufferGroup && m_limits.rayQuery)
            bindings.push_back({kAccelerationStructureBinding,
                                VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
                                VK_SHADER_STAGE_COMPUTE_BIT, nullptr});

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
    std::array<VkDescriptorSetLayout, kBindGroupCount> setLayouts{};
    std::ranges::copy(m_setLayouts, setLayouts.begin());
    std::vector<VkDescriptorSetLayoutBinding> uniforms;
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
        uniforms.push_back({slot, kGroups[kUniformGroup].type, 1, kConstantStages, nullptr});

        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<uint32_t>(uniforms.size());
        info.pBindings = uniforms.data();
        if (!check(vkCreateDescriptorSetLayout(m_device.device, &info, nullptr,
                                               &m_uniformLayouts[slot]),
                   "vkCreateDescriptorSetLayout"))
            return false;

        setLayouts[kUniformGroup] = m_uniformLayouts[slot];
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = kBindGroupCount;
        layoutInfo.pSetLayouts = setLayouts.data();
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &constants;
        if (!check(vkCreatePipelineLayout(m_device.device, &layoutInfo, nullptr,
                                          &m_pipelineLayouts[slot]),
                   "vkCreatePipelineLayout"))
            return false;
    }
    return true;
}

bool VulkanDevice::createDefaultResources() {
    m_defaultTexture = createTexture(
        {.width = 1, .height = 1, .data = std::as_bytes(std::span(&kOpaqueWhite, 1))});
    m_defaultSampler = createSampler({});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});
    if (m_hasCompute) {
        m_defaultStorage = createTexture({.width = 1, .height = 1, .storage = true});
        if (!m_defaultStorage) return false;
    }
    return m_defaultTexture && m_defaultSampler && m_defaultBuffer && m_defaultUniform;
}

void VulkanDevice::setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel) {
    if (slot >= m_limits.storageTextureSlots) return;
    const auto* found = m_textures.find(texture.id);
    if (texture && (!found || mipLevel >= found->storageViews.size())) {
        logging::error("vk", "that texture has no storage level like this");
        texture = {};
    }
    m_boundStorage[slot] = texture.id;
    m_boundStorageLevels[slot] = texture ? mipLevel : 0;
}

void VulkanDevice::writeStorageTextures(VkDescriptorSet set) {
    std::array<VkDescriptorImageInfo, kMaxStorageTextureSlots> images{};
    std::array<VkWriteDescriptorSet, kMaxStorageTextureSlots> writes{};
    for (uint32_t slot = 0; slot < m_limits.storageTextureSlots; ++slot) {
        const auto* found = m_textures.find(m_boundStorage[slot]);
        uint32_t level = m_boundStorageLevels[slot];
        if (!found) {
            found = m_textures.find(m_defaultStorage.id);
            level = 0;
        }
        images[slot] = {VK_NULL_HANDLE, found->storageViews[level], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet& write = writes[slot];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = kMaxBufferSlots + slot;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        write.descriptorCount = 1;
        write.pImageInfo = &images[slot];
    }
    vkUpdateDescriptorSets(m_device.device, m_limits.storageTextureSlots, writes.data(), 0,
                           nullptr);
}

bool VulkanDevice::bindCompute() {
    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    const auto* pipeline = m_pipelines.find(m_computePipeline);
    if (!pipeline) return false;
    const uint32_t uniformSlots = pipeline->uniformSlots;
    for (uint32_t group = 0; group < kBindGroupCount; ++group) {
        const VkDescriptorSet set = allocateSet(
            group == kUniformGroup ? m_uniformLayouts[uniformSlots - 1] : m_setLayouts[group]);
        if (!set) return false;
        writeSet(group, set, true, uniformSlots);
        if (group == kBufferGroup) {
            writeStorageTextures(set);
            if (m_limits.rayQuery) writeAccelerationStructure(set);
        }
        std::array<uint32_t, kMaxUniformSlots> offsets{};
        uint32_t dynamicCount = 0;
        if (group == kUniformGroup) {
            for (uint32_t slot = 0; slot < uniformSlots; ++slot) {
                const auto* found = m_buffers.find(m_boundUniforms[slot]);
                const bool dynamic = found && found->transient;
                offsets[slot] = dynamic ? m_boundUniformOffsets[slot] : 0;
            }
            dynamicCount = uniformSlots;
        }
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE,
                                m_pipelineLayouts[uniformSlots - 1], group, 1, &set, dynamicCount,
                                offsets.data());
    }
    return true;
}

} // namespace stratus::vulkan
