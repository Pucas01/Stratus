#include "device.h"
#include "stratus/log.h"

#include <algorithm>
#include <unordered_map>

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
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kMaxUniformSlots},
}};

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

void VulkanDevice::resetBindings() {
    m_boundTextures.fill(0);
    m_boundScene = 0;
    m_boundSamplers.fill(0);
    m_boundStorage.fill(0);
    m_boundStorageLevels.fill(0);
    m_boundBuffers.fill(0);
    m_boundOffsets.fill(0);
    m_boundUniforms.fill(0);
    m_boundUniformOffsets.fill(0);
    m_uniformDynamic.fill(false);
    m_dirty = kAllGroups;
    m_textureCount = 0;
    m_dynamicOffsets.fill(0);
    m_uniformSets.fill(VK_NULL_HANDLE);
    m_textureSets.clear();
    m_samplerSets.clear();

    Frame& frame = m_frames[m_frameIndex];
    for (VkDescriptorPool pool : frame.descriptorPools)
        vkResetDescriptorPool(m_device.device, pool, 0);
    frame.activePool = 0;
}

void VulkanDevice::setTexture(uint32_t slot, TextureHandle texture) {
    if (slot >= m_limits.textureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    m_textureCount = std::max(m_textureCount, slot + 1);
    m_dirty |= 1u << kTextureGroup;
}

void VulkanDevice::setSampler(uint32_t slot, SamplerHandle sampler) {
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    m_dirty |= 1u << kSamplerGroup;
}

void VulkanDevice::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxBufferSlots) return;
    const auto* found = m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("vk", "storage buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundBuffers[slot] == buffer.id && m_boundOffsets[slot] == offset) return;
    m_boundBuffers[slot] = buffer.id;
    m_boundOffsets[slot] = offset;
    m_dirty |= 1u << kBufferGroup;
}

void VulkanDevice::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxUniformSlots) return;
    if (m_boundUniforms[slot] == buffer.id && m_uniformDynamic[slot] &&
        offset % kUniformOffsetAlignment == 0 && offset < m_uniformSizes[slot]) {
        if (m_boundUniformOffsets[slot] == offset) return;
        m_dirty |= kRebindUniforms;
        m_boundUniformOffsets[slot] = offset;
        return;
    }
    const auto* found = m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("vk", "uniform buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundUniforms[slot] == buffer.id && m_boundUniformOffsets[slot] == offset) return;
    const bool dynamic = found && found->transient;
    m_dirty |=
        m_boundUniforms[slot] == buffer.id && dynamic ? kRebindUniforms : 1u << kUniformGroup;
    m_boundUniforms[slot] = buffer.id;
    m_boundUniformOffsets[slot] = offset;
    m_uniformDynamic[slot] = dynamic;
    m_uniformSizes[slot] = found ? found->size : 0;
}

VkDescriptorSet VulkanDevice::allocateSet(VkDescriptorSetLayout layout) {
    Frame& frame = m_frames[m_frameIndex];
    while (true) {
        const bool fresh = frame.activePool == frame.descriptorPools.size();
        if (fresh) {
            std::array<VkDescriptorPoolSize, kBindGroupCount + 2> sizes{};
            for (uint32_t group = 0; group < kBindGroupCount; ++group)
                sizes[group] = {kGroups[group].type, groupSlots(group) * kSetsPerPool};
            sizes[kBindGroupCount] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                      std::max(m_limits.storageTextureSlots, 1u) * kSetsPerPool};

            sizes[kBindGroupCount + 1] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                          kSetsPerPool};

            VkDescriptorPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            info.maxSets = kSetsPerPool;
            info.poolSizeCount = static_cast<uint32_t>(sizes.size()) - (m_limits.rayQuery ? 0 : 1);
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

void VulkanDevice::writeSet(uint32_t group, VkDescriptorSet set, bool compute,
                            uint32_t uniformSlots) {
    std::array<VkDescriptorImageInfo, std::max(kMaxTextureSlots, kMaxSamplerSlots)> images{};
    std::array<VkDescriptorBufferInfo, std::max(kMaxBufferSlots, kMaxUniformSlots)> buffers{};
    const uint32_t slots = group == kUniformGroup ? uniformSlots : groupSlots(group);

    for (uint32_t slot = 0; slot < slots; ++slot) {
        if (group == kTextureGroup) {
            const auto* found = m_textures.find(sampledTexture(slot, compute));
            images[slot] = {VK_NULL_HANDLE, found->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        } else if (group == kSamplerGroup) {
            const auto* found = m_samplers.find(boundSampler(slot));
            images[slot] = {*found, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        } else if (group == kUniformGroup) {
            const auto* found = m_buffers.find(m_boundUniforms[slot]);
            VkDeviceSize offset = m_boundUniformOffsets[slot];
            if (!found || found->usage != BufferUsage::Uniform) {
                found = m_buffers.find(m_defaultUniform.id);
                offset = 0;
            }
            if (found->transient) offset = 0;
            buffers[slot] = {found->handle, offset,
                             std::min<VkDeviceSize>(found->size - offset, m_maxUniformRange)};
        } else {
            const auto* found = m_buffers.find(m_boundBuffers[slot]);
            VkDeviceSize offset = m_boundOffsets[slot];
            if (!found || found->usage != BufferUsage::Storage) {
                found = m_buffers.find(m_defaultBuffer.id);
                offset = 0;
            }
            buffers[slot] = {found->handle, offset, VK_WHOLE_SIZE};
        }
    }

    std::array<VkWriteDescriptorSet,
               std::max({kMaxTextureSlots, kMaxSamplerSlots, kMaxBufferSlots, kMaxUniformSlots})>
        writes{};
    const bool buffer = group == kBufferGroup || group == kUniformGroup;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        VkWriteDescriptorSet& write = writes[slot];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = slot;
        write.descriptorType = kGroups[group].type;
        write.descriptorCount = 1;
        write.pImageInfo = buffer ? nullptr : &images[slot];
        write.pBufferInfo = buffer ? &buffers[slot] : nullptr;
    }
    vkUpdateDescriptorSets(m_device.device, slots, writes.data(), 0, nullptr);
}

uint32_t VulkanDevice::sampledTexture(uint32_t slot, bool compute) const {
    const uint32_t id = m_boundTextures[slot];
    const auto* found = m_textures.find(id);
    if (!found || isTarget(id) || id == m_depthTarget || found->shape.samples != 1 ||
        (compute && isStorageBound(id)))
        return m_defaultTexture.id;
    return id;
}

uint32_t VulkanDevice::boundSampler(uint32_t slot) const {
    const uint32_t id = m_boundSamplers[slot];
    return m_samplers.find(id) ? id : m_defaultSampler.id;
}

VkDescriptorSet VulkanDevice::cachedSet(uint32_t group) {
    BindingKey key{};
    const uint32_t slots = group == kTextureGroup ? m_textureCount : kMaxSamplerSlots;
    for (uint32_t slot = 0; slot < slots; ++slot)
        key[slot] = group == kTextureGroup ? sampledTexture(slot, false) : boundSampler(slot);
    SetCache& cache = group == kTextureGroup ? m_textureSets : m_samplerSets;
    const auto found = cache.find(key);
    if (found != cache.end()) return found->second;
    const VkDescriptorSet set = allocateSet(m_setLayouts[group]);
    if (!set) return VK_NULL_HANDLE;
    writeSet(group, set);
    cache.emplace(key, set);
    return set;
}

bool VulkanDevice::flushBindings() {
    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    uint32_t pending = m_dirty;
    if (pending & kRebindUniforms) pending |= 1u << kUniformGroup;
    for (pending &= kAllGroups; pending; pending &= pending - 1) {
        const auto group = static_cast<uint32_t>(std::countr_zero(pending));
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkPipelineLayout layout = m_pipelineLayouts.back();
        uint32_t dynamicCount = 0;
        if (group == kTextureGroup || group == kSamplerGroup) {
            set = cachedSet(group);
            if (!set) return false;
        } else if (group == kBufferGroup) {
            set = allocateSet(m_setLayouts[group]);
            if (!set) return false;
            writeSet(group, set);
        } else {
            if (m_dirty & (1u << group)) m_uniformSets.fill(VK_NULL_HANDLE);
            VkDescriptorSet& cached = m_uniformSets[m_uniformCount - 1];
            if (!cached) {
                const VkDescriptorSet fresh = allocateSet(m_uniformLayouts[m_uniformCount - 1]);
                if (!fresh) return false;
                writeSet(group, fresh, false, m_uniformCount);
                cached = fresh;
            }
            set = cached;
            for (uint32_t slot = 0; slot < m_uniformCount; ++slot)
                m_dynamicOffsets[slot] = m_uniformDynamic[slot] ? m_boundUniformOffsets[slot] : 0;
            dynamicCount = m_uniformCount;
            layout = m_pipelineLayouts[m_uniformCount - 1];
        }
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, group, 1, &set,
                                dynamicCount, m_dynamicOffsets.data());
        m_dirty &= ~(1u << group);
        if (group == kUniformGroup) m_dirty &= ~kRebindUniforms;
    }
    return true;
}

bool VulkanDevice::isStorageBound(uint32_t texture) const {
    return texture != 0 && std::ranges::find(m_boundStorage, texture) != m_boundStorage.end();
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
