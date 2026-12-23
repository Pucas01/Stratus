#include "device.h"

#include <cstdio>

namespace stratus::vulkan {
namespace {

constexpr uint32_t kBytesPerPixel = 4;

void transition(VkCommandBuffer commands, VkImage image, uint32_t layers, VkImageLayout from,
                VkImageLayout to) {
    const bool toTransfer = to == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = toTransfer ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = toTransfer ? VK_ACCESS_2_NONE : VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = toTransfer ? VK_PIPELINE_STAGE_2_COPY_BIT
                                      : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    barrier.dstAccessMask =
        toTransfer ? VK_ACCESS_2_TRANSFER_WRITE_BIT : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

} // namespace

bool VulkanDevice::uploadTexture(VkImage image, VkBuffer staging, const TextureDesc& desc) {
    VkCommandBufferAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocateInfo.commandPool = m_uploadPool;
    allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocateInfo.commandBufferCount = 1;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    if (!check(vkAllocateCommandBuffers(m_device.device, &allocateInfo, &commands),
               "vkAllocateCommandBuffers"))
        return false;

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool ok = check(vkBeginCommandBuffer(commands, &beginInfo), "vkBeginCommandBuffer");
    if (ok) {
        transition(commands, image, desc.layers, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, desc.layers};
        region.imageExtent = {desc.width, desc.height, 1};
        vkCmdCopyBufferToImage(commands, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &region);

        transition(commands, image, desc.layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        VkCommandBufferSubmitInfo commandInfo{};
        commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        commandInfo.commandBuffer = commands;
        VkSubmitInfo2 submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &commandInfo;
        ok = check(vkEndCommandBuffer(commands), "vkEndCommandBuffer") &&
             check(vkQueueSubmit2(m_graphicsQueue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit2") &&
             check(vkQueueWaitIdle(m_graphicsQueue), "vkQueueWaitIdle");
    }
    vkFreeCommandBuffers(m_device.device, m_uploadPool, 1, &commands);
    return ok;
}

TextureHandle VulkanDevice::createTexture(const TextureDesc& desc) {
    const bool array = desc.type == TextureType::Texture2DArray;
    const size_t expected =
        static_cast<size_t>(desc.width) * desc.height * desc.layers * kBytesPerPixel;
    if (expected == 0 || desc.data.size() != expected || (!array && desc.layers != 1)) {
        std::fprintf(stderr, "[stratus] texture size, layers and data do not match\n");
        return {};
    }

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    imageInfo.extent = {desc.width, desc.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = desc.layers;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    VmaAllocationCreateInfo imageAllocation{};
    imageAllocation.usage = VMA_MEMORY_USAGE_AUTO;

    Texture texture;
    if (!check(vmaCreateImage(m_allocator, &imageInfo, &imageAllocation, &texture.image,
                              &texture.allocation, nullptr),
               "vmaCreateImage"))
        return {};

    VkBufferCreateInfo stagingInfo{};
    stagingInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    stagingInfo.size = expected;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    VmaAllocationCreateInfo stagingAllocationInfo{};
    stagingAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    stagingAllocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = VK_NULL_HANDLE;
    bool ok = check(vmaCreateBuffer(m_allocator, &stagingInfo, &stagingAllocationInfo, &staging,
                                    &stagingAllocation, nullptr),
                    "vmaCreateBuffer") &&
              check(vmaCopyMemoryToAllocation(m_allocator, desc.data.data(), stagingAllocation, 0,
                                              expected),
                    "vmaCopyMemoryToAllocation") &&
              uploadTexture(texture.image, staging, desc);
    vmaDestroyBuffer(m_allocator, staging, stagingAllocation);

    if (ok) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = texture.image;
        viewInfo.viewType = array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = imageInfo.format;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, desc.layers};
        ok = check(vkCreateImageView(m_device.device, &viewInfo, nullptr, &texture.view),
                   "vkCreateImageView");
    }
    if (!ok) {
        vmaDestroyImage(m_allocator, texture.image, texture.allocation);
        return {};
    }

    const uint32_t id = m_nextId++;
    m_textures.emplace(id, texture);
    return {id};
}

SamplerHandle VulkanDevice::createSampler(const SamplerDesc& desc) {
    const VkFilter filter = desc.filter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    const VkSamplerAddressMode address = desc.address == AddressMode::Repeat
                                             ? VK_SAMPLER_ADDRESS_MODE_REPEAT
                                             : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = filter;
    info.minFilter = filter;
    info.addressModeU = address;
    info.addressModeV = address;
    info.addressModeW = address;

    VkSampler sampler = VK_NULL_HANDLE;
    if (!check(vkCreateSampler(m_device.device, &info, nullptr, &sampler), "vkCreateSampler"))
        return {};

    const uint32_t id = m_nextId++;
    m_samplers.emplace(id, sampler);
    return {id};
}

void VulkanDevice::destroy(TextureHandle texture) {
    auto found = m_textures.find(texture.id);
    if (found == m_textures.end()) return;
    vkDeviceWaitIdle(m_device.device);
    vkDestroyImageView(m_device.device, found->second.view, nullptr);
    vmaDestroyImage(m_allocator, found->second.image, found->second.allocation);
    m_textures.erase(found);
}

void VulkanDevice::destroy(SamplerHandle sampler) {
    auto found = m_samplers.find(sampler.id);
    if (found == m_samplers.end()) return;
    vkDeviceWaitIdle(m_device.device);
    vkDestroySampler(m_device.device, found->second, nullptr);
    m_samplers.erase(found);
}

} // namespace stratus::vulkan
