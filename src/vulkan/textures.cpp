#include "device.h"
#include "stratus/log.h"

#include <cstring>

namespace stratus::vulkan {
namespace {

constexpr uint32_t kBytesPerPixel = 4;

void transition(VkCommandBuffer commands, VkImage image, uint32_t layers, VkImageLayout from,
                VkImageLayout to, VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspects, 0, 1, 0, layers};

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

void unpackDepth24(std::span<std::byte> pixels) {
    constexpr uint32_t kDepthMask = 0x00FFFFFF;
    for (size_t i = 0; i < pixels.size(); i += sizeof(uint32_t)) {
        uint32_t packed = 0;
        std::memcpy(&packed, &pixels[i], sizeof(packed));
        const float depth =
            static_cast<float>(packed & kDepthMask) / static_cast<float>(kDepthMask);
        std::memcpy(&pixels[i], &depth, sizeof(depth));
    }
}

} // namespace

bool VulkanDevice::submitOnce(const std::function<void(VkCommandBuffer)>& record) {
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
        record(commands);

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

bool VulkanDevice::uploadTexture(VkImage image, VkBuffer staging, const TextureDesc& desc) {
    return submitOnce([&](VkCommandBuffer commands) {
        transition(commands, image, desc.layers, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, desc.layers};
        region.imageExtent = {desc.width, desc.height, 1};
        vkCmdCopyBufferToImage(commands, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &region);

        transition(commands, image, desc.layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
}

bool VulkanDevice::readTexture(TextureHandle texture, std::span<std::byte> pixels) {
    const auto found = m_textures.find(texture.id);
    if (m_recording || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("vk", "only render targets can be read, outside a frame");
        return false;
    }
    const VkExtent2D extent = found->second.extent;
    const size_t expected = static_cast<size_t>(extent.width) * extent.height * kBytesPerPixel;
    if (pixels.size() != expected) {
        logging::error("vk", "readback buffer size does not match the texture");
        return false;
    }

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = expected;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;

    VkBuffer readback = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    if (!check(vmaCreateBuffer(m_allocator, &bufferInfo, &allocationInfo, &readback, &allocation,
                               nullptr),
               "vmaCreateBuffer"))
        return false;

    const VkImage image = found->second.image;
    const bool depth = found->second.depth;
    const VkImageAspectFlags aspects =
        depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    bool ok = submitOnce([&](VkCommandBuffer commands) {
                  transition(commands, image, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspects);

                  VkBufferImageCopy region{};
                  region.imageSubresource.aspectMask =
                      depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
                  region.imageSubresource.layerCount = 1;
                  region.imageExtent = {extent.width, extent.height, 1};
                  vkCmdCopyImageToBuffer(commands, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         readback, 1, &region);

                  transition(commands, image, 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, aspects);
              }) &&
              check(vmaCopyAllocationToMemory(m_allocator, allocation, 0, pixels.data(), expected),
                    "vmaCopyAllocationToMemory");
    if (ok && depth && m_depthFormat == VK_FORMAT_D24_UNORM_S8_UINT) unpackDepth24(pixels);
    vmaDestroyBuffer(m_allocator, readback, allocation);
    return ok;
}

TextureHandle VulkanDevice::createDepthTexture(const TextureDesc& desc) {
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = m_depthFormat;
    imageInfo.extent = {desc.width, desc.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VmaAllocationCreateInfo imageAllocation{};
    imageAllocation.usage = VMA_MEMORY_USAGE_AUTO;

    Texture texture;
    texture.extent = {desc.width, desc.height};
    texture.renderTarget = true;
    texture.depth = true;
    if (!check(vmaCreateImage(m_allocator, &imageInfo, &imageAllocation, &texture.image,
                              &texture.allocation, nullptr),
               "vmaCreateImage"))
        return {};

    constexpr VkImageAspectFlags kAspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = texture.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = m_depthFormat;
    viewInfo.subresourceRange = {kAspects, 0, 1, 0, 1};

    VkImageViewCreateInfo sampleInfo = viewInfo;
    sampleInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;

    const bool ok =
        check(vkCreateImageView(m_device.device, &viewInfo, nullptr, &texture.attachmentView),
              "vkCreateImageView") &&
        check(vkCreateImageView(m_device.device, &sampleInfo, nullptr, &texture.view),
              "vkCreateImageView") &&
        submitOnce([&](VkCommandBuffer commands) {
            transition(commands, texture.image, 1, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kAspects);
        });
    if (!ok) {
        vkDestroyImageView(m_device.device, texture.attachmentView, nullptr);
        vkDestroyImageView(m_device.device, texture.view, nullptr);
        vmaDestroyImage(m_allocator, texture.image, texture.allocation);
        return {};
    }

    const uint32_t id = m_nextId++;
    m_textures.emplace(id, texture);
    return {id};
}

TextureHandle VulkanDevice::createTexture(const TextureDesc& desc) {
    const bool array = desc.type == TextureType::Texture2DArray;
    const size_t expected =
        static_cast<size_t>(desc.width) * desc.height * desc.layers * kBytesPerPixel;
    const bool depth = desc.format == TextureFormat::DepthStencil;
    if (depth && (!desc.renderTarget || !desc.data.empty() || array || desc.layers != 1)) {
        logging::error("vk", "a depth texture is a 2D render target without data");
        return {};
    }
    if (depth) return createDepthTexture(desc);
    const bool empty = desc.renderTarget && desc.data.empty();
    if (expected == 0 || (!empty && desc.data.size() != expected) || (!array && desc.layers != 1) ||
        (desc.renderTarget && array)) {
        logging::error("vk", "texture size, layers and data do not match");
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
    if (desc.renderTarget)
        imageInfo.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VmaAllocationCreateInfo imageAllocation{};
    imageAllocation.usage = VMA_MEMORY_USAGE_AUTO;

    Texture texture;
    texture.extent = {desc.width, desc.height};
    texture.renderTarget = desc.renderTarget;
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

    const std::vector<std::byte> zeros(empty ? expected : 0);
    const std::span<const std::byte> source = empty ? std::span(zeros) : desc.data;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = VK_NULL_HANDLE;
    bool ok =
        check(vmaCreateBuffer(m_allocator, &stagingInfo, &stagingAllocationInfo, &staging,
                              &stagingAllocation, nullptr),
              "vmaCreateBuffer") &&
        check(vmaCopyMemoryToAllocation(m_allocator, source.data(), stagingAllocation, 0, expected),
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
    vkDestroyImageView(m_device.device, found->second.attachmentView, nullptr);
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
