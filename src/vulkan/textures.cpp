#include "device.h"
#include "stratus/log.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace stratus::vulkan {

namespace {

VkImageMemoryBarrier2 imageBarrier(VkImage image, uint32_t layers, VkImageLayout from,
                                   VkImageLayout to, VkImageAspectFlags aspects,
                                   uint32_t baseLevel = 0, uint32_t levels = 1) {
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
    barrier.subresourceRange = {aspects, baseLevel, levels, 0, layers};
    return barrier;
}

VkImageMemoryBarrier2 blitBarrier(VkImage image, VkImageLayout from, VkImageLayout to,
                                  VkImageAspectFlags aspects) {
    constexpr VkPipelineStageFlags2 kUsers =
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    constexpr VkAccessFlags2 kWrites =
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    const bool before = from == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageMemoryBarrier2 barrier = imageBarrier(image, 1, from, to, aspects);
    barrier.srcStageMask = before ? kUsers : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    barrier.srcAccessMask = before ? kWrites
                            : from == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                ? VK_ACCESS_2_TRANSFER_WRITE_BIT
                                : VK_ACCESS_2_NONE;
    barrier.dstStageMask = before ? VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT : kUsers;
    barrier.dstAccessMask = !before ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                            : to == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                ? VK_ACCESS_2_TRANSFER_READ_BIT
                                : VK_ACCESS_2_TRANSFER_WRITE_BIT;
    return barrier;
}

void pipelineBarriers(VkCommandBuffer commands, std::span<const VkImageMemoryBarrier2> barriers) {
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
    dependency.pImageMemoryBarriers = barriers.data();
    vkCmdPipelineBarrier2(commands, &dependency);
}

} // namespace

void transition(VkCommandBuffer commands, VkImage image, uint32_t layers, VkImageLayout from,
                VkImageLayout to, VkImageAspectFlags aspects, uint32_t baseLevel, uint32_t levels) {
    const VkImageMemoryBarrier2 barrier =
        imageBarrier(image, layers, from, to, aspects, baseLevel, levels);
    pipelineBarriers(commands, {&barrier, 1});
}

namespace {

void generateLevels(VkCommandBuffer commands, VkImage image, const TextureShape& shape) {
    for (uint32_t level = 1; level < shape.levels; ++level) {
        transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, level - 1);

        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, shape.layers};
        blit.srcOffsets[1] = {static_cast<int32_t>(mipSize(shape.width, level - 1)),
                              static_cast<int32_t>(mipSize(shape.height, level - 1)), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, shape.layers};
        blit.dstOffsets[1] = {static_cast<int32_t>(mipSize(shape.width, level)),
                              static_cast<int32_t>(mipSize(shape.height, level)), 1};
        vkCmdBlitImage(commands, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

        transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, level - 1);
    }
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

VkFormat textureFormat(TextureFormat format) {
    switch (format) {
        case TextureFormat::RGBA8: return VK_FORMAT_R8G8B8A8_UNORM;
        case TextureFormat::RGBA8Srgb: return VK_FORMAT_R8G8B8A8_SRGB;
        case TextureFormat::R8: return VK_FORMAT_R8_UNORM;
        case TextureFormat::RG8: return VK_FORMAT_R8G8_UNORM;
        case TextureFormat::RGB565: return VK_FORMAT_R5G6B5_UNORM_PACK16;
        case TextureFormat::R16F: return VK_FORMAT_R16_SFLOAT;
        case TextureFormat::RG16F: return VK_FORMAT_R16G16_SFLOAT;
        case TextureFormat::RGBA16F: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case TextureFormat::R32F: return VK_FORMAT_R32_SFLOAT;
        case TextureFormat::BC1: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case TextureFormat::BC1Srgb: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
        case TextureFormat::BC2: return VK_FORMAT_BC2_UNORM_BLOCK;
        case TextureFormat::BC2Srgb: return VK_FORMAT_BC2_SRGB_BLOCK;
        case TextureFormat::BC3: return VK_FORMAT_BC3_UNORM_BLOCK;
        case TextureFormat::BC3Srgb: return VK_FORMAT_BC3_SRGB_BLOCK;
        case TextureFormat::BC7: return VK_FORMAT_BC7_UNORM_BLOCK;
        case TextureFormat::BC7Srgb: return VK_FORMAT_BC7_SRGB_BLOCK;
        case TextureFormat::ASTC4x4: return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
        case TextureFormat::ASTC4x4Srgb: return VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
        case TextureFormat::Depth32F: return VK_FORMAT_D32_SFLOAT;
        case TextureFormat::R32Uint: return VK_FORMAT_R32_UINT;
        case TextureFormat::RG32F: return VK_FORMAT_R32G32_SFLOAT;
        case TextureFormat::RGBA32F: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case TextureFormat::R16Snorm: return VK_FORMAT_R16_SNORM;
        case TextureFormat::DepthStencil: return VK_FORMAT_UNDEFINED;
    }
    return VK_FORMAT_UNDEFINED;
}

VkComponentSwizzle componentSwizzle(Swizzle swizzle) {
    switch (swizzle) {
        case Swizzle::Identity: return VK_COMPONENT_SWIZZLE_IDENTITY;
        case Swizzle::Zero: return VK_COMPONENT_SWIZZLE_ZERO;
        case Swizzle::One: return VK_COMPONENT_SWIZZLE_ONE;
        case Swizzle::Red: return VK_COMPONENT_SWIZZLE_R;
        case Swizzle::Green: return VK_COMPONENT_SWIZZLE_G;
        case Swizzle::Blue: return VK_COMPONENT_SWIZZLE_B;
        case Swizzle::Alpha: return VK_COMPONENT_SWIZZLE_A;
    }
    return VK_COMPONENT_SWIZZLE_IDENTITY;
}

VkImageAspectFlags depthAspects(VkFormat format) {
    if (format == VK_FORMAT_D32_SFLOAT) return VK_IMAGE_ASPECT_DEPTH_BIT;
    return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
}

VkFormat VulkanDevice::depthFormatFor(TextureFormat format) const {
    return format == TextureFormat::DepthStencil ? m_depthFormat : textureFormat(format);
}

void VulkanDevice::collectUploads() {
    const std::lock_guard upload(m_uploadMutex);
    std::erase_if(m_uploads, [this](Upload& entry) {
        if (watch(vkGetFenceStatus(m_device.device, entry.fence)) == VK_NOT_READY) return false;
        vkFreeCommandBuffers(m_device.device, m_uploadPool, 1, &entry.commands);
        if (entry.release) entry.release();
        m_idleFences.push_back(entry.fence);
        return true;
    });
}

bool VulkanDevice::submitOnce(const std::function<void(VkCommandBuffer)>& record,
                              std::function<void()> release, bool wait, size_t stagedBytes) {
    constexpr size_t kMaxPendingBytes = 64 * 1024 * 1024;
    constexpr size_t kMaxPendingReleases = 512;
    const std::lock_guard upload(m_uploadMutex);
    if (!m_pendingUploads) {
        VkCommandBufferAllocateInfo allocateInfo{};
        allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocateInfo.commandPool = m_uploadPool;
        allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocateInfo.commandBufferCount = 1;
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (!check(vkAllocateCommandBuffers(m_device.device, &allocateInfo, &m_pendingUploads),
                   "vkAllocateCommandBuffers") ||
            !check(vkBeginCommandBuffer(m_pendingUploads, &beginInfo), "vkBeginCommandBuffer")) {
            if (m_pendingUploads)
                vkFreeCommandBuffers(m_device.device, m_uploadPool, 1, &m_pendingUploads);
            m_pendingUploads = VK_NULL_HANDLE;
            if (release) release();
            return false;
        }
    }
    record(m_pendingUploads);
    if (release) m_pendingReleases.push_back(std::move(release));
    m_pendingBytes += stagedBytes;
    if (!wait && m_pendingBytes < kMaxPendingBytes &&
        m_pendingReleases.size() < kMaxPendingReleases)
        return true;
    return submitPending(wait);
}

bool VulkanDevice::flushUploads(bool wait) {
    const std::lock_guard upload(m_uploadMutex);
    return submitPending(wait);
}

bool VulkanDevice::submitPending(bool wait) {
    if (!m_pendingUploads) return true;
    Upload entry;
    entry.commands = std::exchange(m_pendingUploads, VK_NULL_HANDLE);
    entry.release = [releases = std::exchange(m_pendingReleases, {})] {
        for (const std::function<void()>& release : releases)
            release();
    };
    m_pendingBytes = 0;
    const auto discard = [&] {
        vkFreeCommandBuffers(m_device.device, m_uploadPool, 1, &entry.commands);
        if (entry.fence) m_idleFences.push_back(entry.fence);
        entry.release();
        return false;
    };

    if (!m_idleFences.empty()) {
        entry.fence = m_idleFences.back();
        m_idleFences.pop_back();
        if (!check(vkResetFences(m_device.device, 1, &entry.fence), "vkResetFences"))
            return discard();
    } else {
        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (!check(vkCreateFence(m_device.device, &fenceInfo, nullptr, &entry.fence),
                   "vkCreateFence"))
            return discard();
    }

    if (!check(vkEndCommandBuffer(entry.commands), "vkEndCommandBuffer")) return discard();

    VkCommandBufferSubmitInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    commandInfo.commandBuffer = entry.commands;
    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;
    {
        const std::lock_guard queue(m_queueMutex);
        if (!check(watch(vkQueueSubmit2(m_graphicsQueue, 1, &submit, entry.fence)),
                   "vkQueueSubmit2"))
            return discard();
    }
    const bool ok =
        !wait ||
        check(watch(vkWaitForFences(m_device.device, 1, &entry.fence, VK_TRUE, UINT64_MAX)),
              "vkWaitForFences");
    m_uploads.push_back(std::move(entry));
    return ok;
}

VulkanDevice::Staging VulkanDevice::acquireStaging(size_t size) {
    constexpr size_t kSmallestStaging = 4096;
    Staging staging;
    staging.size = std::bit_ceil(std::max(size, kSmallestStaging));
    {
        const std::lock_guard lock(m_stagingMutex);
        std::vector<Staging>& free = m_freeStaging[staging.size];
        if (!free.empty()) {
            staging = free.back();
            free.pop_back();
            m_freeStagingBytes -= staging.size;
            return staging;
        }
    }

    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = staging.size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                           VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo allocated{};
    if (!check(vmaCreateBuffer(m_allocator, &info, &allocationInfo, &staging.buffer,
                               &staging.allocation, &allocated),
               "vmaCreateBuffer"))
        return {};
    staging.mapped = static_cast<std::byte*>(allocated.pMappedData);
    return staging;
}

void VulkanDevice::releaseStaging(const Staging& staging) {
    constexpr size_t kMaxFreeStagingBytes = 32 * 1024 * 1024;
    {
        const std::lock_guard lock(m_stagingMutex);
        if (m_freeStagingBytes + staging.size <= kMaxFreeStagingBytes) {
            m_freeStaging[staging.size].push_back(staging);
            m_freeStagingBytes += staging.size;
            return;
        }
    }
    vmaDestroyBuffer(m_allocator, staging.buffer, staging.allocation);
}

bool VulkanDevice::uploadTexture(VkImage image, const Staging& staging, size_t stagedBytes,
                                 const TextureShape& shape, bool generate) {
    const auto record = [&](VkCommandBuffer commands) {
        transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                   shape.levels);

        std::vector<VkBufferImageCopy> regions(generate ? 1 : shape.levels);
        VkDeviceSize offset = 0;
        for (uint32_t level = 0; level < regions.size(); ++level) {
            regions[level].bufferOffset = offset;
            regions[level].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, shape.layers};
            regions[level].imageExtent = {mipSize(shape.width, level), mipSize(shape.height, level),
                                          1};
            offset += levelBytes(shape, level);
        }
        vkCmdCopyBufferToImage(commands, staging.buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(regions.size()), regions.data());
        if (generate) generateLevels(commands, image, shape);

        transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                   shape.levels);
    };
    return submitOnce(
        record,
        [this, staging] { releaseStaging(staging); }, false, stagedBytes);
}

bool VulkanDevice::clearTexture(TextureHandle texture, Color value) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found || found->storageViews.empty()) {
        logging::error("vk", "a storage texture is cleared inside a frame, outside a pass");
        return false;
    }

    const TextureShape& shape = found->shape;
    VkClearColorValue color{};
    if (shape.format == TextureFormat::R32Uint)
        color.uint32[0] = clearWord(value.r);
    else
        color = {{value.r, value.g, value.b, value.a}};

    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    const VkImage image = found->image;
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, shape.levels, 0,
                                        shape.layers};
    transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, shape.levels);
    vkCmdClearColorImage(commands, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
    transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0,
               shape.levels);
    return true;
}

bool VulkanDevice::supportsFormat(TextureFormat format) const {
    if (isDepth(format)) return true;
    if (isAstc(format) && !m_hasAstc) return false;
    if (isCompressed(format) && !isAstc(format) && !m_hasBc) return false;
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(m_device.physical_device.physical_device,
                                        textureFormat(format), &properties);
    VkFormatFeatureFlags kNeeded = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if (isFilterable(format)) kNeeded |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (properties.optimalTilingFeatures & kNeeded) == kNeeded;
}

bool VulkanDevice::supportsStorage(TextureFormat format) const {
    if (!m_hasCompute) return false;
    switch (format) {
        case TextureFormat::RGBA8:
        case TextureFormat::RGBA16F:
        case TextureFormat::R32F:
        case TextureFormat::R32Uint:
        case TextureFormat::RGBA32F: break;
        case TextureFormat::RG32F:
        case TextureFormat::R16Snorm:
        case TextureFormat::R8:
        case TextureFormat::RG8:
        case TextureFormat::R16F:
        case TextureFormat::RG16F:
            if (!m_hasStorageFormats) return false;
            break;
        default: return false;
    }
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(m_device.physical_device.physical_device,
                                        textureFormat(format), &properties);
    return properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
}

bool VulkanDevice::createStorageViews(Texture& texture, const VkImageViewCreateInfo& info) {
    VkImageViewCreateInfo level = info;
    level.components = {};
    level.subresourceRange.levelCount = 1;
    for (uint32_t i = 0; i < texture.shape.levels; ++i) {
        level.subresourceRange.baseMipLevel = i;
        VkImageView view = VK_NULL_HANDLE;
        if (!check(vkCreateImageView(m_device.device, &level, nullptr, &view), "vkCreateImageView"))
            return false;
        texture.storageViews.push_back(view);
    }
    return true;
}

bool VulkanDevice::canGenerateMipmaps(VkFormat format) const {
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(m_device.physical_device.physical_device, format,
                                        &properties);
    constexpr VkFormatFeatureFlags kNeeded = VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                             VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (properties.optimalTilingFeatures & kNeeded) == kNeeded;
}

bool VulkanDevice::createReadback(const Texture& texture, size_t size, Readback& readback) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;

    readback.size = size;
    readback.depth24 =
        texture.depth && depthFormatFor(texture.shape.format) == VK_FORMAT_D24_UNORM_S8_UINT;
    return check(vmaCreateBuffer(m_allocator, &bufferInfo, &allocationInfo, &readback.buffer,
                                 &readback.allocation, nullptr),
                 "vmaCreateBuffer");
}

void VulkanDevice::recordReadback(VkCommandBuffer commands, const Texture& texture, VkBuffer buffer,
                                  std::span<const Rect> areas) {
    const VkImageAspectFlags aspects = texture.depth
                                           ? depthAspects(depthFormatFor(texture.shape.format))
                                           : VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT};
    transition(commands, texture.image, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspects);

    std::vector<VkBufferImageCopy> regions;
    regions.reserve(areas.size());
    VkDeviceSize offset = 0;
    for (const Rect& area : areas) {
        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.imageSubresource.aspectMask =
            texture.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {area.x, area.y, 0};
        region.imageExtent = {area.width, area.height, 1};
        regions.push_back(region);
        offset += VkDeviceSize{area.width} * area.height * formatBlock(texture.shape.format).bytes;
    }
    vkCmdCopyImageToBuffer(commands, texture.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                           static_cast<uint32_t>(regions.size()), regions.data());

    transition(commands, texture.image, 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, aspects);

    VkMemoryBarrier2 toHost{};
    toHost.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    toHost.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &toHost;
    vkCmdPipelineBarrier2(commands, &dependency);
}

bool VulkanDevice::copyReadback(const Readback& readback, std::span<std::byte> pixels) {
    if (!check(vmaCopyAllocationToMemory(m_allocator, readback.allocation, 0, pixels.data(),
                                         readback.size),
               "vmaCopyAllocationToMemory"))
        return false;
    if (readback.depth24) unpackDepth24(pixels);
    return true;
}

bool VulkanDevice::readTexture(TextureHandle texture, std::span<std::byte> pixels) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_textures.find(texture.id);
    if (m_recording || !found || !found->renderTarget) {
        logging::error("vk", "only render targets can be read, outside a frame");
        return false;
    }
    std::vector<Rect> areas;
    size_t expected = 0;
    if (!resolveReadback(found->shape, {}, "vk", areas, expected)) return false;
    if (pixels.size() != expected) {
        logging::error("vk", "readback buffer size does not match the texture");
        return false;
    }

    Readback readback;
    if (!createReadback(*found, expected, readback)) return false;
    const auto record = [&](VkCommandBuffer commands) {
        recordReadback(commands, *found, readback.buffer, areas);
    };
    const bool ok = submitOnce(record, {}, true) && copyReadback(readback, pixels);
    vmaDestroyBuffer(m_allocator, readback.buffer, readback.allocation);
    return ok;
}

ReadbackHandle VulkanDevice::readback(TextureHandle texture, std::span<const Rect> areas) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found || !found->renderTarget) {
        logging::error("vk", "a readback takes a render target, inside a frame and outside a pass");
        return {};
    }
    std::vector<Rect> resolved;
    size_t size = 0;
    if (!resolveReadback(found->shape, areas, "vk", resolved, size)) return {};

    Readback readback;
    if (!createReadback(*found, size, readback)) return {};
    readback.frame = m_frameIndex;
    readback.serial = m_frameSerial;
    recordReadback(m_frames[m_frameIndex].commands, *found, readback.buffer, resolved);

    return {m_readbacks.insert(std::move(readback))};
}

bool VulkanDevice::isComplete(const Readback& readback) const {
    if (m_slotSerials[readback.frame] != readback.serial) return true;
    if (m_recording && readback.frame == m_frameIndex) return false;
    return vkGetFenceStatus(m_device.device, m_frames[readback.frame].fence) == VK_SUCCESS;
}

ReadbackStatus VulkanDevice::collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_readbacks.find(readback.id);
    if (!found || pixels.size() != found->size) {
        logging::error("vk", "unknown readback, or its buffer has the wrong size");
        return ReadbackStatus::Failed;
    }
    if (m_lost) return ReadbackStatus::Failed;
    if (!isComplete(*found)) return ReadbackStatus::Pending;
    const bool ok = copyReadback(*found, pixels);
    vmaDestroyBuffer(m_allocator, found->buffer, found->allocation);
    m_readbacks.erase(readback.id);
    return ok ? ReadbackStatus::Ready : ReadbackStatus::Failed;
}

void VulkanDevice::destroy(ReadbackHandle readback) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_readbacks.find(readback.id);
    if (!found) return;
    retire([this, gone = *found] { vmaDestroyBuffer(m_allocator, gone.buffer, gone.allocation); });
    m_readbacks.erase(readback.id);
}

TextureHandle VulkanDevice::createDepthTexture(const TextureDesc& desc) {
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    const VkFormat format = depthFormatFor(desc.format);
    imageInfo.format = format;
    imageInfo.extent = {desc.width, desc.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = static_cast<VkSampleCountFlagBits>(desc.samples);
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (desc.samples > 1 && !supportsSamples(imageInfo)) return {};

    VmaAllocationCreateInfo imageAllocation{};
    imageAllocation.usage = VMA_MEMORY_USAGE_AUTO;

    Texture texture;
    texture.extent = {desc.width, desc.height};
    texture.renderTarget = true;
    texture.depth = true;
    texture.shape = {desc.format, desc.width, desc.height};
    texture.shape.samples = desc.samples;
    if (!check(vmaCreateImage(m_allocator, &imageInfo, &imageAllocation, &texture.image,
                              &texture.allocation, nullptr),
               "vmaCreateImage"))
        return {};

    const VkImageAspectFlags kAspects = depthAspects(format);
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = texture.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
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

    const std::lock_guard lock(m_mutex);
    return {m_textures.insert(std::move(texture))};
}

bool VulkanDevice::supportsSamples(const VkImageCreateInfo& info) const {
    VkImageFormatProperties properties{};
    const VkResult found = vkGetPhysicalDeviceImageFormatProperties(
        m_device.physical_device.physical_device, info.format, info.imageType, info.tiling,
        info.usage, info.flags, &properties);
    if (found == VK_SUCCESS && (properties.sampleCounts & info.samples)) return true;
    logging::error("vk", "this adapter cannot multisample that format");
    return false;
}

TextureHandle VulkanDevice::createMultisampled(const TextureShape& shape) {
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = textureFormat(shape.format);
    imageInfo.extent = {shape.width, shape.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = static_cast<VkSampleCountFlagBits>(shape.samples);
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!supportsSamples(imageInfo)) return {};

    VmaAllocationCreateInfo imageAllocation{};
    imageAllocation.usage = VMA_MEMORY_USAGE_AUTO;

    Texture texture;
    texture.extent = {shape.width, shape.height};
    texture.renderTarget = true;
    texture.shape = shape;
    if (!check(vmaCreateImage(m_allocator, &imageInfo, &imageAllocation, &texture.image,
                              &texture.allocation, nullptr),
               "vmaCreateImage"))
        return {};

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = texture.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = imageInfo.format;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const bool ok =
        check(vkCreateImageView(m_device.device, &viewInfo, nullptr, &texture.view),
              "vkCreateImageView") &&
        submitOnce([&](VkCommandBuffer commands) {
            transition(commands, texture.image, 1, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            const VkClearColorValue black{};
            vkCmdClearColorImage(commands, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &black, 1, &viewInfo.subresourceRange);
            transition(commands, texture.image, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });
    if (!ok) {
        vkDestroyImageView(m_device.device, texture.view, nullptr);
        vmaDestroyImage(m_allocator, texture.image, texture.allocation);
        return {};
    }

    const std::lock_guard lock(m_mutex);
    return {m_textures.insert(std::move(texture))};
}

bool VulkanDevice::createResolved(Texture& texture) {
    if (texture.shape.samples == 1 || texture.resolved) return true;
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = textureFormat(texture.shape.format);
    imageInfo.extent = {texture.shape.width, texture.shape.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    return check(vmaCreateImage(m_allocator, &imageInfo, &allocationInfo, &texture.resolved,
                                &texture.resolvedAllocation, nullptr),
                 "vmaCreateImage");
}

void VulkanDevice::resolveSamples(VkCommandBuffer commands, const Texture& texture) {
    transition(commands, texture.resolved, 1, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageResolve region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {texture.shape.width, texture.shape.height, 1};
    vkCmdResolveImage(commands, texture.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      texture.resolved, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    transition(commands, texture.resolved, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
}

TextureHandle VulkanDevice::makeTexture(const TextureDesc& desc) {
    TextureShape shape;
    if (!resolveTexture(desc, "vk", shape) || !validSize(shape, desc.type, m_limits, "vk"))
        return {};
    if (!validSamples(shape.samples, m_sampleCounts, "vk")) return {};
    if (desc.storage &&
        (desc.type == TextureType::Cube || shape.samples > 1 || !supportsStorage(shape.format))) {
        logging::error("vk", "this texture cannot be a storage texture");
        return {};
    }
    if (isDepth(shape.format)) return createDepthTexture(desc);
    if (shape.samples > 1) return createMultisampled(shape);
    if (!supportsFormat(shape.format)) {
        logging::error("vk", "texture format is not supported by this adapter");
        return {};
    }
    const VkFormat format = textureFormat(shape.format);
    if (desc.generateMipmaps && !canGenerateMipmaps(format)) {
        logging::error("vk", "mipmaps cannot be generated for this format");
        return {};
    }
    if (desc.renderTarget) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(m_device.physical_device.physical_device, format,
                                            &properties);
        if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) {
            logging::error("vk", "that format cannot be rendered to on this adapter");
            return {};
        }
    }
    const bool array = desc.type == TextureType::Texture2DArray;
    const size_t expected = textureDataBytes(shape, desc.generateMipmaps ? 1 : shape.levels);

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = {desc.width, desc.height, 1};
    imageInfo.mipLevels = shape.levels;
    imageInfo.arrayLayers = desc.layers;
    if (desc.type == TextureType::Cube) imageInfo.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!isCompressed(shape.format)) imageInfo.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (desc.renderTarget) imageInfo.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (desc.storage) imageInfo.usage |= VK_IMAGE_USAGE_STORAGE_BIT;

    VmaAllocationCreateInfo imageAllocation{};
    imageAllocation.usage = VMA_MEMORY_USAGE_AUTO;

    Texture texture;
    texture.extent = {desc.width, desc.height};
    texture.renderTarget = desc.renderTarget;
    texture.shape = shape;
    if (!check(vmaCreateImage(m_allocator, &imageInfo, &imageAllocation, &texture.image,
                              &texture.allocation, nullptr),
               "vmaCreateImage"))
        return {};

    const std::vector<std::byte> zeros(desc.data.empty() ? expected : 0);
    const std::span<const std::byte> source = desc.data.empty() ? std::span(zeros) : desc.data;

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = texture.image;
    viewInfo.viewType = desc.type == TextureType::Cube ? VK_IMAGE_VIEW_TYPE_CUBE
                        : array                        ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                       : VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = imageInfo.format;
    viewInfo.components = {componentSwizzle(desc.swizzle.r), componentSwizzle(desc.swizzle.g),
                           componentSwizzle(desc.swizzle.b), componentSwizzle(desc.swizzle.a)};
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, shape.levels, 0, desc.layers};
    if (!check(vkCreateImageView(m_device.device, &viewInfo, nullptr, &texture.view),
               "vkCreateImageView")) {
        vmaDestroyImage(m_allocator, texture.image, texture.allocation);
        return {};
    }

    const Staging staging = acquireStaging(expected);
    bool ok = staging.buffer != VK_NULL_HANDLE;
    if (ok) {
        std::memcpy(staging.mapped, source.data(), expected);
        ok = check(vmaFlushAllocation(m_allocator, staging.allocation, 0, expected),
                   "vmaFlushAllocation");
        if (!ok) releaseStaging(staging);
    }
    ok = ok && uploadTexture(texture.image, staging, staging.size, shape, desc.generateMipmaps);
    if (ok && desc.storage) ok = createStorageViews(texture, viewInfo);
    if (!ok) {
        for (VkImageView view : texture.storageViews)
            vkDestroyImageView(m_device.device, view, nullptr);
        vkDestroyImageView(m_device.device, texture.view, nullptr);
        vmaDestroyImage(m_allocator, texture.image, texture.allocation);
        return {};
    }

    const std::lock_guard lock(m_mutex);
    return {m_textures.insert(std::move(texture))};
}

bool VulkanDevice::generateMipmaps(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found) {
        logging::error("vk", "mipmaps are generated inside a frame, outside a pass");
        return false;
    }
    const TextureShape& shape = found->shape;
    if (shape.levels < 2 || isCompressed(shape.format) ||
        !canGenerateMipmaps(textureFormat(shape.format))) {
        logging::error("vk", "mipmaps cannot be generated for this texture");
        return false;
    }

    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    const VkImage image = found->image;
    transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, shape.levels);
    generateLevels(commands, image, shape);
    transition(commands, image, shape.layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0,
               shape.levels);
    return true;
}

bool VulkanDevice::blit(const BlitDesc& desc) {
    const std::lock_guard lock(m_mutex);
    auto* source = m_textures.find(desc.source.id);
    const auto* target = m_textures.find(desc.target.id);
    const bool window = !desc.target;
    if (!m_recording || m_inPass || !source ||
        (window ? m_headless
                : !target || !target->renderTarget || desc.target.id == desc.source.id)) {
        logging::error("vk", "a blit copies a texture into another render target, outside a pass");
        return false;
    }
    const TextureShape windowShape{TextureFormat::RGBA8, m_swapchain.extent.width,
                                   m_swapchain.extent.height};
    const Texture& input = *source;
    const TextureShape& outputShape = window ? windowShape : target->shape;
    Rect from;
    Rect to;
    if (!resolveBlit(desc, input.shape, outputShape, "vk", from, to)) return false;
    if (!createResolved(*source)) return false;

    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    const bool depth = input.depth;
    const VkImageAspectFlags aspects = depth ? depthAspects(depthFormatFor(input.shape.format))
                                             : VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT};
    const VkImage output = window ? m_images[m_imageIndex] : target->image;
    std::array<VkImageMemoryBarrier2, 2> barriers{
        blitBarrier(input.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspects),
        blitBarrier(output, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, aspects)};
    pipelineBarriers(commands, std::span(barriers).first(window ? 1 : 2));
    if (input.resolved) resolveSamples(commands, input);
    const VkImage pixels = input.resolved ? input.resolved : input.image;
    if (window) transitionImage(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (depth) {
        VkImageCopy region{};
        region.srcSubresource = {aspects, 0, 0, 1};
        region.dstSubresource = {aspects, 0, 0, 1};
        region.extent = {from.width, from.height, 1};
        vkCmdCopyImage(commands, input.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    } else {
        const auto corner = [](int64_t x, int64_t y) {
            return VkOffset3D{static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
        };
        VkImageBlit region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.srcOffsets[0] = corner(from.x, from.y);
        region.srcOffsets[1] = corner(int64_t{from.x} + from.width, int64_t{from.y} + from.height);
        region.srcOffsets[1].z = 1;
        const int64_t right = int64_t{to.x} + to.width;
        const int64_t bottom = int64_t{to.y} + to.height;
        region.dstOffsets[0] = corner(desc.flipX ? right : to.x, desc.flipY ? bottom : to.y);
        region.dstOffsets[1] = corner(desc.flipX ? to.x : right, desc.flipY ? to.y : bottom);
        region.dstOffsets[1].z = 1;
        const bool linear = desc.filter == Filter::Linear && isFilterable(input.shape.format);
        vkCmdBlitImage(commands, pixels, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                       linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    }

    barriers = {blitBarrier(input.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, aspects),
                blitBarrier(output, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, aspects)};
    pipelineBarriers(commands, std::span(barriers).first(window ? 1 : 2));
    return true;
}

bool VulkanDevice::updateTexture(TextureHandle texture, const TextureRegion& region,
                                 std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || !found) {
        logging::error("vk", "textures are updated inside a frame, outside a render pass");
        return false;
    }
    const Texture& target = *found;
    if (!validRegion(target.shape, region, data.size(), "vk")) return false;

    const BufferSlice slice =
        m_staging[m_frameIndex].reserve(BufferUsage::Storage, data.size(), [&](size_t capacity) {
            return allocateBuffer(capacity, BufferUsage::Storage, true, true);
        });
    if (!slice) return false;
    const Buffer& staging = *m_buffers.find(slice.buffer.id);
    if (!writeMapped(staging, slice.offset, data)) return false;

    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    transition(commands, target.image, target.shape.layers,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_ASPECT_COLOR_BIT, 0, target.shape.levels);

    VkBufferImageCopy copy{};
    copy.bufferOffset = slice.offset;
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, region.mipLevel, region.layer, 1};
    copy.imageOffset = {static_cast<int32_t>(region.x), static_cast<int32_t>(region.y), 0};
    copy.imageExtent = {region.width, region.height, 1};
    vkCmdCopyBufferToImage(commands, staging.handle, target.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

    transition(commands, target.image, target.shape.layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0,
               target.shape.levels);
    return true;
}

namespace {

VkSamplerAddressMode addressMode(AddressMode mode) {
    switch (mode) {
        case AddressMode::Repeat: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case AddressMode::MirroredRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

} // namespace

SamplerHandle VulkanDevice::createSampler(const SamplerDesc& desc) {
    const std::lock_guard lock(m_mutex);
    const VkFilter minFilter =
        desc.minFilter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    const VkFilter magFilter =
        desc.magFilter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;

    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = magFilter;
    info.minFilter = minFilter;
    info.addressModeU = addressMode(desc.addressU);
    info.addressModeV = addressMode(desc.addressV);
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.mipmapMode = desc.mipFilter == Filter::Linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                                       : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.maxAnisotropy = std::clamp(desc.maxAnisotropy, 1.0f, m_maxAnisotropy);
    info.anisotropyEnable = info.maxAnisotropy > 1.0f;
    info.mipLodBias = std::clamp(desc.lodBias, -m_maxLodBias, m_maxLodBias);
    info.minLod = desc.minLod;
    info.maxLod = desc.maxLod;

    VkSampler sampler = VK_NULL_HANDLE;
    if (!check(vkCreateSampler(m_device.device, &info, nullptr, &sampler), "vkCreateSampler"))
        return {};

    return {m_samplers.insert(sampler)};
}

void VulkanDevice::destroy(TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_textures.find(texture.id);
    if (!found) return;
    retire([this, gone = *found] {
        vkDestroyImageView(m_device.device, gone.attachmentView, nullptr);
        vkDestroyImageView(m_device.device, gone.view, nullptr);
        for (VkImageView view : gone.storageViews)
            vkDestroyImageView(m_device.device, view, nullptr);
        vmaDestroyImage(m_allocator, gone.image, gone.allocation);
        vmaDestroyImage(m_allocator, gone.resolved, gone.resolvedAllocation);
    });
    m_textures.erase(texture.id);
}

void VulkanDevice::destroy(SamplerHandle sampler) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_samplers.find(sampler.id);
    if (!found) return;
    retire([this, gone = *found] { vkDestroySampler(m_device.device, gone, nullptr); });
    m_samplers.erase(sampler.id);
}

} // namespace stratus::vulkan
