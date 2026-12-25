#include "device.h"
#include "stratus/log.h"

#include <algorithm>
#include <cstring>

namespace stratus::vulkan {
namespace {

constexpr VkDeviceSize kScratchAlignment = 256;
constexpr VkDeviceSize kTriangleBytes = 9 * sizeof(float);

void buildBarrier(VkCommandBuffer commands, VkPipelineStageFlags2 destination,
                  VkAccessFlags2 access) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = destination;
    barrier.dstAccessMask = access;

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

VkAccelerationStructureGeometryKHR triangleGeometry(VkDeviceAddress vertices,
                                                    uint32_t maxTriangles) {
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& triangles = geometry.geometry.triangles;
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexData.deviceAddress = vertices;
    triangles.vertexStride = 3 * sizeof(float);
    triangles.maxVertex = maxTriangles * 3 - 1;
    triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
    return geometry;
}

VkAccelerationStructureGeometryKHR instanceGeometry(VkDeviceAddress instances) {
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    auto& data = geometry.geometry.instances;
    data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    data.data.deviceAddress = instances;
    return geometry;
}

VkAccelerationStructureBuildGeometryInfoKHR
buildInfo(VkAccelerationStructureTypeKHR type,
          std::span<const VkAccelerationStructureGeometryKHR> geometries) {
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = type;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = static_cast<uint32_t>(geometries.size());
    info.pGeometries = geometries.data();
    return info;
}

} // namespace

bool VulkanDevice::createRayBuffer(RayBuffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage,
                                   bool mapped) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;
    if (mapped)
        allocation.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                           VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

    VmaAllocationInfo allocated{};
    if (!check(vmaCreateBufferWithAlignment(m_allocator, &info, &allocation, kScratchAlignment,
                                            &buffer.handle, &buffer.allocation, &allocated),
               "vmaCreateBuffer"))
        return false;
    buffer.mapped = static_cast<std::byte*>(allocated.pMappedData);

    VkBufferDeviceAddressInfo address{};
    address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address.buffer = buffer.handle;
    buffer.address = vkGetBufferDeviceAddress(m_device.device, &address);
    return true;
}

void VulkanDevice::destroyScene(Scene& scene) {
    for (SceneFrame& frame : scene.frames) {
        for (VkAccelerationStructureKHR structure : {frame.bottom, frame.top})
            if (structure) vkDestroyAccelerationStructureKHR(m_device.device, structure, nullptr);
        for (RayBuffer* buffer : {&frame.vertices, &frame.bottomStorage, &frame.topStorage,
                                  &frame.instances, &frame.scratch})
            vmaDestroyBuffer(m_allocator, buffer->handle, buffer->allocation);
        frame = {};
    }
}

AccelerationStructureHandle VulkanDevice::createAccelerationStructure(uint32_t maxTriangles) {
    const std::lock_guard lock(m_mutex);
    if (!m_limits.rayQuery || maxTriangles == 0) {
        logging::error("vk", "this device cannot make an acceleration structure");
        return {};
    }

    Scene scene;
    scene.maxTriangles = maxTriangles;
    const std::array triangles{triangleGeometry(0, maxTriangles),
                               triangleGeometry(0, maxTriangles)};
    const std::array instances{instanceGeometry(0)};
    const std::array triangleCounts{maxTriangles, maxTriangles};
    const std::array instanceCounts{1u};
    const auto sizesOf = [&](VkAccelerationStructureTypeKHR type,
                             std::span<const VkAccelerationStructureGeometryKHR> geometries,
                             const uint32_t* counts) {
        const VkAccelerationStructureBuildGeometryInfoKHR info = buildInfo(type, geometries);
        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        vkGetAccelerationStructureBuildSizesKHR(m_device.device,
                                                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &info, counts, &sizes);
        return sizes;
    };
    const auto bottom =
        sizesOf(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, triangles, triangleCounts.data());
    const auto top =
        sizesOf(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, instances, instanceCounts.data());

    const auto create = [&](VkAccelerationStructureTypeKHR type, const RayBuffer& storage,
                            VkDeviceSize size, VkAccelerationStructureKHR& structure) {
        VkAccelerationStructureCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        info.buffer = storage.handle;
        info.size = size;
        info.type = type;
        return check(vkCreateAccelerationStructureKHR(m_device.device, &info, nullptr, &structure),
                     "vkCreateAccelerationStructureKHR");
    };

    constexpr VkBufferUsageFlags kInput =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    for (SceneFrame& frame : scene.frames) {
        if (!createRayBuffer(frame.vertices, maxTriangles * kTriangleBytes, kInput, true) ||
            !createRayBuffer(frame.instances, sizeof(VkAccelerationStructureInstanceKHR), kInput,
                             true) ||
            !createRayBuffer(frame.bottomStorage, bottom.accelerationStructureSize, kStorage,
                             false) ||
            !createRayBuffer(frame.topStorage, top.accelerationStructureSize, kStorage, false) ||
            !createRayBuffer(frame.scratch, std::max(bottom.buildScratchSize, top.buildScratchSize),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false) ||
            !create(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, frame.bottomStorage,
                    bottom.accelerationStructureSize, frame.bottom) ||
            !create(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, frame.topStorage,
                    top.accelerationStructureSize, frame.top)) {
            destroyScene(scene);
            return {};
        }
    }

    const uint32_t id = m_nextId++;
    m_scenes.emplace(id, scene);
    return {id};
}

void VulkanDevice::destroy(AccelerationStructureHandle handle) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_scenes.find(handle.id);
    if (found == m_scenes.end()) return;
    retire([this, scene = found->second]() mutable { destroyScene(scene); });
    m_scenes.erase(found);
    if (m_boundScene == handle.id) m_boundScene = 0;
}

bool VulkanDevice::buildAccelerationStructure(AccelerationStructureHandle handle,
                                              std::span<const float> positions,
                                              uint32_t opaqueTriangles) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_scenes.find(handle.id);
    const size_t triangles = positions.size() / 9;
    if (!m_recording || m_inPass || found == m_scenes.end() || positions.size() % 9 != 0 ||
        triangles > found->second.maxTriangles) {
        logging::error("vk", "acceleration structure build needs a frame, outside a render pass, "
                             "and whole triangles that fit");
        return false;
    }

    SceneFrame& frame = found->second.frames[m_frameIndex];
    if (frame.builtFrame == m_frameSerial) {
        logging::error("vk", "an acceleration structure can only be built once per frame");
        return false;
    }
    std::memcpy(frame.vertices.mapped, positions.data(), positions.size_bytes());
    vmaFlushAllocation(m_allocator, frame.vertices.allocation, 0, positions.size_bytes());

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = frame.bottom;
    VkAccelerationStructureInstanceKHR instance{};
    instance.transform.matrix[0][0] = 1.0f;
    instance.transform.matrix[1][1] = 1.0f;
    instance.transform.matrix[2][2] = 1.0f;
    instance.mask = 0xFF;
    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    instance.accelerationStructureReference =
        vkGetAccelerationStructureDeviceAddressKHR(m_device.device, &addressInfo);
    std::memcpy(frame.instances.mapped, &instance, sizeof(instance));
    vmaFlushAllocation(m_allocator, frame.instances.allocation, 0, sizeof(instance));

    const VkCommandBuffer commands = m_frames[m_frameIndex].commands;
    const auto build = [&](VkAccelerationStructureTypeKHR type,
                           std::span<const VkAccelerationStructureGeometryKHR> geometries,
                           VkAccelerationStructureKHR structure,
                           const VkAccelerationStructureBuildRangeInfoKHR* ranges) {
        VkAccelerationStructureBuildGeometryInfoKHR info = buildInfo(type, geometries);
        info.dstAccelerationStructure = structure;
        info.scratchData.deviceAddress = frame.scratch.address;
        vkCmdBuildAccelerationStructuresKHR(commands, 1, &info, &ranges);
    };

    const uint32_t total = static_cast<uint32_t>(triangles);
    const uint32_t opaque = std::min(opaqueTriangles, total);
    const uint32_t maxTriangles = found->second.maxTriangles;
    std::array geometries{triangleGeometry(frame.vertices.address, maxTriangles),
                          triangleGeometry(frame.vertices.address, maxTriangles)};
    geometries[1].flags = 0;
    const std::array<VkAccelerationStructureBuildRangeInfoKHR, 2> bottomRanges{{
        {opaque, 0, 0, 0},
        {total - opaque, static_cast<uint32_t>(opaque * kTriangleBytes), 0, 0},
    }};
    build(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, geometries, frame.bottom,
          bottomRanges.data());
    buildBarrier(commands, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                 VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                     VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    const std::array topGeometry{instanceGeometry(frame.instances.address)};
    const VkAccelerationStructureBuildRangeInfoKHR topRange{1, 0, 0, 0};
    build(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, topGeometry, frame.top, &topRange);
    buildBarrier(commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                 VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    frame.builtFrame = m_frameSerial;
    return true;
}

void VulkanDevice::setAccelerationStructure(AccelerationStructureHandle handle) {
    const std::lock_guard lock(m_mutex);
    m_boundScene = handle.id;
}

bool VulkanDevice::isSceneBuilt() const {
    const auto found = m_scenes.find(m_boundScene);
    return found != m_scenes.end() &&
           found->second.frames[m_frameIndex].builtFrame == m_frameSerial;
}

void VulkanDevice::writeAccelerationStructure(VkDescriptorSet set) {
    if (!isSceneBuilt()) return;
    const auto found = m_scenes.find(m_boundScene);

    VkWriteDescriptorSetAccelerationStructureKHR structure{};
    structure.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    structure.accelerationStructureCount = 1;
    structure.pAccelerationStructures = &found->second.frames[m_frameIndex].top;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.pNext = &structure;
    write.dstSet = set;
    write.dstBinding = kAccelerationStructureBinding;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    write.descriptorCount = 1;
    vkUpdateDescriptorSets(m_device.device, 1, &write, 0, nullptr);
}

} // namespace stratus::vulkan
