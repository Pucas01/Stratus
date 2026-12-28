#include "metal/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <cstring>

namespace stratus::metal {
namespace {

constexpr size_t kFloatsPerTriangle = 9;
constexpr size_t kTriangleBytes = kFloatsPerTriangle * sizeof(float);

MTL::PackedFloat4x3 identityTransform() {
    MTL::PackedFloat4x3 matrix{};
    matrix.columns[0] = MTL::PackedFloat3(1.0f, 0.0f, 0.0f);
    matrix.columns[1] = MTL::PackedFloat3(0.0f, 1.0f, 0.0f);
    matrix.columns[2] = MTL::PackedFloat3(0.0f, 0.0f, 1.0f);
    matrix.columns[3] = MTL::PackedFloat3(0.0f, 0.0f, 0.0f);
    return matrix;
}

NS::SharedPtr<MTL::AccelerationStructureTriangleGeometryDescriptor>
triangleGeometry(MTL::Buffer* vertices, size_t offset, uint32_t count, bool opaque) {
    auto descriptor = own(MTL::AccelerationStructureTriangleGeometryDescriptor::alloc()->init());
    if (vertices) {
        descriptor->setVertexBuffer(vertices);
        descriptor->setVertexBufferOffset(offset);
    }
    descriptor->setVertexStride(3 * sizeof(float));
    descriptor->setTriangleCount(count);
    descriptor->setOpaque(opaque);
    return descriptor;
}

NS::SharedPtr<MTL::PrimitiveAccelerationStructureDescriptor>
primitiveDescriptor(NS::Object* const* geometries, uint32_t count) {
    auto descriptor = own(MTL::PrimitiveAccelerationStructureDescriptor::alloc()->init());
    descriptor->setGeometryDescriptors(NS::Array::array(geometries, count));
    descriptor->setUsage(MTL::AccelerationStructureUsagePreferFastBuild);
    return descriptor;
}

NS::SharedPtr<MTL::InstanceAccelerationStructureDescriptor>
instanceDescriptor(uint32_t count, MTL::Buffer* instances, MTL::AccelerationStructure* bottom) {
    auto descriptor = own(MTL::InstanceAccelerationStructureDescriptor::alloc()->init());
    descriptor->setInstanceCount(count);
    descriptor->setUsage(MTL::AccelerationStructureUsagePreferFastBuild);
    if (instances) descriptor->setInstanceDescriptorBuffer(instances);
    if (bottom) {
        NS::Object* object = bottom;
        descriptor->setInstancedAccelerationStructures(NS::Array::array(&object, 1));
    }
    return descriptor;
}

} // namespace

bool MetalDevice::createEmptyScene() {
    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        const auto dummyInstances = own(m_device->newBuffer(
            sizeof(MTL::AccelerationStructureInstanceDescriptor), MTL::ResourceStorageModeShared));
        if (!check(dummyInstances.get(), nullptr, "newBuffer")) return false;
        std::memset(dummyInstances->contents(), 0,
                    sizeof(MTL::AccelerationStructureInstanceDescriptor));

        const auto descriptor = instanceDescriptor(0, dummyInstances.get(), nullptr);
        const MTL::AccelerationStructureSizes sizes =
            m_device->accelerationStructureSizes(descriptor.get());
        m_emptyScene = own(m_device->newAccelerationStructure(sizes.accelerationStructureSize));
        if (!check(m_emptyScene.get(), nullptr, "newAccelerationStructure")) return false;
        const auto scratch =
            own(m_device->newBuffer(std::max<NS::UInteger>(sizes.buildScratchBufferSize, 256),
                                    MTL::ResourceStorageModePrivate));
        if (!check(scratch.get(), nullptr, "newBuffer")) return false;

        MTL::CommandBuffer* commands = m_queue->commandBuffer();
        MTL::AccelerationStructureCommandEncoder* encoder =
            commands->accelerationStructureCommandEncoder();
        if (!check(encoder, nullptr, "accelerationStructureCommandEncoder")) return false;
        encoder->buildAccelerationStructure(m_emptyScene.get(), descriptor.get(), scratch.get(), 0);
        encoder->endEncoding();
        commands->commit();
        commands->waitUntilCompleted();
        return commands->status() == MTL::CommandBufferStatusCompleted;
    }
    return false;
}

AccelerationStructureHandle MetalDevice::createAccelerationStructure(uint32_t maxOpaque,
                                                                     uint32_t maxNonOpaque) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    const uint32_t capacity = maxOpaque + maxNonOpaque;
    if (!m_limits.rayQuery || capacity == 0) {
        logging::error("metal", "this device cannot make an acceleration structure");
        return {};
    }

    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        const auto opaqueGeometry = triangleGeometry(nullptr, 0, maxOpaque, true);
        const auto nonOpaqueGeometry = triangleGeometry(nullptr, 0, maxNonOpaque, false);
        NS::Object* geometries[2] = {};
        uint32_t geometryCount = 0;
        if (maxOpaque > 0) geometries[geometryCount++] = opaqueGeometry.get();
        if (maxNonOpaque > 0) geometries[geometryCount++] = nonOpaqueGeometry.get();
        const auto bottomDescriptor = primitiveDescriptor(geometries, geometryCount);
        const MTL::AccelerationStructureSizes bottomSizes =
            m_device->accelerationStructureSizes(bottomDescriptor.get());

        const auto topDescriptor = instanceDescriptor(1, nullptr, nullptr);
        const MTL::AccelerationStructureSizes topSizes =
            m_device->accelerationStructureSizes(topDescriptor.get());

        const NS::UInteger scratchBytes = std::max<NS::UInteger>(
            {bottomSizes.buildScratchBufferSize, topSizes.buildScratchBufferSize, 256});

        Scene scene;
        scene.maxOpaque = maxOpaque;
        scene.maxNonOpaque = maxNonOpaque;
        scene.scratch = own(m_device->newBuffer(scratchBytes, MTL::ResourceStorageModePrivate));
        scene.bottom =
            own(m_device->newAccelerationStructure(bottomSizes.accelerationStructureSize));
        scene.top = own(m_device->newAccelerationStructure(topSizes.accelerationStructureSize));
        bool made = scene.scratch && scene.bottom && scene.top;
        for (SceneFrame& frame : scene.frames) {
            frame.vertices = own(m_device->newBuffer(size_t{capacity} * kTriangleBytes,
                                                     MTL::ResourceStorageModeShared));
            frame.instances =
                own(m_device->newBuffer(sizeof(MTL::AccelerationStructureInstanceDescriptor),
                                        MTL::ResourceStorageModeShared));
            made = made && frame.vertices && frame.instances;
            if (!made) break;

            MTL::AccelerationStructureInstanceDescriptor instance{};
            instance.transformationMatrix = identityTransform();
            instance.options = MTL::AccelerationStructureInstanceOptionNone;
            instance.mask = 0xFF;
            instance.intersectionFunctionTableOffset = 0;
            instance.accelerationStructureIndex = 0;
            std::memcpy(frame.instances->contents(), &instance, sizeof(instance));
        }
        if (!made) {
            logging::error("metal", "could not allocate acceleration structure buffers");
            return {};
        }

        return {m_scenes.insert(std::move(scene))};
    }
    return {};
}

void MetalDevice::destroy(AccelerationStructureHandle structure) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (m_boundScene == structure.id) {
        m_boundScene = 0;
        m_dirtyScene = true;
    }
    m_scenes.erase(structure.id);
}

bool MetalDevice::buildAccelerationStructure(AccelerationStructureHandle structure,
                                             std::span<const float> positions,
                                             uint32_t opaqueTriangles) {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    Scene* found = m_scenes.find(structure.id);
    if (!m_recording || m_encoder || !found) {
        logging::error("metal",
                       "an acceleration structure is built inside a frame, outside a render pass");
        return false;
    }
    Scene& scene = *found;
    SceneFrame& frame = scene.frames[m_frameIndex];
    if (scene.builtFrame == m_frameNumber) {
        logging::error("metal", "an acceleration structure is built once per frame");
        return false;
    }
    if (positions.size() % kFloatsPerTriangle != 0) {
        logging::error("metal", "triangles take nine floats each");
        return false;
    }
    const uint32_t total = static_cast<uint32_t>(positions.size() / kFloatsPerTriangle);
    const uint32_t opaque = std::min(opaqueTriangles, total);
    const uint32_t nonOpaque = total - opaque;
    if (opaque > scene.maxOpaque || nonOpaque > scene.maxNonOpaque) {
        logging::error("metal", "too many triangles for this acceleration structure");
        return false;
    }

    if (!positions.empty())
        std::memcpy(frame.vertices->contents(), positions.data(), positions.size() * sizeof(float));

    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        NS::Object* geometries[2] = {};
        uint32_t geometryCount = 0;
        NS::SharedPtr<MTL::AccelerationStructureTriangleGeometryDescriptor> opaqueGeometry;
        NS::SharedPtr<MTL::AccelerationStructureTriangleGeometryDescriptor> nonOpaqueGeometry;

        if (opaque > 0) {
            opaqueGeometry = triangleGeometry(frame.vertices.get(), 0, opaque, true);
            geometries[geometryCount++] = opaqueGeometry.get();
        }
        if (nonOpaque > 0) {
            nonOpaqueGeometry = triangleGeometry(frame.vertices.get(),
                                                 size_t{opaque} * kTriangleBytes, nonOpaque, false);
            geometries[geometryCount++] = nonOpaqueGeometry.get();
        }

        const auto bottomDescriptor = primitiveDescriptor(geometries, geometryCount);
        const auto topDescriptor =
            instanceDescriptor(total > 0 ? 1 : 0, frame.instances.get(), scene.bottom.get());

        endActiveEncoders();
        MTL::AccelerationStructureCommandEncoder* encoder =
            m_commands->accelerationStructureCommandEncoder();
        if (!check(encoder, nullptr, "accelerationStructureCommandEncoder")) return false;
        encoder->buildAccelerationStructure(scene.bottom.get(), bottomDescriptor.get(),
                                            scene.scratch.get(), 0);
        encoder->buildAccelerationStructure(scene.top.get(), topDescriptor.get(),
                                            scene.scratch.get(), 0);
        encoder->endEncoding();

        scene.builtFrame = m_frameNumber;
        if (m_boundScene == structure.id) m_dirtyScene = true;
        return true;
    }
    return false;
}

void MetalDevice::setAccelerationStructure(AccelerationStructureHandle structure) {
    if (m_boundScene == structure.id) return;
    m_boundScene = structure.id;
    m_dirtyScene = true;
}

} // namespace stratus::metal
