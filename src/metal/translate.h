#pragma once

#include "stratus/stratus.h"

#include <cstdint>
#include <string>

namespace stratus::metal {

inline constexpr uint32_t kVertexBufferBase = 0;
inline constexpr uint32_t kUniformBufferBase = kVertexBufferBase + kMaxVertexBuffers;
inline constexpr uint32_t kStorageBufferBase = kUniformBufferBase + kMaxUniformSlots;
inline constexpr uint32_t kConstantBufferIndex = kStorageBufferBase + kMaxBufferSlots;
inline constexpr uint32_t kAccelerationStructureIndex = kConstantBufferIndex + 1;
inline constexpr uint32_t kStorageTextureBase = kMaxTextureSlots;

struct ResourceMask {
    uint32_t textures = 0;
    uint32_t samplers = 0;
    uint32_t storageBuffers = 0;
    uint32_t uniformBuffers = 0;
    uint32_t storageTextures = 0;
    uint32_t constantBytes = 0;
    bool accelerationStructure = false;
};

struct Translation {
    std::string source;
    std::string entryPoint;
    ResourceMask used;
    uint32_t localSizeX = 1;
    uint32_t localSizeY = 1;
    uint32_t localSizeZ = 1;
};

bool translate(const ShaderDesc& desc, bool ios, uint32_t textureSlots,
               uint32_t storageTextureSlots, bool rayQuery, Translation& translation);

} // namespace stratus::metal
