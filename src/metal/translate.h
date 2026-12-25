#pragma once

#include "stratus/stratus.h"

#include <string>

namespace stratus::metal {

inline constexpr uint32_t kVertexBufferBase = 0;
inline constexpr uint32_t kUniformBufferBase = kVertexBufferBase + kMaxVertexBuffers;
inline constexpr uint32_t kStorageBufferBase = kUniformBufferBase + kMaxUniformSlots;
inline constexpr uint32_t kConstantBufferIndex = kStorageBufferBase + kMaxBufferSlots;

struct Translation {
    std::string source;
    std::string entryPoint;
};

bool translate(const ShaderDesc& desc, bool ios, uint32_t textureSlots, Translation& translation);

} // namespace stratus::metal
