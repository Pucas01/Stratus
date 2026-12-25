#pragma once

#include "stratus/stratus.h"

#include <string>

namespace stratus::d3d12 {

inline constexpr uint32_t kTextureSpace = 0;
inline constexpr uint32_t kSamplerSpace = 1;
inline constexpr uint32_t kStorageSpace = 2;
inline constexpr uint32_t kUniformSpace = 3;
inline constexpr uint32_t kConstantSpace = 4;
inline constexpr uint32_t kVertexInfoSpace = 5;

bool translate(const ShaderDesc& desc, const DeviceLimits& limits, std::string& source);

} // namespace stratus::d3d12
