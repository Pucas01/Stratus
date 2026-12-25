#pragma once

#include "stratus/stratus.h"

#include <string>
#include <vector>

namespace stratus::opengl {

inline constexpr uint32_t kConstantBinding = 0;
inline constexpr uint32_t kUniformBindingBase = 1;

struct SamplerBinding {
    std::string name;
    uint32_t textureSlot = 0;
    uint32_t samplerSlot = 0;
    bool array = false;
    bool cube = false;
};

struct Translation {
    std::string source;
    std::vector<SamplerBinding> samplers;
};

bool translate(const ShaderDesc& desc, bool es, uint32_t textureSlots, Translation& translation);

} // namespace stratus::opengl
