#pragma once

#include "stratus/stratus.h"

#include <string_view>
#include <vector>

namespace stratus {

struct ShaderCompilerDesc {
    const char* cacheDirectory = nullptr;
    const char* shippedDirectory = nullptr;
};

struct ShaderSource {
    ShaderStage stage = ShaderStage::Vertex;
    std::string_view code;
    const char* entryPoint = "main";
};

class ShaderCompiler {
public:
    virtual ~ShaderCompiler() = default;

    virtual std::vector<std::byte> compile(const ShaderSource& source) = 0;
    virtual bool canCompile() const = 0;
};

std::unique_ptr<ShaderCompiler> createShaderCompiler(const ShaderCompilerDesc& desc = {});

} // namespace stratus
