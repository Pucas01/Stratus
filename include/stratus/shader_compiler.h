#pragma once

/// @file shader_compiler.h
/// @brief Runtime shader compiling with Slang.

#include "stratus/stratus.h"

#include <string_view>
#include <vector>

namespace stratus {

/// @brief Options for createShaderCompiler. Paths are UTF-8.
struct ShaderCompilerDesc {
    /// Compiled shaders are read from and written to this directory.
    const char* cacheDirectory = nullptr;
    /// Read-only directory of precompiled shaders, searched first.
    const char* shippedDirectory = nullptr;
};

/// @brief One shader entry point to compile.
struct ShaderSource {
    ShaderStage stage = ShaderStage::Vertex;
    /// Slang source. HLSL is accepted.
    std::string_view code;
    const char* entryPoint = "main";
};

/// @brief Compiles shader source to SPIR-V and caches the result.
class ShaderCompiler {
public:
    virtual ~ShaderCompiler() = default;

    /// @brief Returns cached SPIR-V, or compiles it.
    /// @return Empty on failure, with the compiler output logged.
    virtual std::vector<std::byte> compile(const ShaderSource& source) = 0;
    /// @brief False when built without Slang, so only cached shaders load.
    virtual bool canCompile() const = 0;
};

/// @brief Creates a shader compiler.
std::unique_ptr<ShaderCompiler> createShaderCompiler(const ShaderCompilerDesc& desc = {});

} // namespace stratus
