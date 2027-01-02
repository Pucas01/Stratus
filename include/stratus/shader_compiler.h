#pragma once

/// @file shader_compiler.h
/// @brief Runtime shader compiling with Slang.

#include "stratus/stratus.h"

#include <span>
#include <string_view>
#include <vector>

namespace stratus {

/// @brief Options for createShaderCompiler. Paths are UTF-8.
struct ShaderCompilerDesc {
    /// Compiled shaders are read from and written to one file in this directory.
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

/// @brief Code Slang hands to CustomShaders::build.
enum class ShaderFormat { SpirV, Glsl };

/// @brief How a custom Device's shaders are built.
struct CustomShaders {
    ShaderFormat input = ShaderFormat::SpirV;
    /// File extension of cached shaders.
    const char* extension = "bin";
    /// Change it to discard cached shaders when build changes.
    uint32_t version = 0;
    /// Returns the bytes Device::createShader takes, or nothing on failure.
    std::vector<std::byte> (*build)(std::span<const std::byte> code, ShaderStage stage) = nullptr;
};

/// @brief Applies to compilers created afterwards.
void setCustomShaders(const CustomShaders& shaders);

/// @brief Compiles shader source to SPIR-V, or a custom format, and caches the result.
class ShaderCompiler {
public:
    virtual ~ShaderCompiler() = default;

    /// @brief Returns the cached shader, or compiles it.
    /// @return Empty on failure, with the compiler output logged.
    virtual std::vector<std::byte> compile(const ShaderSource& source) = 0;
    /// @brief False when built without Slang, so only cached shaders load.
    virtual bool canCompile() const = 0;
};

/// @brief Creates a shader compiler.
std::unique_ptr<ShaderCompiler> createShaderCompiler(const ShaderCompilerDesc& desc = {});

} // namespace stratus
