#pragma once

#include "example.h"

#include <stratus/log.h>
#include <stratus/shader_compiler.h>

#include <fstream>
#include <sstream>
#include <string>

namespace testing {

inline bool g_useSlang = false;

inline std::string sourcePath(const std::string& name) {
    const std::string root = STRATUS_SOURCE_DIR;
    if (name == "triangle" || name == "miku")
        return root + "/examples/" + name + "/" + name + ".hlsl";
    if (name == "two") return root + "/tests/targets.hlsl";
    return root + "/tests/" + name + ".hlsl";
}

inline stratus::ShaderHandle loadShader(stratus::Device& device, stratus::ShaderStage stage,
                                        const std::string& file, const char* entryPoint) {
    if (!g_useSlang) return example::loadShader(device, stage, file, entryPoint);

    constexpr size_t kPrefix = 5;
    const std::string name = file.substr(kPrefix, file.find('.') - kPrefix);
    std::stringstream text;
    text << std::ifstream(sourcePath(name)).rdbuf();
    const std::string code = text.str();

    static const auto s_compiler = stratus::createShaderCompiler();
    const auto spirv = s_compiler->compile({stage, code, entryPoint});
    if (spirv.empty()) return {};
    return device.createShader({stage, spirv});
}

} // namespace testing
