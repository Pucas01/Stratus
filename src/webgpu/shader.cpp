#include "stratus/log.h"
#include "webgpu/device.h"

#include <cstdlib>
#include <regex>

namespace stratus::webgpu {
namespace {

void replaceAll(std::string& text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
        text.replace(at, from.size(), to);
}

bool describe(const std::string& space, const std::string& type, Binding& binding) {
    if (space == "uniform") {
        binding.kind = BindingKind::Uniform;
        return true;
    }
    if (space.starts_with("storage")) {
        binding.kind = space.find("read_write") == std::string::npos ? BindingKind::ReadStorage
                                                                     : BindingKind::Storage;
        return true;
    }
    if (type.starts_with("sampler")) {
        binding.kind = BindingKind::Sampler;
        return type == "sampler";
    }
    if (!type.starts_with("texture_") || type.starts_with("texture_storage")) return false;
    binding.kind = BindingKind::Texture;
    if (type.find("cube") != std::string::npos)
        binding.dimension = WGPUTextureViewDimension_Cube;
    else if (type.find("2d_array") != std::string::npos)
        binding.dimension = WGPUTextureViewDimension_2DArray;
    if (type.find("<u32>") != std::string::npos)
        binding.sampleType = WGPUTextureSampleType_Uint;
    else if (type.find("<i32>") != std::string::npos)
        binding.sampleType = WGPUTextureSampleType_Sint;
    else if (type.starts_with("texture_depth"))
        binding.sampleType = WGPUTextureSampleType_Depth;
    return true;
}

} // namespace

bool reflect(std::string code, ShaderStage stage, Module& module) {
    replaceAll(code, "var<immediate> ",
               "@binding(" + std::to_string(kConstantsBinding) + ") @group(3) var<uniform> ");

    const std::regex declaration(
        R"(@binding\((\d+)\)\s*@group\((\d+)\)\s*var(?:<([^>]*)>)?\s+(\w+)\s*:\s*([\w<>, ]+);)");
    const WGPUShaderStage visibility =
        stage == ShaderStage::Vertex ? WGPUShaderStage_Vertex : WGPUShaderStage_Fragment;
    std::vector<std::string> names;
    for (std::sregex_iterator it(code.begin(), code.end(), declaration), end; it != end; ++it) {
        Binding binding;
        binding.slot = static_cast<uint32_t>(std::atoi((*it)[1].str().c_str()));
        binding.group = static_cast<uint32_t>(std::atoi((*it)[2].str().c_str()));
        binding.visibility = visibility;
        if (binding.group >= kBindGroups || !describe((*it)[3].str(), (*it)[5].str(), binding)) {
            logging::error("webgpu", "unsupported shader binding %s", (*it)[4].str().c_str());
            return false;
        }
        module.bindings.push_back(binding);
        names.push_back((*it)[4].str());
    }

    const std::regex sampled(R"(texture\w*\(\((\w+)\), \((\w+)\))");
    for (std::sregex_iterator it(code.begin(), code.end(), sampled), end; it != end; ++it) {
        Binding* texture = nullptr;
        const Binding* sampler = nullptr;
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == (*it)[1].str()) texture = &module.bindings[i];
            if (names[i] == (*it)[2].str()) sampler = &module.bindings[i];
        }
        if (texture && sampler && sampler->slot < 32) texture->samplerMask |= 1u << sampler->slot;
    }
    module.code = std::move(code);
    return true;
}

} // namespace stratus::webgpu
