#include "metal/translate.h"
#include "stratus/log.h"

#include <spirv_msl.hpp>

#include <cstring>
#include <vector>

namespace stratus::metal {
namespace {

constexpr uint32_t kTextureSet = 0;
constexpr uint32_t kSamplerSet = 1;
constexpr uint32_t kBufferSet = 2;
constexpr uint32_t kUniformSet = 3;

void addBinding(spirv_cross::CompilerMSL& compiler, spv::ExecutionModel stage, uint32_t set,
                uint32_t binding, uint32_t index) {
    spirv_cross::MSLResourceBinding resource;
    resource.stage = stage;
    resource.desc_set = set;
    resource.binding = binding;
    resource.msl_buffer = index;
    resource.msl_texture = index;
    resource.msl_sampler = index;
    compiler.add_msl_resource_binding(resource);
}

void addBindings(spirv_cross::CompilerMSL& compiler, spv::ExecutionModel stage) {
    for (uint32_t slot = 0; slot < kMaxTextureSlots; ++slot)
        addBinding(compiler, stage, kTextureSet, slot, slot);
    for (uint32_t slot = 0; slot < kMaxSamplerSlots; ++slot)
        addBinding(compiler, stage, kSamplerSet, slot, slot);
    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot)
        addBinding(compiler, stage, kBufferSet, slot, kStorageBufferBase + slot);
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot)
        addBinding(compiler, stage, kUniformSet, slot, kUniformBufferBase + slot);
    addBinding(compiler, stage, spirv_cross::kPushConstDescSet, spirv_cross::kPushConstBinding,
               kConstantBufferIndex);
}

bool insideLayout(const spirv_cross::Compiler& compiler,
                  const spirv_cross::SmallVector<spirv_cross::Resource>& resources, uint32_t set,
                  uint32_t slots) {
    for (const spirv_cross::Resource& resource : resources) {
        const uint32_t binding = compiler.get_decoration(resource.id, spv::DecorationBinding);
        const uint32_t group = compiler.get_decoration(resource.id, spv::DecorationDescriptorSet);
        if (group == set && binding < slots) continue;
        logging::error("metal", "shader binding (%u, %u) is outside the binding layout", binding,
                       group);
        return false;
    }
    return true;
}

} // namespace

bool translate(const ShaderDesc& desc, bool ios, uint32_t textureSlots, Translation& translation) {
    std::vector<uint32_t> words(desc.code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), desc.code.data(), desc.code.size());

    try {
        spirv_cross::CompilerMSL compiler(std::move(words));
        const spv::ExecutionModel stage = desc.stage == ShaderStage::Vertex
                                              ? spv::ExecutionModelVertex
                                              : spv::ExecutionModelFragment;
        compiler.set_entry_point(desc.entryPoint, stage);

        spirv_cross::CompilerMSL::Options options;
        options.platform =
            ios ? spirv_cross::CompilerMSL::Options::iOS : spirv_cross::CompilerMSL::Options::macOS;
        options.set_msl_version(2, 3);
        compiler.set_msl_options(options);

        const spirv_cross::ShaderResources resources = compiler.get_shader_resources();
        if (!insideLayout(compiler, resources.separate_images, kTextureSet, textureSlots) ||
            !insideLayout(compiler, resources.separate_samplers, kSamplerSet, kMaxSamplerSlots) ||
            !insideLayout(compiler, resources.storage_buffers, kBufferSet, kMaxBufferSlots) ||
            !insideLayout(compiler, resources.uniform_buffers, kUniformSet, kMaxUniformSlots))
            return false;
        if (!resources.sampled_images.empty() || !resources.storage_images.empty()) {
            logging::error("metal", "shaders take separate textures and samplers");
            return false;
        }
        addBindings(compiler, stage);

        translation.source = compiler.compile();
        translation.entryPoint = compiler.get_cleansed_entry_point_name(desc.entryPoint, stage);
        if (compiler.needs_buffer_size_buffer()) {
            logging::error("metal", "the length of a storage buffer cannot be read on Metal");
            return false;
        }
    } catch (const spirv_cross::CompilerError& error) {
        logging::error("metal", "shader translation: %s", error.what());
        return false;
    }
    return true;
}

} // namespace stratus::metal
