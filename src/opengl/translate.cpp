#include "opengl/translate.h"
#include "opengl/functions.h"
#include "stratus/log.h"

#include <spirv_glsl.hpp>

#include <cstring>

namespace stratus::opengl {
namespace {

constexpr uint32_t kDesktopVersion = 430;
constexpr uint32_t kEsVersion = 320;
constexpr uint32_t kWebGlVersion = 300;
constexpr uint32_t kTextureSet = 0;
constexpr uint32_t kSamplerSet = 1;
constexpr uint32_t kBufferSet = 2;
constexpr uint32_t kUniformSet = 3;

bool slotOf(const spirv_cross::Compiler& compiler, spirv_cross::ID id, uint32_t set, uint32_t slots,
            uint32_t& slot) {
    slot = compiler.get_decoration(id, spv::DecorationBinding);
    if (compiler.get_decoration(id, spv::DecorationDescriptorSet) == set && slot < slots)
        return true;
    logging::error("gl", "shader binding (%u, %u) is outside the binding layout", slot,
                   compiler.get_decoration(id, spv::DecorationDescriptorSet));
    return false;
}

bool bindBuffers(spirv_cross::CompilerGLSL& compiler, const spirv_cross::ShaderResources& resources,
                 const std::string& stage) {
    for (const spirv_cross::Resource& buffer : resources.uniform_buffers) {
        uint32_t slot = 0;
        if (!slotOf(compiler, buffer.id, kUniformSet, kMaxUniformSlots, slot)) return false;
        compiler.unset_decoration(buffer.id, spv::DecorationDescriptorSet);
        compiler.set_decoration(buffer.id, spv::DecorationBinding, kUniformBindingBase + slot);
        compiler.set_name(buffer.base_type_id,
                          "Stratus" + stage + "Uniform" + std::to_string(slot));
    }
    for (const spirv_cross::Resource& buffer : resources.storage_buffers) {
        uint32_t slot = 0;
        if (!slotOf(compiler, buffer.id, kBufferSet, kMaxBufferSlots, slot)) return false;
        compiler.unset_decoration(buffer.id, spv::DecorationDescriptorSet);
        compiler.set_name(buffer.base_type_id, "Stratus" + stage + "Buffer" + std::to_string(slot));
    }
    for (const spirv_cross::Resource& constants : resources.push_constant_buffers) {
        compiler.set_decoration(constants.id, spv::DecorationBinding, kConstantBinding);
        compiler.set_name(constants.base_type_id, "Stratus" + stage + "Constants");
    }
    return true;
}

bool combineSamplers(spirv_cross::CompilerGLSL& compiler, uint32_t textureSlots,
                     std::vector<SamplerBinding>& samplers) {
    const spirv_cross::VariableID dummy = compiler.build_dummy_sampler_for_combined_images();
    compiler.build_combined_image_samplers();

    for (const spirv_cross::CombinedImageSampler& combined :
         compiler.get_combined_image_samplers()) {
        SamplerBinding binding;
        if (!slotOf(compiler, combined.image_id, kTextureSet, textureSlots, binding.textureSlot))
            return false;
        if (combined.sampler_id != dummy && !slotOf(compiler, combined.sampler_id, kSamplerSet,
                                                    kMaxSamplerSlots, binding.samplerSlot))
            return false;
        const auto& type = compiler.get_type_from_variable(combined.image_id);
        binding.array = type.image.arrayed;
        binding.cube = type.image.dim == spv::DimCube;
        binding.name = "stratusTexture" + std::to_string(binding.textureSlot) + "Sampler" +
                       std::to_string(binding.samplerSlot);
        compiler.set_name(combined.combined_id, binding.name);
        samplers.push_back(std::move(binding));
    }
    return true;
}

void nameVaryings(spirv_cross::CompilerGLSL& compiler,
                  const spirv_cross::SmallVector<spirv_cross::Resource>& varyings) {
    for (const spirv_cross::Resource& varying : varyings)
        compiler.set_name(varying.id, "stratusVarying" + std::to_string(compiler.get_decoration(
                                                             varying.id, spv::DecorationLocation)));
}

} // namespace

bool translate(const ShaderDesc& desc, bool es, uint32_t textureSlots, Translation& translation) {
    std::vector<uint32_t> words(desc.code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), desc.code.data(), words.size() * sizeof(uint32_t));
    const bool vertex = desc.stage == ShaderStage::Vertex;

    try {
        spirv_cross::CompilerGLSL compiler(std::move(words));
        compiler.set_entry_point(desc.entryPoint,
                                 vertex ? spv::ExecutionModelVertex : spv::ExecutionModelFragment);

        spirv_cross::CompilerGLSL::Options options = compiler.get_common_options();
        options.version = !es ? kDesktopVersion : kWebGl ? kWebGlVersion : kEsVersion;
        options.es = es;
        options.emit_push_constant_as_uniform_buffer = true;
        options.vertex.flip_vert_y = true;
        options.vertex.fixup_clipspace = true;
        options.fragment.default_float_precision = spirv_cross::CompilerGLSL::Options::Highp;
        options.fragment.default_int_precision = spirv_cross::CompilerGLSL::Options::Highp;
        compiler.set_common_options(options);

        const auto resources = compiler.get_shader_resources();
        if constexpr (kWebGl) {
            if (!resources.storage_buffers.empty() || !resources.storage_images.empty()) {
                logging::error("gl", "WebGL has no storage buffers or storage images");
                return false;
            }
            nameVaryings(compiler, vertex ? resources.stage_outputs : resources.stage_inputs);
        }
        if (!bindBuffers(compiler, resources, vertex ? "Vertex" : "Fragment") ||
            !combineSamplers(compiler, textureSlots, translation.samplers))
            return false;

        translation.source = compiler.compile();
    } catch (const spirv_cross::CompilerError& error) {
        logging::error("gl", "shader translation: %s", error.what());
        return false;
    }
    return true;
}

} // namespace stratus::opengl
