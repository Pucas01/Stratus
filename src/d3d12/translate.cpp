#include "d3d12/translate.h"
#include "d3d12/lower.h"
#include "stratus/log.h"

#include <spirv_hlsl.hpp>

#include <cstring>
#include <vector>

namespace stratus::d3d12 {
namespace {

constexpr uint32_t kShaderModel = 51;

void addBindings(spirv_cross::CompilerHLSL& compiler, spv::ExecutionModel stage, uint32_t set,
                 uint32_t slots) {
    for (uint32_t slot = 0; slot < slots; ++slot) {
        spirv_cross::HLSLResourceBinding resource;
        resource.stage = stage;
        resource.desc_set = set;
        resource.binding = slot;
        resource.cbv = {set, slot};
        resource.srv = {set, slot};
        resource.uav = {set, slot};
        resource.sampler = {set, slot};
        compiler.add_hlsl_resource_binding(resource);
    }
}

bool insideLayout(const spirv_cross::Compiler& compiler,
                  const spirv_cross::SmallVector<spirv_cross::Resource>& resources, uint32_t set,
                  uint32_t slots) {
    for (const spirv_cross::Resource& resource : resources) {
        const uint32_t binding = compiler.get_decoration(resource.id, spv::DecorationBinding);
        const uint32_t group = compiler.get_decoration(resource.id, spv::DecorationDescriptorSet);
        if (group == set && binding < slots) continue;
        logging::error("d3d12", "shader binding (%u, %u) is outside the binding layout", binding,
                       group);
        return false;
    }
    return true;
}

} // namespace

bool translate(const ShaderDesc& desc, const DeviceLimits& limits, std::string& source) {
    std::vector<uint32_t> words(desc.code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), desc.code.data(), desc.code.size());

    lowerDynamicVectorStores(words);

    try {
        spirv_cross::CompilerHLSL compiler(std::move(words));
        const bool compute = desc.stage == ShaderStage::Compute;
        const spv::ExecutionModel stage = compute ? spv::ExecutionModelGLCompute
                                          : desc.stage == ShaderStage::Vertex
                                              ? spv::ExecutionModelVertex
                                              : spv::ExecutionModelFragment;
        compiler.set_entry_point(desc.entryPoint, stage);

        spirv_cross::CompilerHLSL::Options options;
        options.shader_model = kShaderModel;
        options.point_size_compat = true;
        options.support_nonzero_base_vertex_base_instance = true;
        compiler.set_hlsl_options(options);

        const spirv_cross::ShaderResources resources = compiler.get_shader_resources();
        if (!insideLayout(compiler, resources.separate_images, kTextureSpace,
                          limits.textureSlots) ||
            !insideLayout(compiler, resources.separate_samplers, kSamplerSpace, kMaxSamplerSlots) ||
            !insideLayout(compiler, resources.storage_buffers, kStorageSpace, kMaxBufferSlots) ||
            !insideLayout(compiler, resources.uniform_buffers, kUniformSpace, kMaxUniformSlots))
            return false;
        if (!resources.sampled_images.empty()) {
            logging::error("d3d12", "shaders take separate textures and samplers");
            return false;
        }
        for (const spirv_cross::Resource& image : resources.storage_images) {
            const uint32_t binding = compiler.get_decoration(image.id, spv::DecorationBinding);
            const uint32_t group = compiler.get_decoration(image.id, spv::DecorationDescriptorSet);
            if (compute && group == kStorageSpace && binding >= kMaxBufferSlots &&
                binding < kMaxBufferSlots + limits.storageTextureSlots)
                continue;
            logging::error("d3d12", "shader binding (%u, %u) is outside the binding layout",
                           binding, group);
            return false;
        }
        for (const spirv_cross::Resource& buffer : resources.storage_buffers) {
            if (compute) break;
            if (compiler.get_buffer_block_flags(buffer.id).get(spv::DecorationNonWritable))
                continue;
            logging::error("d3d12", "storage buffers are read only");
            return false;
        }

        addBindings(compiler, stage, kTextureSpace, kMaxTextureSlots);
        addBindings(compiler, stage, kSamplerSpace, kMaxSamplerSlots);
        addBindings(compiler, stage, kStorageSpace,
                    compute ? kMaxBufferSlots + kMaxStorageTextureSlots : kMaxBufferSlots);
        for (uint32_t slot = 0; compute && slot < kMaxBufferSlots; ++slot)
            compiler.set_hlsl_force_storage_buffer_as_uav(kStorageSpace, slot);
        addBindings(compiler, stage, kUniformSpace, kMaxUniformSlots);
        spirv_cross::HLSLResourceBinding constants;
        constants.stage = stage;
        constants.desc_set = spirv_cross::ResourceBindingPushConstantDescriptorSet;
        constants.binding = spirv_cross::ResourceBindingPushConstantBinding;
        constants.cbv = {kConstantSpace, 0};
        compiler.add_hlsl_resource_binding(constants);
        compiler.set_hlsl_aux_buffer_binding(spirv_cross::HLSL_AUX_BINDING_BASE_VERTEX_INSTANCE, 0,
                                             kVertexInfoSpace);

        source = compiler.compile();
    } catch (const spirv_cross::CompilerError& error) {
        logging::error("d3d12", "shader translation: %s", error.what());
        return false;
    }
    return true;
}

} // namespace stratus::d3d12
