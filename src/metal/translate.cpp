#include "metal/translate.h"
#include "stratus/log.h"

#include <spirv_msl.hpp>

#include <algorithm>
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
    for (uint32_t slot = 0; slot < kMaxStorageTextureSlots; ++slot)
        addBinding(compiler, stage, kBufferSet, kMaxBufferSlots + slot,
                   kStorageTextureBase + slot);
    addBinding(compiler, stage, kBufferSet, kAccelerationStructureBinding,
               kAccelerationStructureIndex);
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot)
        addBinding(compiler, stage, kUniformSet, slot, kUniformBufferBase + slot);
    addBinding(compiler, stage, spirv_cross::kPushConstDescSet, spirv_cross::kPushConstBinding,
               kConstantBufferIndex);
}

bool collectMask(const spirv_cross::Compiler& compiler,
                 const spirv_cross::SmallVector<spirv_cross::Resource>& resources, uint32_t set,
                 uint32_t firstBinding, uint32_t slots, uint32_t& mask) {
    for (const spirv_cross::Resource& resource : resources) {
        const uint32_t binding = compiler.get_decoration(resource.id, spv::DecorationBinding);
        const uint32_t group = compiler.get_decoration(resource.id, spv::DecorationDescriptorSet);
        if (group == set && binding >= firstBinding && binding - firstBinding < slots) {
            mask |= 1u << (binding - firstBinding);
            continue;
        }
        logging::error("metal", "shader binding (%u, %u) is outside the binding layout", binding,
                       group);
        return false;
    }
    return true;
}

} // namespace

bool translate(const ShaderDesc& desc, bool ios, uint32_t textureSlots,
               uint32_t storageTextureSlots, bool rayQuery, Translation& translation) {
    std::vector<uint32_t> words(desc.code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), desc.code.data(), desc.code.size());

    try {
        spirv_cross::CompilerMSL compiler(std::move(words));
        const spv::ExecutionModel stage = desc.stage == ShaderStage::Vertex ? spv::ExecutionModelVertex
                                          : desc.stage == ShaderStage::Compute
                                              ? spv::ExecutionModelGLCompute
                                              : spv::ExecutionModelFragment;
        compiler.set_entry_point(desc.entryPoint, stage);

        spirv_cross::CompilerMSL::Options options;
        options.platform =
            ios ? spirv_cross::CompilerMSL::Options::iOS : spirv_cross::CompilerMSL::Options::macOS;
        if (__builtin_available(macOS 13.0, iOS 16.0, *))
            options.set_msl_version(3, 0);
        else
            options.set_msl_version(2, 4);
        compiler.set_msl_options(options);

        const spirv_cross::ShaderResources resources = compiler.get_shader_resources();
        ResourceMask used{};
        if (!collectMask(compiler, resources.separate_images, kTextureSet, 0, textureSlots,
                         used.textures) ||
            !collectMask(compiler, resources.separate_samplers, kSamplerSet, 0, kMaxSamplerSlots,
                         used.samplers) ||
            !collectMask(compiler, resources.storage_buffers, kBufferSet, 0, kMaxBufferSlots,
                         used.storageBuffers) ||
            !collectMask(compiler, resources.uniform_buffers, kUniformSet, 0, kMaxUniformSlots,
                         used.uniformBuffers))
            return false;

        if (!resources.sampled_images.empty()) {
            logging::error("metal", "shaders take separate textures and samplers");
            return false;
        }

        if (!resources.storage_images.empty()) {
            if (desc.stage != ShaderStage::Compute) {
                logging::error("metal", "only compute shaders take storage textures");
                return false;
            }
            if (!collectMask(compiler, resources.storage_images, kBufferSet, kMaxBufferSlots,
                             storageTextureSlots, used.storageTextures))
                return false;
        }

        if (!resources.acceleration_structures.empty()) {
            if (!rayQuery || desc.stage != ShaderStage::Compute) {
                logging::error("metal",
                               "ray query needs a compute shader on a device that supports it");
                return false;
            }
            uint32_t accelMask = 0;
            if (!collectMask(compiler, resources.acceleration_structures, kBufferSet,
                             kAccelerationStructureBinding, 1, accelMask))
                return false;
            used.accelerationStructure = accelMask != 0;
        }

        if (!resources.push_constant_buffers.empty()) {
            const auto& type =
                compiler.get_type(resources.push_constant_buffers.front().base_type_id);
            const size_t bytes = compiler.get_declared_struct_size(type);
            const size_t aligned = (bytes + 15) & ~size_t{15};
            used.constantBytes =
                static_cast<uint32_t>(std::clamp<size_t>(aligned, 16, kMaxConstantBytes));
        }
        addBindings(compiler, stage);
        compiler.add_header_line("#pragma clang diagnostic ignored \"-Wunused-const-variable\"");

        translation.source = compiler.compile();
        translation.entryPoint = compiler.get_cleansed_entry_point_name(desc.entryPoint, stage);
        translation.used = used;
        if (desc.stage == ShaderStage::Compute) {
            const uint32_t x = compiler.get_execution_mode_argument(spv::ExecutionModeLocalSize, 0);
            const uint32_t y = compiler.get_execution_mode_argument(spv::ExecutionModeLocalSize, 1);
            const uint32_t z = compiler.get_execution_mode_argument(spv::ExecutionModeLocalSize, 2);
            translation.localSizeX = x > 0 ? x : 1;
            translation.localSizeY = y > 0 ? y : 1;
            translation.localSizeZ = z > 0 ? z : 1;
        }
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
