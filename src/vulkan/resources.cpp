#include "device.h"
#include "stratus/log.h"
#include "vertex_layout.h"

#include <cstring>

namespace stratus::vulkan {
namespace {

constexpr std::array<VkBlendFactor, 10> kBlendFactors{
    VK_BLEND_FACTOR_ZERO,      VK_BLEND_FACTOR_ONE,
    VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
    VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
    VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA};

constexpr std::array<VkBlendOp, 5> kBlendOps{VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT,
                                             VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_MIN,
                                             VK_BLEND_OP_MAX};

constexpr std::array<VkCompareOp, 8> kCompareOps{VK_COMPARE_OP_NEVER,
                                                 VK_COMPARE_OP_LESS,
                                                 VK_COMPARE_OP_EQUAL,
                                                 VK_COMPARE_OP_LESS_OR_EQUAL,
                                                 VK_COMPARE_OP_GREATER,
                                                 VK_COMPARE_OP_NOT_EQUAL,
                                                 VK_COMPARE_OP_GREATER_OR_EQUAL,
                                                 VK_COMPARE_OP_ALWAYS};

constexpr std::array<VkStencilOp, 6> kStencilOps{VK_STENCIL_OP_KEEP,
                                                 VK_STENCIL_OP_ZERO,
                                                 VK_STENCIL_OP_REPLACE,
                                                 VK_STENCIL_OP_INCREMENT_AND_CLAMP,
                                                 VK_STENCIL_OP_DECREMENT_AND_CLAMP,
                                                 VK_STENCIL_OP_INVERT};

constexpr std::array<VkPrimitiveTopology, 5> kTopologies{
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
    VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
    VK_PRIMITIVE_TOPOLOGY_POINT_LIST};

constexpr std::array<VkCullModeFlags, 3> kCullModes{VK_CULL_MODE_NONE, VK_CULL_MODE_FRONT_BIT,
                                                    VK_CULL_MODE_BACK_BIT};

VkColorComponentFlags colorComponents(uint8_t mask) {
    VkColorComponentFlags components = 0;
    if (mask & kColorRed) components |= VK_COLOR_COMPONENT_R_BIT;
    if (mask & kColorGreen) components |= VK_COLOR_COMPONENT_G_BIT;
    if (mask & kColorBlue) components |= VK_COLOR_COMPONENT_B_BIT;
    if (mask & kColorAlpha) components |= VK_COLOR_COMPONENT_A_BIT;
    return components;
}

template <typename Table, typename Value> auto lookup(const Table& table, Value value) {
    return table[static_cast<size_t>(value)];
}

VkFormat vertexFormat(VertexFormat format) {
    switch (format) {
        case VertexFormat::Float: return VK_FORMAT_R32_SFLOAT;
        case VertexFormat::Float2: return VK_FORMAT_R32G32_SFLOAT;
        case VertexFormat::Float3: return VK_FORMAT_R32G32B32_SFLOAT;
        case VertexFormat::Float4: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case VertexFormat::UByte4Norm: return VK_FORMAT_R8G8B8A8_UNORM;
        case VertexFormat::UInt: return VK_FORMAT_R32_UINT;
        case VertexFormat::Byte4Norm: return VK_FORMAT_R8G8B8A8_SNORM;
    }
    return VK_FORMAT_UNDEFINED;
}

} // namespace

BufferHandle VulkanDevice::allocateBuffer(size_t size, BufferUsage usage, bool transient,
                                          bool staging) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage == BufferUsage::Vertex    ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                       : usage == BufferUsage::Index   ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                       : usage == BufferUsage::Uniform ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                                                       : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (staging) bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = transient && usage == BufferUsage::Uniform
                               ? VMA_MEMORY_USAGE_AUTO_PREFER_HOST
                               : VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    allocationInfo.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT;

    Buffer buffer;
    buffer.usage = usage;
    buffer.size = size;
    buffer.transient = transient;
    VmaAllocationInfo allocated{};
    if (!check(vmaCreateBuffer(m_allocator, &bufferInfo, &allocationInfo, &buffer.handle,
                               &buffer.allocation, &allocated),
               "vmaCreateBuffer"))
        return {};
    buffer.mapped = static_cast<std::byte*>(allocated.pMappedData);
    VkMemoryPropertyFlags properties = 0;
    vmaGetAllocationMemoryProperties(m_allocator, buffer.allocation, &properties);
    buffer.coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    return {m_buffers.insert(std::move(buffer))};
}

BufferHandle VulkanDevice::makeBuffer(const BufferDesc& desc) {
    const std::lock_guard lock(m_mutex);
    if (desc.data.empty()) {
        logging::error("vk", "buffer is empty");
        return {};
    }
    const BufferHandle handle = allocateBuffer(desc.data.size(), desc.usage, false);
    if (!handle) return {};
    if (!writeMapped(*m_buffers.find(handle.id), 0, desc.data)) {
        destroy(handle);
        return {};
    }
    return handle;
}

bool VulkanDevice::updateBuffer(BufferHandle buffer, uint32_t offset,
                                std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_buffers.find(buffer.id);
    if (!found || found->transient || data.empty() || offset > found->size ||
        data.size() > found->size - offset) {
        logging::error("vk", "buffer update is out of range");
        return false;
    }
    return writeMapped(*found, offset, data);
}

bool VulkanDevice::writeMapped(const Buffer& buffer, size_t offset,
                               std::span<const std::byte> data) {
    std::memcpy(buffer.mapped + offset, data.data(), data.size());
    return buffer.coherent ||
           check(vmaFlushAllocation(m_allocator, buffer.allocation, offset, data.size()),
                 "vmaFlushAllocation");
}

BufferSlice VulkanDevice::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    if (!m_recording || data.empty()) {
        logging::error("vk", "transient data needs a frame and at least one byte");
        return {};
    }
    const size_t padding = usage == BufferUsage::Uniform ? m_maxUniformRange : 0;
    const BufferSlice slice =
        m_transient[m_frameIndex].reserve(usage, data.size(), [&](size_t capacity) {
            const std::lock_guard lock(m_mutex);
            return allocateBuffer(capacity + padding, usage, true);
        });
    if (!slice) return {};
    const Buffer& buffer = *m_buffers.find(slice.buffer.id);
    if (!writeMapped(buffer, slice.offset, data)) return {};
    return slice;
}

void VulkanDevice::destroy(BufferHandle buffer) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_buffers.find(buffer.id);
    if (!found || found->transient) return;
    retire([this, gone = *found] { vmaDestroyBuffer(m_allocator, gone.handle, gone.allocation); });
    m_buffers.erase(buffer.id);
}

ShaderHandle VulkanDevice::createShader(const ShaderDesc& desc) {
    const std::lock_guard lock(m_mutex);
    if (desc.code.empty() || desc.code.size() % sizeof(uint32_t) != 0) {
        logging::error("vk", "shader code is not SPIR-V");
        return {};
    }
    std::vector<uint32_t> words(desc.code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), desc.code.data(), desc.code.size());
    bool tracesRays = false;
    uint32_t uniformSlots = 1;
    if (!insideSlots(words, tracesRays, uniformSlots)) return {};

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = desc.code.size();
    info.pCode = words.data();

    Shader shader{VK_NULL_HANDLE, desc.stage, desc.entryPoint, tracesRays, uniformSlots};
    if (!check(vkCreateShaderModule(m_device.device, &info, nullptr, &shader.module),
               "vkCreateShaderModule"))
        return {};

    return {m_shaders.insert(std::move(shader))};
}

PipelineHandle VulkanDevice::makePipeline(const PipelineDesc& desc) {
    const std::shared_lock shaders(m_shaderMutex);
    std::unique_lock lock(m_mutex);
    const auto* vertex = m_shaders.find(desc.vertex.id);
    const auto* fragment = m_shaders.find(desc.fragment.id);
    if (!vertex || !fragment || vertex->stage != ShaderStage::Vertex ||
        fragment->stage != ShaderStage::Fragment) {
        logging::error("vk", "pipeline needs a vertex and a fragment shader");
        return {};
    }

    if (m_headless && !desc.colorFormat) {
        logging::error("vk", "a headless pipeline needs a color format");
        return {};
    }

    const Shader& vertexShader = *vertex;
    const Shader& fragmentShader = *fragment;

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertexShader.module;
    stages[0].pName = vertexShader.entryPoint.c_str();
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragmentShader.module;
    stages[1].pName = fragmentShader.entryPoint.c_str();

    PassLayout layout;
    if (!resolvePipelineLayout(desc, "vk", layout)) return {};
    if (!validSamples(desc.samples, m_sampleCounts, "vk")) return {};
    if (!desc.extraTargets.empty() && !m_hasIndependentBlend) {
        logging::error("vk", "this adapter cannot use several color targets");
        return {};
    }
    if (desc.fill == FillMode::Wireframe && !m_hasWireframe) {
        logging::error("vk", "this adapter cannot draw wireframes");
        return {};
    }
    if (!validVertexLayout(desc)) {
        logging::error("vk", "pipeline vertex layout is invalid");
        return {};
    }
    std::vector<VkVertexInputBindingDescription> bindings;
    for (uint32_t slot = 0; slot < desc.vertexBuffers.size(); ++slot) {
        const VertexBufferLayout& layout = desc.vertexBuffers[slot];
        bindings.push_back(
            {slot, layout.stride,
             layout.perInstance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX});
    }
    std::vector<VkVertexInputAttributeDescription> attributes;
    for (const VertexAttribute& attribute : desc.attributes)
        attributes.push_back({attribute.location, attribute.buffer, vertexFormat(attribute.format),
                              attribute.offset});

    const VkFormat windowFormat = m_swapchain.image_format;
    lock.unlock();

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = static_cast<uint32_t>(bindings.size());
    vertexInput.pVertexBindingDescriptions = bindings.data();
    vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size());
    vertexInput.pVertexAttributeDescriptions = attributes.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = lookup(kTopologies, desc.topology);

    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode =
        desc.fill == FillMode::Wireframe ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    raster.cullMode = lookup(kCullModes, desc.cull);
    raster.depthClampEnable = !desc.depthClip && m_hasDepthClamp ? VK_TRUE : VK_FALSE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.depthBiasEnable = desc.depth.bias != 0.0f || desc.depth.slopeBias != 0.0f;
    raster.depthBiasConstantFactor = desc.depth.bias;
    raster.depthBiasSlopeFactor = desc.depth.slopeBias;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = static_cast<VkSampleCountFlagBits>(desc.samples);

    const auto attachment = [](const BlendState& state, uint8_t writeMask) {
        VkPipelineColorBlendAttachmentState result{};
        result.blendEnable = state.enabled;
        result.srcColorBlendFactor = lookup(kBlendFactors, state.srcColor);
        result.dstColorBlendFactor = lookup(kBlendFactors, state.dstColor);
        result.colorBlendOp = lookup(kBlendOps, state.colorOp);
        result.srcAlphaBlendFactor = lookup(kBlendFactors, state.srcAlpha);
        result.dstAlphaBlendFactor = lookup(kBlendFactors, state.dstAlpha);
        result.alphaBlendOp = lookup(kBlendOps, state.alphaOp);
        result.colorWriteMask = colorComponents(writeMask);
        return result;
    };
    std::vector<VkPipelineColorBlendAttachmentState> blends{
        attachment(desc.blend, desc.colorWriteMask)};
    for (const ColorTarget& target : desc.extraTargets)
        blends.push_back(attachment(target.blend, target.writeMask));

    VkStencilOpState stencil{};
    stencil.failOp = lookup(kStencilOps, desc.stencil.fail);
    stencil.passOp = lookup(kStencilOps, desc.stencil.pass);
    stencil.depthFailOp = lookup(kStencilOps, desc.stencil.depthFail);
    stencil.compareOp = lookup(kCompareOps, desc.stencil.compare);
    stencil.compareMask = desc.stencil.readMask;
    stencil.writeMask = desc.stencil.writeMask;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = desc.depth.test;
    depthStencil.depthWriteEnable = desc.depth.write;
    depthStencil.depthCompareOp = lookup(kCompareOps, desc.depth.compare);
    depthStencil.stencilTestEnable = desc.stencil.enabled;
    depthStencil.front = stencil;
    depthStencil.back = stencil;

    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = static_cast<uint32_t>(blends.size());
    blend.pAttachments = blends.data();

    const std::array<VkDynamicState, 3> dynamicStates{
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamic.pDynamicStates = dynamicStates.data();

    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    std::array<VkFormat, kMaxColorTargets> colorFormats{};
    for (uint32_t i = 0; i < layout.colorCount; ++i)
        colorFormats[i] = layout.window ? windowFormat : textureFormat(layout.colors[i]);
    rendering.colorAttachmentCount = layout.colorCount;
    rendering.pColorAttachmentFormats = colorFormats.data();
    if (layout.hasDepth) {
        rendering.depthAttachmentFormat = depthFormatFor(layout.depth);
        if (depthAspects(rendering.depthAttachmentFormat) & VK_IMAGE_ASPECT_STENCIL_BIT)
            rendering.stencilAttachmentFormat = rendering.depthAttachmentFormat;
    }

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = static_cast<uint32_t>(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &inputAssembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pColorBlendState = &blend;
    info.pDepthStencilState = &depthStencil;
    info.pDynamicState = &dynamic;
    const uint32_t uniformSlots = std::max(vertexShader.uniformSlots, fragmentShader.uniformSlots);
    info.layout = m_pipelineLayouts[uniformSlots - 1];

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!check(vkCreateGraphicsPipelines(m_device.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                         &pipeline),
               "vkCreateGraphicsPipelines"))
        return {};

    lock.lock();
    return {m_pipelines.insert(
        Pipeline{pipeline, layout, vertexSlots(desc), false, false, uniformSlots})};
}

PipelineHandle VulkanDevice::makeComputePipeline(const ComputePipelineDesc& desc) {
    const std::shared_lock shaders(m_shaderMutex);
    std::unique_lock lock(m_mutex);
    const auto* found = m_shaders.find(desc.shader.id);
    if (!m_hasCompute || !found || found->stage != ShaderStage::Compute) {
        logging::error("vk", "a compute pipeline needs a compute shader and a capable adapter");
        return {};
    }
    const Shader& shader = *found;
    lock.unlock();

    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = shader.module;
    info.stage.pName = shader.entryPoint.c_str();
    info.layout = m_pipelineLayouts[shader.uniformSlots - 1];

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!check(
            vkCreateComputePipelines(m_device.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
            "vkCreateComputePipelines"))
        return {};

    lock.lock();
    return {m_pipelines.insert(
        Pipeline{pipeline, {}, 0, true, shader.tracesRays, shader.uniformSlots})};
}

void VulkanDevice::destroy(ShaderHandle shader) {
    const std::unique_lock shaders(m_shaderMutex);
    const std::lock_guard lock(m_mutex);
    const auto* found = m_shaders.find(shader.id);
    if (!found) return;
    vkDestroyShaderModule(m_device.device, found->module, nullptr);
    m_shaders.erase(shader.id);
}

void VulkanDevice::destroy(PipelineHandle pipeline) {
    const std::lock_guard lock(m_mutex);
    const auto* found = m_pipelines.find(pipeline.id);
    if (!found) return;
    retire([this, gone = found->handle] { vkDestroyPipeline(m_device.device, gone, nullptr); });
    m_pipelines.erase(pipeline.id);
}

} // namespace stratus::vulkan
