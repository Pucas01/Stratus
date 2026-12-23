#include "device.h"

#include <cstdio>
#include <cstring>

namespace stratus::vulkan {

BufferHandle VulkanDevice::createBuffer(const BufferDesc& desc) {
    if (desc.data.empty() || m_buffers.size() >= kMaxBuffers) {
        std::fprintf(stderr, "[stratus] buffer is empty or the buffer limit was reached\n");
        return {};
    }

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = desc.data.size();
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

    Buffer buffer;
    if (!check(vmaCreateBuffer(m_allocator, &bufferInfo, &allocationInfo, &buffer.handle,
                               &buffer.allocation, nullptr),
               "vmaCreateBuffer"))
        return {};

    VkDescriptorSetAllocateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    setInfo.descriptorPool = m_descriptorPool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &m_setLayout;
    if (!check(vmaCopyMemoryToAllocation(m_allocator, desc.data.data(), buffer.allocation, 0,
                                         desc.data.size()),
               "vmaCopyMemoryToAllocation") ||
        !check(vkAllocateDescriptorSets(m_device.device, &setInfo, &buffer.set),
               "vkAllocateDescriptorSets")) {
        vmaDestroyBuffer(m_allocator, buffer.handle, buffer.allocation);
        return {};
    }

    const VkDescriptorBufferInfo range{buffer.handle, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = buffer.set;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &range;
    vkUpdateDescriptorSets(m_device.device, 1, &write, 0, nullptr);

    const uint32_t id = m_nextId++;
    m_buffers.emplace(id, buffer);
    return {id};
}

void VulkanDevice::destroy(BufferHandle buffer) {
    auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end()) return;
    vkDeviceWaitIdle(m_device.device);
    vkFreeDescriptorSets(m_device.device, m_descriptorPool, 1, &found->second.set);
    vmaDestroyBuffer(m_allocator, found->second.handle, found->second.allocation);
    m_buffers.erase(found);
}

ShaderHandle VulkanDevice::createShader(const ShaderDesc& desc) {
    if (desc.code.empty() || desc.code.size() % sizeof(uint32_t) != 0) {
        std::fprintf(stderr, "[stratus] shader code is not SPIR-V\n");
        return {};
    }
    std::vector<uint32_t> words(desc.code.size() / sizeof(uint32_t));
    std::memcpy(words.data(), desc.code.data(), desc.code.size());

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = desc.code.size();
    info.pCode = words.data();

    Shader shader{VK_NULL_HANDLE, desc.stage, desc.entryPoint};
    if (!check(vkCreateShaderModule(m_device.device, &info, nullptr, &shader.module),
               "vkCreateShaderModule"))
        return {};

    const uint32_t id = m_nextId++;
    m_shaders.emplace(id, std::move(shader));
    return {id};
}

PipelineHandle VulkanDevice::createPipeline(const PipelineDesc& desc) {
    auto vertex = m_shaders.find(desc.vertex.id);
    auto fragment = m_shaders.find(desc.fragment.id);
    if (vertex == m_shaders.end() || fragment == m_shaders.end() ||
        vertex->second.stage != ShaderStage::Vertex ||
        fragment->second.stage != ShaderStage::Fragment) {
        std::fprintf(stderr, "[stratus] pipeline needs a vertex and a fragment shader\n");
        return {};
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex->second.module;
    stages[0].pName = vertex->second.entryPoint.c_str();
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment->second.module;
    stages[1].pName = fragment->second.entryPoint.c_str();

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &blendAttachment;

    const std::array<VkDynamicState, 2> dynamicStates{VK_DYNAMIC_STATE_VIEWPORT,
                                                      VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamic.pDynamicStates = dynamicStates.data();

    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &m_swapchain.image_format;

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
    info.pDynamicState = &dynamic;
    info.layout = m_pipelineLayout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!check(vkCreateGraphicsPipelines(m_device.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                         &pipeline),
               "vkCreateGraphicsPipelines"))
        return {};

    const uint32_t id = m_nextId++;
    m_pipelines.emplace(id, pipeline);
    return {id};
}

void VulkanDevice::destroy(ShaderHandle shader) {
    auto found = m_shaders.find(shader.id);
    if (found == m_shaders.end()) return;
    vkDestroyShaderModule(m_device.device, found->second.module, nullptr);
    m_shaders.erase(found);
}

void VulkanDevice::destroy(PipelineHandle pipeline) {
    auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    vkDeviceWaitIdle(m_device.device);
    vkDestroyPipeline(m_device.device, found->second, nullptr);
    m_pipelines.erase(found);
}

} // namespace stratus::vulkan
