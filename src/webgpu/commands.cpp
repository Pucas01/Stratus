#include "stratus/log.h"
#include "webgpu/device.h"

#include <algorithm>
#include <cstring>

namespace stratus::webgpu {
namespace {

constexpr size_t kMaxCachedBindGroups = 16384;

constexpr const char* kBlitShader = R"(
struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var sourceSampler: sampler;
@group(0) @binding(2) var<uniform> area: vec4<f32>;
@vertex fn vsMain(@builtin(vertex_index) vertex: u32) -> Varyings {
    let corner = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    var output: Varyings;
    output.position = vec4<f32>(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
    output.uv = area.xy + corner * area.zw;
    return output;
}
@fragment fn psMain(input: Varyings) -> @location(0) vec4<f32> {
    return textureSampleLevel(source, sourceSampler, input.uv, 0.0);
}
)";

} // namespace

void WebGPUDevice::beginRenderPass(const RenderPassDesc& desc) {
    m_setGroups.fill(nullptr);
    m_setVertices.fill({});
    m_setIndex = {};
    if (!m_encoder || m_pass) {
        logging::error("webgpu", "a render pass starts inside a frame, outside another pass");
        return;
    }
    std::array<WGPURenderPassColorAttachment, kMaxColorTargets> colors{};
    PassLayout layout;
    m_targets.clear();
    m_depthTarget = 0;

    const auto attach = [&](uint32_t index, WGPUTextureView target) {
        colors[index] = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        colors[index].view = target;
        colors[index].loadOp = desc.clear ? WGPULoadOp_Clear : WGPULoadOp_Load;
        colors[index].storeOp = WGPUStoreOp_Store;
        colors[index].clearValue = {desc.clearColor.r, desc.clearColor.g, desc.clearColor.b,
                                    desc.clearColor.a};
    };

    const auto found = m_textures.find(desc.target.id);
    if (found != m_textures.end() && found->second.attachment) {
        const Texture& first = found->second;
        m_passWidth = first.shape.width;
        m_passHeight = first.shape.height;
        layout.window = false;
        layout.colors[0] = first.shape.format;
        layout.samples = first.shape.samples;
        attach(0, first.attachment);
        m_targets.push_back(desc.target.id);
        if (desc.extraTargets.size() >= kMaxColorTargets) {
            logging::error("webgpu", "too many color targets");
            return;
        }
        for (const TextureHandle handle : desc.extraTargets) {
            const auto extra = m_textures.find(handle.id);
            if (extra == m_textures.end() || !extra->second.attachment ||
                extra->second.shape.width != first.shape.width ||
                extra->second.shape.height != first.shape.height || isTarget(handle.id)) {
                logging::error("webgpu",
                               "color targets must be different render targets of one size");
                return;
            }
            attach(layout.colorCount, extra->second.attachment);
            layout.colors[layout.colorCount++] = extra->second.shape.format;
            m_targets.push_back(handle.id);
        }
        const auto resolve = m_textures.find(desc.resolveTarget.id);
        if (resolve != m_textures.end() && resolve->second.attachment &&
            canResolve(first.shape, resolve->second.shape, "webgpu")) {
            colors[0].resolveTarget = resolve->second.attachment;
            m_targets.push_back(desc.resolveTarget.id);
        }
    } else {
        if (desc.target || m_headless) {
            logging::error("webgpu", "that is not a render target");
            return;
        }
        const WGPUTextureView window = surfaceView();
        if (!window) return;
        m_passWidth = m_width;
        m_passHeight = m_height;
        attach(0, window);
    }

    WGPURenderPassDepthStencilAttachment depth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
    const auto depthFound = m_textures.find(desc.depthStencil.id);
    if (depthFound != m_textures.end() && depthFound->second.attachment &&
        isDepth(depthFound->second.shape.format)) {
        const WGPULoadOp load = desc.clearDepthStencil ? WGPULoadOp_Clear : WGPULoadOp_Load;
        depth.view = depthFound->second.attachment;
        depth.depthLoadOp = load;
        depth.depthStoreOp = WGPUStoreOp_Store;
        depth.depthClearValue = desc.clearDepth;
        if (depthFound->second.shape.format == TextureFormat::DepthStencil) {
            depth.stencilLoadOp = load;
            depth.stencilStoreOp = WGPUStoreOp_Store;
            depth.stencilClearValue = desc.clearStencil;
        }
        layout.hasDepth = true;
        layout.depth = depthFound->second.shape.format;
        m_depthTarget = desc.depthStencil.id;
    }

    WGPURenderPassDescriptor descriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    descriptor.colorAttachmentCount = layout.colorCount;
    descriptor.colorAttachments = colors.data();
    if (layout.hasDepth) descriptor.depthStencilAttachment = &depth;
    m_pass = wgpuCommandEncoderBeginRenderPass(m_encoder, &descriptor);
    m_passLayout = layout;
    m_pipeline = 0;
    m_applied = nullptr;
    m_dirty = true;
}

void WebGPUDevice::endRenderPass() {
    if (!m_pass) return;
    for (; m_groupsInPass > 0; --m_groupsInPass)
        wgpuRenderPassEncoderPopDebugGroup(m_pass);
    wgpuRenderPassEncoderEnd(m_pass);
    wgpuRenderPassEncoderRelease(m_pass);
    m_pass = nullptr;
    m_targets.clear();
    m_depthTarget = 0;
}

void WebGPUDevice::pushGroup(const char* name) {
    if (m_pass) {
        wgpuRenderPassEncoderPushDebugGroup(m_pass, view(name));
        ++m_groupsInPass;
    } else if (m_encoder) {
        wgpuCommandEncoderPushDebugGroup(m_encoder, view(name));
        ++m_groupsOutside;
    }
}

void WebGPUDevice::popGroup() {
    if (m_pass && m_groupsInPass) {
        wgpuRenderPassEncoderPopDebugGroup(m_pass);
        --m_groupsInPass;
    } else if (!m_pass && m_encoder && m_groupsOutside) {
        wgpuCommandEncoderPopDebugGroup(m_encoder);
        --m_groupsOutside;
    }
}

void WebGPUDevice::setPipeline(PipelineHandle pipeline) {
    const auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    if (!(found->second.layout == m_passLayout)) {
        logging::error("webgpu", "pipeline attachments do not match the render pass");
        m_pipeline = 0;
        return;
    }
    m_pipeline = pipeline.id;
    m_dirty = true;
}

void WebGPUDevice::setTexture(uint32_t slot, TextureHandle texture) {
    if (slot >= m_limits.textureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    m_dirty = true;
}

void WebGPUDevice::setSampler(uint32_t slot, SamplerHandle sampler) {
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    m_dirty = true;
}

void WebGPUDevice::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxBufferSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("webgpu", "storage buffer offset is out of range or not aligned");
        return;
    }
    m_boundBuffers[slot] = {buffer.id, offset};
    m_dirty = true;
}

void WebGPUDevice::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxUniformSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("webgpu", "uniform buffer offset is out of range or not aligned");
        return;
    }
    m_boundUniforms[slot] = {buffer.id, offset};
    m_dirty = true;
}

void WebGPUDevice::setConstants(std::span<const std::byte> data) {
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    std::memcpy(m_constants.data(), data.data(), data.size());
    m_constantsDirty = true;
    m_dirty = true;
}

void WebGPUDevice::setStencilReference(uint8_t reference) {
    if (m_pass) wgpuRenderPassEncoderSetStencilReference(m_pass, reference);
}

void WebGPUDevice::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxVertexBuffers) {
        logging::error("webgpu", "vertex buffer slot is out of range");
        return;
    }
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.usage != BufferUsage::Vertex) {
        logging::error("webgpu", "that buffer is not a vertex buffer");
        m_vertexBindings[slot] = {};
        return;
    }
    m_vertexBindings[slot] = {buffer.id, offset};
}

void WebGPUDevice::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.usage != BufferUsage::Index) {
        logging::error("webgpu", "that buffer is not an index buffer");
        m_indexBinding = {};
        return;
    }
    m_indexBinding = {buffer.id, offset};
    m_indexType = type;
}

void WebGPUDevice::setViewport(const Viewport& viewport) {
    if (!m_pass || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    wgpuRenderPassEncoderSetViewport(m_pass, viewport.x, viewport.y, viewport.width,
                                     viewport.height, viewport.minDepth, viewport.maxDepth);
}

void WebGPUDevice::setScissor(const Rect& scissor) {
    if (!m_pass) return;
    const auto clamp = [](int64_t value, uint32_t limit) {
        return static_cast<uint32_t>(std::clamp<int64_t>(value, 0, limit));
    };
    const uint32_t left = clamp(scissor.x, m_passWidth);
    const uint32_t top = clamp(scissor.y, m_passHeight);
    const uint32_t right = clamp(int64_t{scissor.x} + scissor.width, m_passWidth);
    const uint32_t bottom = clamp(int64_t{scissor.y} + scissor.height, m_passHeight);
    wgpuRenderPassEncoderSetScissorRect(m_pass, left, top, right - left, bottom - top);
}

bool WebGPUDevice::isTarget(uint32_t texture) const {
    return texture != 0 &&
           (texture == m_depthTarget || std::ranges::find(m_targets, texture) != m_targets.end());
}

uint32_t WebGPUDevice::unfilterableMask(const Pipeline& pipeline) const {
    uint32_t mask = 0;
    for (const Binding& binding : pipeline.bindings) {
        if (binding.kind != BindingKind::Texture ||
            binding.sampleType != WGPUTextureSampleType_Float)
            continue;
        const uint32_t id = m_boundTextures[binding.slot];
        const auto found = m_textures.find(id);
        if (found == m_textures.end() || isTarget(id)) continue;
        const TextureFormat format = found->second.shape.format;
        if (isDepth(format) ||
            (!m_hasFloatFilter && !isFilterable(format) && format != TextureFormat::R32Uint))
            mask |= 1u << binding.slot;
    }
    return mask;
}

void WebGPUDevice::forgetBindGroups() {
    for (const auto& [key, group] : m_bindGroups)
        wgpuBindGroupRelease(group);
    m_bindGroups.clear();
    m_setGroups.fill(nullptr);
    m_setVertices.fill({});
    m_setIndex = {};
}

bool WebGPUDevice::bindGroups(const Pipeline& pipeline, const Variant& variant) {
    uint32_t nearestSamplers = 0;
    const uint32_t mask = unfilterableMask(pipeline);
    for (const Binding& binding : pipeline.bindings)
        if (binding.kind == BindingKind::Texture && (mask & (1u << binding.slot)))
            nearestSamplers |= binding.samplerMask;

    for (uint32_t group = 0; group < kBindGroups; ++group) {
        std::vector<WGPUBindGroupEntry> entries;
        for (const Binding& binding : pipeline.bindings) {
            if (binding.group != group) continue;
            WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
            entry.binding = binding.slot;
            const auto buffer = [&](Bound bound, BufferUsage usage, BufferHandle fallback) {
                auto found = m_buffers.find(bound.id);
                if (found == m_buffers.end() || found->second.usage != usage) {
                    found = m_buffers.find(fallback.id);
                    bound.offset = 0;
                }
                entry.buffer = found->second.handle;
                entry.offset = bound.offset;
                entry.size = found->second.size - bound.offset;
                if (usage == BufferUsage::Uniform)
                    entry.size = std::min<uint64_t>(entry.size, m_limits.maxUniformBytes);
            };
            switch (binding.kind) {
                case BindingKind::Texture: {
                    auto found = m_textures.find(m_boundTextures[binding.slot]);
                    if (found == m_textures.end() || isTarget(found->first) ||
                        found->second.dimension != binding.dimension ||
                        found->second.shape.samples != 1)
                        found =
                            m_textures.find(binding.dimension == WGPUTextureViewDimension_Cube
                                                ? m_defaultTextureCube.id
                                            : binding.dimension == WGPUTextureViewDimension_2DArray
                                                ? m_defaultTextureArray.id
                                                : m_defaultTexture.id);
                    entry.textureView = found->second.view;
                    break;
                }
                case BindingKind::Sampler: {
                    const uint32_t id =
                        binding.slot < kMaxSamplerSlots ? m_boundSamplers[binding.slot] : 0;
                    auto found = m_samplers.find(id);
                    if (found == m_samplers.end()) found = m_samplers.find(m_defaultSampler.id);
                    if (nearestSamplers & (1u << binding.slot))
                        found = m_samplers.find(m_nearestSampler.id);
                    entry.sampler = found->second;
                    break;
                }
                case BindingKind::Uniform:
                    if (binding.slot == kConstantsBinding) {
                        const auto found = m_buffers.find(m_constantSlice.buffer.id);
                        entry.buffer = found->second.handle;
                        entry.offset = m_constantSlice.offset;
                        entry.size = kMaxConstantBytes;
                    } else {
                        buffer(m_boundUniforms[binding.slot], BufferUsage::Uniform,
                               m_defaultUniform);
                    }
                    break;
                case BindingKind::ReadStorage:
                case BindingKind::Storage:
                    buffer(m_boundBuffers[binding.slot], BufferUsage::Storage, m_defaultBuffer);
                    break;
            }
            entries.push_back(entry);
        }
        std::string key;
        const auto append = [&key](const auto& value) {
            key.append(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        append(variant.groups[group]);
        for (const WGPUBindGroupEntry& entry : entries) {
            append(entry.buffer);
            append(entry.offset);
            append(entry.size);
            append(entry.sampler);
            append(entry.textureView);
        }
        auto cached = m_bindGroups.find(key);
        if (cached == m_bindGroups.end()) {
            if (m_bindGroups.size() >= kMaxCachedBindGroups) forgetBindGroups();
            WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
            descriptor.layout = variant.groups[group];
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            cached = m_bindGroups
                         .emplace(std::move(key), wgpuDeviceCreateBindGroup(m_device, &descriptor))
                         .first;
        }
        if (m_setGroups[group] == cached->second) continue;
        m_setGroups[group] = cached->second;
        wgpuRenderPassEncoderSetBindGroup(m_pass, group, cached->second, 0, nullptr);
    }
    return true;
}

bool WebGPUDevice::prepareDraw() {
    const auto found = m_pipelines.find(m_pipeline);
    if (!m_pass || found == m_pipelines.end()) return false;
    Pipeline& pipeline = found->second;

    const uint32_t mask = unfilterableMask(pipeline);
    auto variant = pipeline.variants.find(mask);
    if (variant == pipeline.variants.end()) {
        Variant built;
        if (!buildVariant(pipeline, mask, built)) return false;
        variant = pipeline.variants.emplace(mask, built).first;
    }
    if (m_applied != variant->second.pipeline) {
        m_applied = variant->second.pipeline;
        wgpuRenderPassEncoderSetPipeline(m_pass, m_applied);
        m_dirty = true;
    }
    if (m_constantsDirty) {
        m_constantSlice = writeTransient(m_constants, BufferUsage::Uniform);
        m_constantsDirty = false;
    }
    if (m_dirty) {
        bindGroups(pipeline, variant->second);
        m_dirty = false;
    }
    for (const VertexAttribute& attribute : pipeline.attributes) {
        const Bound& bound = m_vertexBindings[attribute.buffer];
        const auto buffer = m_buffers.find(bound.id);
        if (buffer == m_buffers.end()) {
            logging::error("webgpu", "draw is missing a vertex buffer");
            return false;
        }
        Bound& set = m_setVertices[attribute.buffer];
        if (set.id == bound.id && set.offset == bound.offset) continue;
        set = bound;
        wgpuRenderPassEncoderSetVertexBuffer(m_pass, attribute.buffer, buffer->second.handle,
                                             bound.offset, buffer->second.size - bound.offset);
    }
    return true;
}

void WebGPUDevice::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance) {
    if (!prepareDraw()) return;
    wgpuRenderPassEncoderDraw(m_pass, vertexCount, instanceCount, firstVertex, firstInstance);
}

void WebGPUDevice::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                               int32_t vertexOffset, uint32_t firstInstance) {
    const auto indices = m_buffers.find(m_indexBinding.id);
    if (indices == m_buffers.end()) {
        logging::error("webgpu", "indexed draw without an index buffer");
        return;
    }
    if (!prepareDraw()) return;
    if (m_setIndex.id != m_indexBinding.id || m_setIndex.offset != m_indexBinding.offset ||
        m_setIndexType != m_indexType) {
        m_setIndex = m_indexBinding;
        m_setIndexType = m_indexType;
        const Buffer& buffer = m_buffers.at(m_indexBinding.id);
        wgpuRenderPassEncoderSetIndexBuffer(
            m_pass, buffer.handle,
            m_indexType == IndexType::Uint16 ? WGPUIndexFormat_Uint16 : WGPUIndexFormat_Uint32,
            m_indexBinding.offset, buffer.size - m_indexBinding.offset);
    }
    wgpuRenderPassEncoderDrawIndexed(m_pass, indexCount, instanceCount, firstIndex, vertexOffset,
                                     firstInstance);
}

bool WebGPUDevice::updateTexture(TextureHandle texture, const TextureRegion& region,
                                 std::span<const std::byte> data) {
    const auto found = m_textures.find(texture.id);
    if (!m_encoder || m_pass || found == m_textures.end()) {
        logging::error("webgpu", "textures are updated inside a frame, outside a render pass");
        return false;
    }
    const TextureShape& shape = found->second.shape;
    if (!validRegion(shape, region, data.size(), "webgpu")) return false;

    const FormatBlock block = formatBlock(shape.format);
    const uint32_t across = (region.width + block.size - 1) / block.size;
    const uint32_t down = (region.height + block.size - 1) / block.size;
    const uint32_t row = (across * block.bytes + 255) / 256 * 256;

    WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
    descriptor.size = uint64_t{row} * down;
    descriptor.usage = WGPUBufferUsage_CopySrc;
    descriptor.mappedAtCreation = true;
    const WGPUBuffer staging = wgpuDeviceCreateBuffer(m_device, &descriptor);
    auto* mapped = static_cast<std::byte*>(wgpuBufferGetMappedRange(staging, 0, descriptor.size));
    for (uint32_t y = 0; y < down; ++y)
        std::memcpy(mapped + size_t{y} * row, data.data() + size_t{y} * across * block.bytes,
                    size_t{across} * block.bytes);
    wgpuBufferUnmap(staging);

    WGPUTexelCopyBufferInfo source = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    source.buffer = staging;
    source.layout = {0, row, down};
    WGPUTexelCopyTextureInfo target = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    target.texture = found->second.handle;
    target.mipLevel = region.mipLevel;
    target.origin = {region.x, region.y, region.layer};
    const WGPUExtent3D extent{across * block.size, down * block.size, 1};
    wgpuCommandEncoderCopyBufferToTexture(m_encoder, &source, &target, &extent);
    wgpuBufferRelease(staging);
    return true;
}

WGPURenderPipeline WebGPUDevice::blitPipeline(WGPUTextureFormat format) {
    const auto found = m_blitPipelines.find(format);
    if (found != m_blitPipelines.end()) return found->second;

    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = view(kBlitShader);
    WGPUShaderModuleDescriptor module = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    module.nextInChain = &source.chain;
    const WGPUShaderModule shader = wgpuDeviceCreateShaderModule(m_device, &module);

    WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
    target.format = format;
    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = shader;
    fragment.entryPoint = view("psMain");
    fragment.targetCount = 1;
    fragment.targets = &target;
    WGPURenderPipelineDescriptor descriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    descriptor.vertex.module = shader;
    descriptor.vertex.entryPoint = view("vsMain");
    descriptor.fragment = &fragment;
    const WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(m_device, &descriptor);
    wgpuShaderModuleRelease(shader);
    m_blitPipelines.emplace(format, pipeline);
    return pipeline;
}

void WebGPUDevice::blitPass(WGPUCommandEncoder encoder, WGPUTextureView source,
                            WGPUTextureView target, WGPUTextureFormat format,
                            const std::array<float, 4>& area, const Rect& to, Filter filter,
                            bool clear) {
    const WGPURenderPipeline pipeline = blitPipeline(format);

    WGPUBufferDescriptor buffer = WGPU_BUFFER_DESCRIPTOR_INIT;
    buffer.size = sizeof(area);
    buffer.usage = WGPUBufferUsage_Uniform;
    buffer.mappedAtCreation = true;
    const WGPUBuffer uniform = wgpuDeviceCreateBuffer(m_device, &buffer);
    std::memcpy(wgpuBufferGetMappedRange(uniform, 0, sizeof(area)), area.data(), sizeof(area));
    wgpuBufferUnmap(uniform);

    std::array<WGPUBindGroupEntry, 3> entries{};
    for (uint32_t i = 0; i < entries.size(); ++i) {
        entries[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        entries[i].binding = i;
    }
    entries[0].textureView = source;
    entries[1].sampler =
        m_samplers.at(filter == Filter::Linear ? m_defaultSampler.id : m_nearestSampler.id);
    entries[2].buffer = uniform;
    entries[2].size = sizeof(area);
    const WGPUBindGroupLayout layout = wgpuRenderPipelineGetBindGroupLayout(pipeline, 0);
    WGPUBindGroupDescriptor group = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    group.layout = layout;
    group.entryCount = entries.size();
    group.entries = entries.data();
    const WGPUBindGroup bindGroup = wgpuDeviceCreateBindGroup(m_device, &group);

    WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    color.view = target;
    color.loadOp = clear ? WGPULoadOp_Clear : WGPULoadOp_Load;
    color.storeOp = WGPUStoreOp_Store;
    WGPURenderPassDescriptor descriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    descriptor.colorAttachmentCount = 1;
    descriptor.colorAttachments = &color;
    const WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &descriptor);
    wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, bindGroup, 0, nullptr);
    wgpuRenderPassEncoderSetViewport(pass, static_cast<float>(to.x), static_cast<float>(to.y),
                                     static_cast<float>(to.width), static_cast<float>(to.height),
                                     0.0f, 1.0f);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    wgpuBindGroupRelease(bindGroup);
    wgpuBindGroupLayoutRelease(layout);
    wgpuBufferRelease(uniform);
}

bool WebGPUDevice::blit(const BlitDesc& desc) {
    const auto source = m_textures.find(desc.source.id);
    const auto target = m_textures.find(desc.target.id);
    const bool window = !desc.target;
    if (!m_encoder || m_pass || source == m_textures.end() ||
        (window ? m_headless
                : target == m_textures.end() || !target->second.renderTarget ||
                      desc.target.id == desc.source.id)) {
        logging::error("webgpu",
                       "a blit copies a texture into another render target, outside a pass");
        return false;
    }
    const TextureShape windowShape{TextureFormat::RGBA8, m_width, m_height};
    const Texture& input = source->second;
    const TextureShape& output = window ? windowShape : target->second.shape;
    Rect from;
    Rect to;
    if (!resolveBlit(desc, input.shape, output, "webgpu", from, to)) return false;

    if (isDepth(input.shape.format)) {
        WGPUTexelCopyTextureInfo copyFrom = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        copyFrom.texture = input.handle;
        WGPUTexelCopyTextureInfo copyTo = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        copyTo.texture = target->second.handle;
        const WGPUExtent3D extent{input.shape.width, input.shape.height, 1};
        wgpuCommandEncoderCopyTextureToTexture(m_encoder, &copyFrom, &copyTo, &extent);
        return true;
    }

    WGPUTexture resolved = nullptr;
    WGPUTextureView pixels = input.view;
    if (input.shape.samples != 1) {
        WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
        descriptor.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_RenderAttachment;
        descriptor.size = {input.shape.width, input.shape.height, 1};
        descriptor.format = textureFormat(input.shape.format);
        resolved = wgpuDeviceCreateTexture(m_device, &descriptor);
        pixels = wgpuTextureCreateView(resolved, nullptr);
        WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        color.view = input.attachment;
        color.resolveTarget = pixels;
        color.loadOp = WGPULoadOp_Load;
        color.storeOp = WGPUStoreOp_Store;
        WGPURenderPassDescriptor pass = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        pass.colorAttachmentCount = 1;
        pass.colorAttachments = &color;
        const WGPURenderPassEncoder encoder = wgpuCommandEncoderBeginRenderPass(m_encoder, &pass);
        wgpuRenderPassEncoderEnd(encoder);
        wgpuRenderPassEncoderRelease(encoder);
    }

    const float width = static_cast<float>(input.shape.width);
    const float height = static_cast<float>(input.shape.height);
    std::array<float, 4> area{from.x / width, from.y / height, from.width / width,
                              from.height / height};
    if (desc.flipX) {
        area[0] += area[2];
        area[2] = -area[2];
    }
    if (desc.flipY) {
        area[1] += area[3];
        area[3] = -area[3];
    }
    const WGPUTextureView destination = window ? surfaceView() : target->second.attachment;
    const bool linear =
        desc.filter == Filter::Linear && (m_hasFloatFilter || isFilterable(input.shape.format));
    if (destination)
        blitPass(m_encoder, pixels, destination,
                 window ? m_surfaceFormat : textureFormat(output.format), area, to,
                 linear ? Filter::Linear : Filter::Nearest, false);
    if (resolved) {
        wgpuTextureViewRelease(pixels);
        wgpuTextureRelease(resolved);
    }
    return destination != nullptr;
}

void WebGPUDevice::encodeMipmaps(WGPUCommandEncoder encoder, const Texture& texture) {
    const TextureShape& shape = texture.shape;
    for (uint32_t layer = 0; layer < shape.layers; ++layer) {
        for (uint32_t level = 1; level < shape.levels; ++level) {
            const auto levelView = [&](uint32_t mip) {
                WGPUTextureViewDescriptor descriptor = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
                descriptor.dimension = WGPUTextureViewDimension_2D;
                descriptor.baseMipLevel = mip;
                descriptor.mipLevelCount = 1;
                descriptor.baseArrayLayer = layer;
                descriptor.arrayLayerCount = 1;
                return wgpuTextureCreateView(texture.handle, &descriptor);
            };
            const WGPUTextureView source = levelView(level - 1);
            const WGPUTextureView target = levelView(level);
            const Rect to{0, 0, mipSize(shape.width, level), mipSize(shape.height, level)};
            blitPass(encoder, source, target, textureFormat(shape.format), {0, 0, 1, 1}, to,
                     Filter::Linear, true);
            wgpuTextureViewRelease(source);
            wgpuTextureViewRelease(target);
        }
    }
}

bool WebGPUDevice::generateMipmaps(TextureHandle texture) {
    const auto found = m_textures.find(texture.id);
    if (!m_encoder || m_pass || found == m_textures.end()) {
        logging::error("webgpu", "mipmaps are generated inside a frame, outside a pass");
        return false;
    }
    if (found->second.shape.levels < 2 || !mipmappable(found->second.shape.format)) {
        logging::error("webgpu", "mipmaps cannot be generated for this texture");
        return false;
    }
    encodeMipmaps(m_encoder, found->second);
    return true;
}

} // namespace stratus::webgpu
