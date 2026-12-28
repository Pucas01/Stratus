#include "d3d12/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <cstring>

namespace stratus::d3d12 {
namespace {

constexpr UINT kAnsiEvent = 1;
constexpr UINT kPartViews = 2048;
constexpr UINT kPartSamplers = 256;

} // namespace

void Recorder::beginRenderPass(const RenderPassDesc& desc) {
    const auto lock = lockFrame();
    if (!m_owner.m_recording || m_inPass) return;

    PassLayout layout;
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, kMaxColorTargets> views{};
    std::array<ID3D12Resource*, kMaxColorTargets> colors{};
    uint32_t width = 0;
    uint32_t height = 0;
    m_target = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_resolveTarget = 0;

    const Texture* found = m_owner.m_textures.find(desc.target.id);
    if (!desc.extraTargets.empty()) {
        bool valid = desc.extraTargets.size() < kMaxColorTargets && found && found->renderTarget &&
                     !found->depth;
        for (size_t i = 0; valid && i < desc.extraTargets.size(); ++i) {
            const Texture* extra = m_owner.m_textures.find(desc.extraTargets[i].id);
            valid = extra && extra->renderTarget && !extra->depth &&
                    extra->shape.width == found->shape.width &&
                    extra->shape.height == found->shape.height &&
                    extra->shape.samples == found->shape.samples &&
                    desc.extraTargets[i].id != desc.target.id;
            for (size_t j = 0; valid && j < i; ++j)
                valid = desc.extraTargets[j].id != desc.extraTargets[i].id;
        }
        if (!valid) {
            logging::error("d3d12", "color targets must be different render targets of one size");
            return;
        }
    }
    if (found && found->renderTarget && !found->depth) {
        m_target = desc.target.id;
        views[0] = found->rtv;
        colors[0] = found->resource.Get();
        width = found->shape.width;
        height = found->shape.height;
        layout.window = false;
        layout.colors[0] = found->shape.format;
        layout.samples = found->shape.samples;
        for (const TextureHandle handle : desc.extraTargets) {
            const Texture& extra = *m_owner.m_textures.find(handle.id);
            m_extraTargets[layout.colorCount - 1] = handle.id;
            views[layout.colorCount] = extra.rtv;
            colors[layout.colorCount] = extra.resource.Get();
            layout.colors[layout.colorCount++] = extra.shape.format;
        }
    } else if (!m_isFrameList) {
        logging::error("d3d12", "only the frame's command list draws to the window");
        return;
    } else if (m_owner.m_headless) {
        logging::error("d3d12", "a headless render pass needs a render target");
        return;
    } else {
        if (desc.target)
            logging::error("d3d12", "render pass target is not a render target, using the window");
        views[0] = m_owner.m_backViews[m_owner.m_backIndex];
        width = m_owner.m_swapWidth;
        height = m_owner.m_swapHeight;
    }

    if (desc.resolveTarget) {
        const Texture* source = m_owner.m_textures.find(m_target);
        const Texture* resolve = m_owner.m_textures.find(desc.resolveTarget.id);
        if (!source || !resolve || !resolve->renderTarget)
            logging::error("d3d12", "samples are resolved from one render target into another");
        else if (canResolve(source->shape, resolve->shape, "d3d12"))
            m_resolveTarget = desc.resolveTarget.id;
    }

    const Texture* depth = nullptr;
    if (desc.depthStencil) {
        const Texture* entry = m_owner.m_textures.find(desc.depthStencil.id);
        if (!entry || !entry->depth || !entry->renderTarget || entry->shape.width != width ||
            entry->shape.height != height) {
            logging::error("d3d12", "depth texture is missing or does not match the target size");
        } else if (entry->shape.samples != layout.samples) {
            logging::error("d3d12", "depth texture has other samples than the target");
        } else {
            depth = entry;
            m_depthTarget = desc.depthStencil.id;
            layout.hasDepth = true;
            layout.depth = depth->shape.format;
        }
    }

    for (uint32_t i = 0; i < layout.colorCount; ++i)
        if (colors[i])
            transition(m_list.Get(), colors[i], kSampled, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (depth)
        transition(m_list.Get(), depth->resource.Get(), kSampled, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    m_list->OMSetRenderTargets(layout.colorCount, views.data(), FALSE,
                               depth ? &depth->dsv : nullptr);

    if (desc.clear) {
        const float color[4] = {desc.clearColor.r, desc.clearColor.g, desc.clearColor.b,
                                desc.clearColor.a};
        for (uint32_t i = 0; i < layout.colorCount; ++i)
            m_list->ClearRenderTargetView(views[i], color, 0, nullptr);
    }
    if (depth && desc.clearDepthStencil) {
        D3D12_CLEAR_FLAGS flags = D3D12_CLEAR_FLAG_DEPTH;
        if (depth->shape.format == TextureFormat::DepthStencil)
            flags = static_cast<D3D12_CLEAR_FLAGS>(flags | D3D12_CLEAR_FLAG_STENCIL);
        m_list->ClearDepthStencilView(depth->dsv, flags, desc.clearDepth, desc.clearStencil, 0,
                                      nullptr);
    }

    const D3D12_VIEWPORT viewport{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height),
                                  0.0f, 1.0f};
    const D3D12_RECT scissor{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    m_list->RSSetViewports(1, &viewport);
    m_list->RSSetScissorRects(1, &scissor);
    m_list->OMSetStencilRef(0);
    m_list->SetGraphicsRootSignature(m_owner.m_rootSignature.Get());

    m_inPass = true;
    m_passLayout = layout;
    m_passWidth = width;
    m_passHeight = height;
    m_pipeline = 0;
    m_pipelineMatchesPass = false;
    m_emptyScissor = false;
    m_heaps = {};
    m_indexView = {};
    markAllDirty();
}

void Recorder::endRenderPass() {
    const auto lock = lockFrame();
    if (!m_inPass) return;
    for (; m_groups.inPass > 0; --m_groups.inPass)
        emitPopGroup();
    ID3D12Resource* resolved = nullptr;
    if (m_resolveTarget) {
        if (const Texture* found = m_owner.m_textures.find(m_resolveTarget))
            resolved = found->resource.Get();
    }

    const auto release = [&](uint32_t id, D3D12_RESOURCE_STATES from) {
        if (const Texture* found = m_owner.m_textures.find(id))
            transition(m_list.Get(), found->resource.Get(), from, kSampled);
    };

    const Texture* first = m_owner.m_textures.find(m_target);
    if (resolved && first) {
        ID3D12Resource* source = first->resource.Get();
        transition(m_list.Get(), source, D3D12_RESOURCE_STATE_RENDER_TARGET,
                   D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        transition(m_list.Get(), resolved, kSampled, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        m_list->ResolveSubresource(resolved, 0, source, 0, viewFormat(first->shape.format));
        transition(m_list.Get(), resolved, D3D12_RESOURCE_STATE_RESOLVE_DEST, kSampled);
        release(m_target, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
    } else {
        release(m_target, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    for (const uint32_t extra : m_extraTargets)
        release(extra, D3D12_RESOURCE_STATE_RENDER_TARGET);
    release(m_depthTarget, D3D12_RESOURCE_STATE_DEPTH_WRITE);

    m_inPass = false;
    m_target = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_resolveTarget = 0;
}

void Recorder::setViewport(const Viewport& viewport) {
    if (!m_inPass || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    const D3D12_VIEWPORT area{viewport.x,      viewport.y,        viewport.width,
                              viewport.height, viewport.minDepth, viewport.maxDepth};
    m_list->RSSetViewports(1, &area);
}

void Recorder::setScissor(const Rect& scissor) {
    if (!m_inPass) return;
    const auto clamp = [](int64_t value, uint32_t limit) {
        return static_cast<LONG>(std::clamp<int64_t>(value, 0, limit));
    };
    const D3D12_RECT area{clamp(scissor.x, m_passWidth), clamp(scissor.y, m_passHeight),
                          clamp(int64_t{scissor.x} + scissor.width, m_passWidth),
                          clamp(int64_t{scissor.y} + scissor.height, m_passHeight)};
    m_emptyScissor = area.right == area.left || area.bottom == area.top;
    if (!m_emptyScissor) m_list->RSSetScissorRects(1, &area);
}

void Recorder::setStencilReference(uint8_t reference) {
    if (m_inPass) m_list->OMSetStencilRef(reference);
}

void Recorder::setPipeline(PipelineHandle pipeline) {
    const Pipeline* found = m_owner.m_pipelines.find(pipeline.id);
    if (!found) return;
    if (found->compute && !m_isFrameList) {
        logging::error("d3d12", "compute runs on the frame's command list");
        return;
    }
    if (found->compute) {
        m_computePipeline = pipeline.id;
        return;
    }
    if (!m_inPass) return;
    const Pipeline& state = *found;
    if (m_pipeline != pipeline.id) m_dirtyVertexSlots = kAllVertexSlots;
    m_pipeline = pipeline.id;
    m_pipelineMatchesPass = state.layout == m_passLayout;
    if (!m_pipelineMatchesPass) {
        logging::error("d3d12", "pipeline attachments do not match the render pass");
        return;
    }
    m_list->SetPipelineState(state.state.Get());
    m_list->IASetPrimitiveTopology(state.topology);
}

void Recorder::setConstants(std::span<const std::byte> data) {
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    std::memcpy(m_constants.data(), data.data(), data.size());
    m_dirty |= kDirtyConstants;
}

void Recorder::setTexture(uint32_t slot, TextureHandle texture) {
    if (slot >= m_owner.m_limits.textureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    m_dirty |= kDirtyTextures;
}

void Recorder::setSampler(uint32_t slot, SamplerHandle sampler) {
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    m_dirty |= kDirtySamplers;
}

void Recorder::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxBufferSlots) return;
    const Buffer* found = m_owner.m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("d3d12", "storage buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundBuffers[slot] == buffer.id && m_boundOffsets[slot] == offset) return;
    m_boundBuffers[slot] = buffer.id;
    m_boundOffsets[slot] = offset;
    m_dirty |= kDirtyStorage;
}

void Recorder::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxUniformSlots) return;
    const Buffer* found = m_owner.m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 || (found && offset >= found->size)) {
        logging::error("d3d12", "uniform buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundUniforms[slot] == buffer.id && m_boundUniformOffsets[slot] == offset) return;
    m_boundUniforms[slot] = buffer.id;
    m_boundUniformOffsets[slot] = offset;
    m_dirty |= kDirtyUniforms;
}

void Recorder::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    if (slot >= kMaxVertexBuffers) {
        logging::error("d3d12", "vertex buffer slot is out of range");
        return;
    }
    const Buffer* found = m_owner.m_buffers.find(buffer.id);
    if (!found || found->usage != BufferUsage::Vertex) {
        logging::error("d3d12", "that buffer is not a vertex buffer");
        m_vertexSlots &= ~(1u << slot);
        return;
    }
    const std::pair<uint32_t, uint32_t> binding{buffer.id, offset};
    if ((m_vertexSlots & (1u << slot)) && m_vertexBuffers[slot] == binding) return;
    m_vertexBuffers[slot] = binding;
    m_vertexSlots |= 1u << slot;
    m_dirtyVertexSlots |= 1u << slot;
}

void Recorder::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const Buffer* found = m_owner.m_buffers.find(buffer.id);
    if (!found || found->usage != BufferUsage::Index) {
        logging::error("d3d12", "that buffer is not an index buffer");
        m_indexBuffer = 0;
        return;
    }
    m_indexBuffer = buffer.id;
    m_indexType = type;
    m_indexOffset = offset;
}

void Recorder::resetBindings() {
    m_boundTextures.fill(0);
    m_boundSamplers.fill(0);
    m_boundStorage.fill(0);
    m_boundStorageLevels.fill(0);
    m_boundBuffers.fill(0);
    m_boundOffsets.fill(0);
    m_boundUniforms.fill(0);
    m_boundUniformOffsets.fill(0);
    markAllDirty();
}

void Recorder::markAllDirty() {
    m_dirty = kDirtyAll;
    m_dirtyVertexSlots = kAllVertexSlots;
}

bool Recorder::isTarget(uint32_t texture) const {
    return texture != 0 &&
           (texture == m_target || texture == m_depthTarget || texture == m_resolveTarget ||
            std::ranges::find(m_extraTargets, texture) != m_extraTargets.end());
}

void Recorder::require(Buffer& buffer, D3D12_RESOURCE_STATES state) {
    if (!m_isFrameList) return;
    if (buffer.stateEpoch != m_owner.m_epoch) {
        buffer.stateEpoch = m_owner.m_epoch;
        buffer.state = D3D12_RESOURCE_STATE_COMMON;
    }
    if (buffer.state != D3D12_RESOURCE_STATE_COMMON && buffer.state != state)
        transition(m_list.Get(), buffer.resource.Get(), buffer.state, state);
    buffer.state = state;
}

Buffer& Recorder::boundBuffer(uint32_t id, BufferUsage usage, BufferHandle fallback,
                                 uint32_t& offset) {
    Buffer* found = m_owner.m_buffers.find(id);
    if (found && found->usage == usage) return *found;
    offset = 0;
    return *m_owner.m_buffers.find(fallback.id);
}

void Recorder::copyTextures(const DescriptorTable& table) {
    const UINT count = m_owner.m_limits.textureSlots;
    const Texture* fallback = m_owner.m_textures.find(m_owner.m_defaultTexture.id);
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, kMaxTextureSlots> sources{};
    for (uint32_t slot = 0; slot < count; ++slot) {
        const Texture* found = m_owner.m_textures.find(m_boundTextures[slot]);
        if (!found || isTarget(m_boundTextures[slot]) || found->shape.samples != 1)
            found = fallback;
        sources[slot] = found->srv;
    }
    m_owner.m_device->CopyDescriptors(1, &table.cpu, &count, count, sources.data(), nullptr,
                                      D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

bool Recorder::samplerTable(D3D12_GPU_DESCRIPTOR_HANDLE& samplers) {
    Memory& frame = m_memory[m_owner.m_frameIndex];
    std::array<uint32_t, kMaxSamplerSlots> key{};
    for (uint32_t slot = 0; slot < kMaxSamplerSlots; ++slot)
        key[slot] = m_owner.m_samplers.find(m_boundSamplers[slot]) ? m_boundSamplers[slot]
                                                           : m_owner.m_defaultSampler.id;
    const auto cached = frame.samplerTables.find(key);
    if (cached != frame.samplerTables.end()) {
        samplers = cached->second;
    } else {
        DescriptorTable table;
        if (!frame.samplers.allocate(kMaxSamplerSlots, table)) return false;
        if (frame.samplers.page() != frame.samplerPage) {
            frame.samplerTables.clear();
            frame.samplerPage = frame.samplers.page();
        }
        for (uint32_t slot = 0; slot < kMaxSamplerSlots; ++slot)
            m_owner.m_device->CopyDescriptorsSimple(1, frame.samplers.offset(table.cpu, slot),
                                            *m_owner.m_samplers.find(key[slot]),
                                            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
        frame.samplerTables.emplace(key, table.gpu);
        samplers = table.gpu;
    }

    return true;
}

bool Recorder::flushTables() {
    Memory& frame = m_memory[m_owner.m_frameIndex];
    DescriptorTable textures;
    if (m_dirty & kDirtyTextures) {
        if (!frame.views.allocate(m_owner.m_limits.textureSlots, textures)) return false;
        copyTextures(textures);
        m_textureTable = textures.gpu;
    }
    if ((m_dirty & kDirtySamplers) && !samplerTable(m_samplerTable)) return false;

    const std::array<ID3D12DescriptorHeap*, 2> heaps{frame.views.heap(), frame.samplers.heap()};
    if (heaps != m_heaps) {
        m_list->SetDescriptorHeaps(2, heaps.data());
        m_heaps = heaps;
        m_dirty |= kDirtyTextures | kDirtySamplers;
    }
    if (m_dirty & kDirtyTextures)
        m_list->SetGraphicsRootDescriptorTable(kTextureTableRoot, m_textureTable);
    if (m_dirty & kDirtySamplers)
        m_list->SetGraphicsRootDescriptorTable(kSamplerTableRoot, m_samplerTable);
    return true;
}

void Recorder::flushVertexBuffers(const Pipeline& pipeline) {
    const uint32_t slots = m_dirtyVertexSlots & pipeline.vertexSlots;
    for (uint32_t slot = 0; slot < kMaxVertexBuffers; ++slot) {
        if (!(slots & (1u << slot))) continue;
        const Buffer* found = m_owner.m_buffers.find(m_vertexBuffers[slot].first);
        if (!found) continue;
        const uint32_t offset = m_vertexBuffers[slot].second;
        const size_t size = found->size > offset ? found->size - offset : 0;
        const D3D12_VERTEX_BUFFER_VIEW view{found->address + offset, static_cast<UINT>(size),
                                            pipeline.strides[slot]};
        m_list->IASetVertexBuffers(slot, 1, &view);
    }
    m_dirtyVertexSlots = 0;
}

bool Recorder::flushBindings(const Pipeline& pipeline) {
    if ((m_dirty & (kDirtyTextures | kDirtySamplers)) && !flushTables()) return false;

    if (m_dirty & kDirtyStorage) {
        for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot) {
            uint32_t offset = m_boundOffsets[slot];
            Buffer& buffer = boundBuffer(m_boundBuffers[slot], BufferUsage::Storage,
                                         m_owner.m_defaultBuffer, offset);
            require(buffer, kSampled);
            m_list->SetGraphicsRootShaderResourceView(kStorageRoot + slot, buffer.address + offset);
        }
    }
    if (m_dirty & kDirtyUniforms) {
        for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
            uint32_t offset = m_boundUniformOffsets[slot];
            const Buffer& buffer = boundBuffer(m_boundUniforms[slot], BufferUsage::Uniform,
                                               m_owner.m_defaultUniform, offset);
            m_list->SetGraphicsRootConstantBufferView(kUniformRoot + slot, buffer.address + offset);
        }
    }
    if (m_dirty & kDirtyConstants)
        m_list->SetGraphicsRoot32BitConstants(kConstantRoot, static_cast<UINT>(m_constants.size()),
                                              m_constants.data(), 0);
    if (m_dirtyVertexSlots) flushVertexBuffers(pipeline);
    m_dirty = 0;
    return true;
}

bool Recorder::prepareDraw() {
    if (!m_inPass || !m_pipelineMatchesPass || m_emptyScissor) return false;
    const Pipeline* pipeline = m_owner.m_pipelines.find(m_pipeline);
    if (!pipeline) return false;
    if ((pipeline->vertexSlots & m_vertexSlots) != pipeline->vertexSlots) {
        logging::error("d3d12", "draw is missing a vertex buffer");
        return false;
    }
    return (!m_dirty && !m_dirtyVertexSlots) || flushBindings(*pipeline);
}

void Recorder::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                       uint32_t firstInstance) {
    if (vertexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    const std::array<uint32_t, 2> base{firstVertex, firstInstance};
    m_list->SetGraphicsRoot32BitConstants(kVertexInfoRoot, 2, base.data(), 0);
    m_list->DrawInstanced(vertexCount, instanceCount, firstVertex, firstInstance);
}

void Recorder::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                              int32_t vertexOffset, uint32_t firstInstance) {
    const Buffer* indices = m_owner.m_buffers.find(m_indexBuffer);
    if (!indices) {
        logging::error("d3d12", "indexed draw without an index buffer");
        return;
    }
    if (indexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    const size_t size = indices->size > m_indexOffset ? indices->size - m_indexOffset : 0;
    const D3D12_INDEX_BUFFER_VIEW view{
        indices->address + m_indexOffset, static_cast<UINT>(size),
        m_indexType == IndexType::Uint16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
    if (view.BufferLocation != m_indexView.BufferLocation ||
        view.SizeInBytes != m_indexView.SizeInBytes || view.Format != m_indexView.Format) {
        m_list->IASetIndexBuffer(&view);
        m_indexView = view;
    }
    const std::array<uint32_t, 2> base{static_cast<uint32_t>(vertexOffset), firstInstance};
    m_list->SetGraphicsRoot32BitConstants(kVertexInfoRoot, 2, base.data(), 0);
    m_list->DrawIndexedInstanced(indexCount, instanceCount, firstIndex, vertexOffset,
                                 firstInstance);
}

BufferSlice Recorder::writeTransient(std::span<const std::byte> data, BufferUsage usage) {
    if (!m_owner.m_recording || data.empty()) {
        logging::error("d3d12", "transient data needs a frame and at least one byte");
        return {};
    }
    const size_t padding = usage == BufferUsage::Uniform ? kMaxUniformBytes : 0;
    const BufferSlice slice =
        m_memory[m_owner.m_frameIndex].transient.reserve(usage, data.size(), [&](size_t capacity) {
            const std::lock_guard guard(m_owner.m_mutex);
            return m_owner.allocateBuffer(capacity + padding, usage, true);
        });
    if (!slice) return {};
    std::memcpy(m_owner.m_buffers.find(slice.buffer.id)->mapped + slice.offset, data.data(), data.size());
    return slice;
}

void Recorder::emitPushGroup(const char* name) {
    m_list->BeginEvent(kAnsiEvent, name, static_cast<UINT>(std::strlen(name) + 1));
}

void Recorder::emitPopGroup() {
    m_list->EndEvent();
}

void Recorder::pushGroup(const char* name) {
    if (!name) return;
    m_groups.open(m_inPass);
    emitPushGroup(name);
}

void Recorder::popGroup() {
    if (m_groups.close(m_inPass, "d3d12")) emitPopGroup();
}

bool Recorder::updateTexture(TextureHandle, const TextureRegion&, std::span<const std::byte>) {
    logging::error("d3d12", "textures are updated on the frame's command list");
    return false;
}

bool Recorder::generateMipmaps(TextureHandle) {
    logging::error("d3d12", "mipmaps are generated on the frame's command list");
    return false;
}

bool Recorder::blit(const BlitDesc&) {
    logging::error("d3d12", "blits run on the frame's command list");
    return false;
}

ReadbackHandle Recorder::readback(TextureHandle, std::span<const Rect>) {
    logging::error("d3d12", "readbacks are recorded on the frame's command list");
    return {};
}

std::unique_lock<std::recursive_mutex> Recorder::lockFrame() {
    std::unique_lock lock(m_owner.m_mutex, std::defer_lock);
    if (m_isFrameList) lock.lock();
    return lock;
}

void Recorder::initMemory(UINT views, UINT samplers) {
    for (Memory& memory : m_memory) {
        memory.views.init(m_owner.m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, views);
        memory.samplers.init(m_owner.m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, samplers);
    }
}

void Recorder::resetState() {
    m_pipeline = 0;
    m_computePipeline = 0;
    m_pipelineMatchesPass = false;
    m_vertexSlots = 0;
    m_indexBuffer = 0;
    m_constants = {};
    resetBindings();
}

void Recorder::resetMemory() {
    Memory& memory = m_memory[m_owner.m_frameIndex];
    memory.transient.reset();
    memory.views.reset();
    memory.samplers.reset();
    memory.samplerTables.clear();
    memory.samplerPage = 0;
}

bool Recorder::createList() {
    for (ComPtr<ID3D12CommandAllocator>& allocator : m_allocators)
        if (!check(m_owner.m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                            IID_PPV_ARGS(&allocator)),
                   "CreateCommandAllocator"))
            return false;
    if (!check(m_owner.m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                   m_allocators[0].Get(), nullptr,
                                                   IID_PPV_ARGS(&m_list)),
               "CreateCommandList") ||
        !check(m_list->Close(), "Close"))
        return false;
    initMemory(kPartViews, kPartSamplers);
    return true;
}

bool Recorder::beginList() {
    ID3D12CommandAllocator* allocator = m_allocators[m_owner.m_frameIndex].Get();
    if (!check(allocator->Reset(), "Reset") || !check(m_list->Reset(allocator, nullptr), "Reset"))
        return false;
    m_inPass = false;
    m_target = 0;
    m_depthTarget = 0;
    m_resolveTarget = 0;
    m_extraTargets = {};
    m_groups = {};
    resetState();
    resetMemory();
    return true;
}

ID3D12CommandList* Recorder::finishList() {
    endRenderPass();
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    return check(m_list->Close(), "Close") ? m_list.Get() : nullptr;
}

} // namespace stratus::d3d12
