#include "d3d12/device.h"
#include "stratus/log.h"

#include <algorithm>
#include <cstring>

namespace stratus::d3d12 {

CommandList* D3D12Device::beginFrame() {
    const std::lock_guard lock(m_mutex);
    if (m_recording) {
        logging::error("d3d12", "a frame is already being recorded");
        return nullptr;
    }
    if (isLost() || (!m_headless && (m_width == 0 || m_height == 0))) return nullptr;

    Frame& frame = m_frames[m_frameIndex];
    waitFor(m_frameFence.Get(), frame.value);
    collectGarbage();

    if (!m_headless && (m_width != m_swapWidth || m_height != m_swapHeight)) {
        waitIdle();
        for (ComPtr<ID3D12Resource>& buffer : m_backBuffers)
            buffer.Reset();
        if (!check(m_swapchain->ResizeBuffers(kSwapBuffers, m_width, m_height, kWindowFormat,
                                              m_swapFlags),
                   "ResizeBuffers"))
            return nullptr;
        m_swapWidth = m_width;
        m_swapHeight = m_height;
        if (!acquireBackBuffers()) return nullptr;
    }

    if (!check(frame.allocator->Reset(), "Reset") ||
        !check(m_list->Reset(frame.allocator.Get(), nullptr), "Reset"))
        return nullptr;
    if (!m_headless) {
        m_backIndex = m_swapchain->GetCurrentBackBufferIndex();
        transition(m_list.Get(), m_backBuffers[m_backIndex].Get(), D3D12_RESOURCE_STATE_PRESENT,
                   D3D12_RESOURCE_STATE_RENDER_TARGET);
    }

    m_recording = true;
    m_pipeline = 0;
    m_computePipeline = 0;
    m_pipelineMatchesPass = false;
    m_vertexSlots = 0;
    m_indexBuffer = 0;
    m_constants = {};
    resetBindings();
    frame.transient.reset();
    frame.staging.reset();
    frame.views.reset();
    frame.samplers.reset();
    frame.samplerTables.clear();
    frame.samplerPage = 0;
    beginTiming();
    return this;
}

bool D3D12Device::endFrame() {
    const std::lock_guard lock(m_mutex);
    if (!m_recording) return false;
    endRenderPass();
    for (; m_groups.outside > 0; --m_groups.outside)
        emitPopGroup();
    endTiming();
    if (!m_headless)
        transition(m_list.Get(), m_backBuffers[m_backIndex].Get(),
                   D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
    m_recording = false;
    bool ok = check(m_list->Close(), "Close");
    if (ok) {
        ID3D12CommandList* lists[] = {m_list.Get()};
        m_queue->ExecuteCommandLists(1, lists);
        if (!m_headless) {
            const UINT flags = !m_vsync && m_swapFlags ? DXGI_PRESENT_ALLOW_TEARING : 0;
            ok = check(m_swapchain->Present(m_vsync ? 1 : 0, flags), "Present");
        }
    }
    ok = check(m_queue->Signal(m_frameFence.Get(), ++m_frameValue), "Signal") && ok;
    m_frames[m_frameIndex].value = m_frameValue;
    m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
    reportMessages();
    return ok && !isLost();
}

void D3D12Device::beginRenderPass(const RenderPassDesc& desc) {
    const std::lock_guard lock(m_mutex);
    if (!m_recording || m_inPass) return;

    PassLayout layout;
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, kMaxColorTargets> views{};
    std::array<ID3D12Resource*, kMaxColorTargets> colors{};
    uint32_t width = 0;
    uint32_t height = 0;
    m_target = 0;
    m_extraTargets = {};
    m_depthTarget = 0;
    m_resolveTarget = 0;

    const auto found = m_textures.find(desc.target.id);
    if (!desc.extraTargets.empty()) {
        bool valid = desc.extraTargets.size() < kMaxColorTargets && found != m_textures.end() &&
                     found->second.renderTarget && !found->second.depth;
        for (size_t i = 0; valid && i < desc.extraTargets.size(); ++i) {
            const auto extra = m_textures.find(desc.extraTargets[i].id);
            valid = extra != m_textures.end() && extra->second.renderTarget &&
                    !extra->second.depth &&
                    extra->second.shape.width == found->second.shape.width &&
                    extra->second.shape.height == found->second.shape.height &&
                    extra->second.shape.samples == found->second.shape.samples &&
                    desc.extraTargets[i].id != desc.target.id;
            for (size_t j = 0; valid && j < i; ++j)
                valid = desc.extraTargets[j].id != desc.extraTargets[i].id;
        }
        if (!valid) {
            logging::error("d3d12", "color targets must be different render targets of one size");
            return;
        }
    }
    if (found != m_textures.end() && found->second.renderTarget && !found->second.depth) {
        m_target = desc.target.id;
        views[0] = found->second.rtv;
        colors[0] = found->second.resource.Get();
        width = found->second.shape.width;
        height = found->second.shape.height;
        layout.window = false;
        layout.colors[0] = found->second.shape.format;
        layout.samples = found->second.shape.samples;
        for (const TextureHandle handle : desc.extraTargets) {
            const Texture& extra = m_textures.at(handle.id);
            m_extraTargets[layout.colorCount - 1] = handle.id;
            views[layout.colorCount] = extra.rtv;
            colors[layout.colorCount] = extra.resource.Get();
            layout.colors[layout.colorCount++] = extra.shape.format;
        }
    } else if (m_headless) {
        logging::error("d3d12", "a headless render pass needs a render target");
        return;
    } else {
        if (desc.target)
            logging::error("d3d12", "render pass target is not a render target, using the window");
        views[0] = m_backViews[m_backIndex];
        width = m_swapWidth;
        height = m_swapHeight;
    }

    if (desc.resolveTarget) {
        const auto source = m_textures.find(m_target);
        const auto resolve = m_textures.find(desc.resolveTarget.id);
        if (source == m_textures.end() || resolve == m_textures.end() ||
            !resolve->second.renderTarget)
            logging::error("d3d12", "samples are resolved from one render target into another");
        else if (canResolve(source->second.shape, resolve->second.shape, "d3d12"))
            m_resolveTarget = desc.resolveTarget.id;
    }

    const Texture* depth = nullptr;
    if (desc.depthStencil) {
        const auto entry = m_textures.find(desc.depthStencil.id);
        if (entry == m_textures.end() || !entry->second.depth || !entry->second.renderTarget ||
            entry->second.shape.width != width || entry->second.shape.height != height) {
            logging::error("d3d12", "depth texture is missing or does not match the target size");
        } else if (entry->second.shape.samples != layout.samples) {
            logging::error("d3d12", "depth texture has other samples than the target");
        } else {
            depth = &entry->second;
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
    m_list->SetGraphicsRootSignature(m_rootSignature.Get());

    m_inPass = true;
    m_passLayout = layout;
    m_passWidth = width;
    m_passHeight = height;
    m_pipeline = 0;
    m_pipelineMatchesPass = false;
    m_emptyScissor = false;
    m_dirty = true;
}

void D3D12Device::endRenderPass() {
    const std::lock_guard lock(m_mutex);
    if (!m_inPass) return;
    for (; m_groups.inPass > 0; --m_groups.inPass)
        emitPopGroup();
    ID3D12Resource* resolved = nullptr;
    if (m_resolveTarget) {
        const auto found = m_textures.find(m_resolveTarget);
        if (found != m_textures.end()) resolved = found->second.resource.Get();
    }

    const auto release = [&](uint32_t id, D3D12_RESOURCE_STATES from) {
        const auto found = m_textures.find(id);
        if (found != m_textures.end())
            transition(m_list.Get(), found->second.resource.Get(), from, kSampled);
    };

    const auto first = m_textures.find(m_target);
    if (resolved && first != m_textures.end()) {
        ID3D12Resource* source = first->second.resource.Get();
        transition(m_list.Get(), source, D3D12_RESOURCE_STATE_RENDER_TARGET,
                   D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        transition(m_list.Get(), resolved, kSampled, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        m_list->ResolveSubresource(resolved, 0, source, 0, viewFormat(first->second.shape.format));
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

void D3D12Device::setViewport(const Viewport& viewport) {
    const std::lock_guard lock(m_mutex);
    if (!m_inPass || viewport.width <= 0.0f || viewport.height <= 0.0f) return;
    const D3D12_VIEWPORT area{viewport.x,      viewport.y,        viewport.width,
                              viewport.height, viewport.minDepth, viewport.maxDepth};
    m_list->RSSetViewports(1, &area);
}

void D3D12Device::setScissor(const Rect& scissor) {
    const std::lock_guard lock(m_mutex);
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

void D3D12Device::setStencilReference(uint8_t reference) {
    const std::lock_guard lock(m_mutex);
    if (m_inPass) m_list->OMSetStencilRef(reference);
}

void D3D12Device::setPipeline(PipelineHandle pipeline) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_pipelines.find(pipeline.id);
    if (found == m_pipelines.end()) return;
    if (found->second.compute) {
        m_computePipeline = pipeline.id;
        return;
    }
    if (!m_inPass) return;
    const Pipeline& state = found->second;
    m_pipeline = pipeline.id;
    m_pipelineMatchesPass = state.layout == m_passLayout;
    if (!m_pipelineMatchesPass) {
        logging::error("d3d12", "pipeline attachments do not match the render pass");
        return;
    }
    m_list->SetPipelineState(state.state.Get());
    m_list->IASetPrimitiveTopology(state.topology);
    m_dirty = true;
}

void D3D12Device::setConstants(std::span<const std::byte> data) {
    const std::lock_guard lock(m_mutex);
    if (data.empty() || data.size() > kMaxConstantBytes || data.size() % sizeof(uint32_t) != 0)
        return;
    std::memcpy(m_constants.data(), data.data(), data.size());
    m_dirty = true;
}

void D3D12Device::setTexture(uint32_t slot, TextureHandle texture) {
    const std::lock_guard lock(m_mutex);
    if (slot >= m_limits.textureSlots || m_boundTextures[slot] == texture.id) return;
    m_boundTextures[slot] = texture.id;
    m_dirty = true;
}

void D3D12Device::setSampler(uint32_t slot, SamplerHandle sampler) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxSamplerSlots || m_boundSamplers[slot] == sampler.id) return;
    m_boundSamplers[slot] = sampler.id;
    m_dirty = true;
}

void D3D12Device::setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxBufferSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kStorageOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("d3d12", "storage buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundBuffers[slot] == buffer.id && m_boundOffsets[slot] == offset) return;
    m_boundBuffers[slot] = buffer.id;
    m_boundOffsets[slot] = offset;
    m_dirty = true;
}

void D3D12Device::setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxUniformSlots) return;
    const auto found = m_buffers.find(buffer.id);
    if (offset % kUniformOffsetAlignment != 0 ||
        (found != m_buffers.end() && offset >= found->second.size)) {
        logging::error("d3d12", "uniform buffer offset is out of range or not aligned");
        return;
    }
    if (m_boundUniforms[slot] == buffer.id && m_boundUniformOffsets[slot] == offset) return;
    m_boundUniforms[slot] = buffer.id;
    m_boundUniformOffsets[slot] = offset;
    m_dirty = true;
}

void D3D12Device::setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    if (slot >= kMaxVertexBuffers) {
        logging::error("d3d12", "vertex buffer slot is out of range");
        return;
    }
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.usage != BufferUsage::Vertex) {
        logging::error("d3d12", "that buffer is not a vertex buffer");
        m_vertexSlots &= ~(1u << slot);
        return;
    }
    m_vertexBuffers[slot] = {buffer.id, offset};
    m_vertexSlots |= 1u << slot;
    m_dirty = true;
}

void D3D12Device::setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_buffers.find(buffer.id);
    if (found == m_buffers.end() || found->second.usage != BufferUsage::Index) {
        logging::error("d3d12", "that buffer is not an index buffer");
        m_indexBuffer = 0;
        return;
    }
    m_indexBuffer = buffer.id;
    m_indexType = type;
    m_indexOffset = offset;
}

void D3D12Device::resetBindings() {
    m_boundTextures.fill(0);
    m_boundSamplers.fill(0);
    m_boundStorage.fill(0);
    m_boundStorageLevels.fill(0);
    m_boundBuffers.fill(0);
    m_boundOffsets.fill(0);
    m_boundUniforms.fill(0);
    m_boundUniformOffsets.fill(0);
    m_dirty = true;
}

bool D3D12Device::isTarget(uint32_t texture) const {
    return texture != 0 &&
           (texture == m_target || texture == m_depthTarget || texture == m_resolveTarget ||
            std::ranges::find(m_extraTargets, texture) != m_extraTargets.end());
}

void D3D12Device::require(Buffer& buffer, D3D12_RESOURCE_STATES state) {
    if (buffer.stateFrame != m_frameValue + 1) {
        buffer.stateFrame = m_frameValue + 1;
        buffer.state = D3D12_RESOURCE_STATE_COMMON;
    }
    if (buffer.state != D3D12_RESOURCE_STATE_COMMON && buffer.state != state)
        transition(m_list.Get(), buffer.resource.Get(), buffer.state, state);
    buffer.state = state;
}

Buffer& D3D12Device::boundBuffer(uint32_t id, BufferUsage usage, BufferHandle fallback,
                                 uint32_t& offset) {
    const auto found = m_buffers.find(id);
    if (found != m_buffers.end() && found->second.usage == usage) return found->second;
    offset = 0;
    return m_buffers.at(fallback.id);
}

bool D3D12Device::isStorageBound(uint32_t texture) const {
    return texture != 0 && std::ranges::find(m_boundStorage, texture) != m_boundStorage.end();
}

void D3D12Device::copyTextures(const DescriptorTable& table) {
    Frame& frame = m_frames[m_frameIndex];
    for (uint32_t slot = 0; slot < m_limits.textureSlots; ++slot) {
        auto found = m_textures.find(m_boundTextures[slot]);
        if (found == m_textures.end() || isTarget(m_boundTextures[slot]) ||
            found->second.shape.samples != 1)
            found = m_textures.find(m_defaultTexture.id);
        m_device->CopyDescriptorsSimple(1, frame.views.offset(table.cpu, slot), found->second.srv,
                                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
}

bool D3D12Device::samplerTable(D3D12_GPU_DESCRIPTOR_HANDLE& samplers) {
    Frame& frame = m_frames[m_frameIndex];
    std::array<uint32_t, kMaxSamplerSlots> key{};
    for (uint32_t slot = 0; slot < kMaxSamplerSlots; ++slot)
        key[slot] = m_samplers.contains(m_boundSamplers[slot]) ? m_boundSamplers[slot]
                                                               : m_defaultSampler.id;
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
            m_device->CopyDescriptorsSimple(1, frame.samplers.offset(table.cpu, slot),
                                            m_samplers.at(key[slot]),
                                            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
        frame.samplerTables.emplace(key, table.gpu);
        samplers = table.gpu;
    }

    return true;
}

bool D3D12Device::flushBindings() {
    Frame& frame = m_frames[m_frameIndex];
    DescriptorTable textures;
    if (!frame.views.allocate(m_limits.textureSlots, textures)) return false;
    copyTextures(textures);
    D3D12_GPU_DESCRIPTOR_HANDLE samplers{};
    if (!samplerTable(samplers)) return false;

    ID3D12DescriptorHeap* heaps[] = {frame.views.heap(), frame.samplers.heap()};
    m_list->SetDescriptorHeaps(2, heaps);
    m_list->SetGraphicsRootDescriptorTable(kTextureTableRoot, textures.gpu);
    m_list->SetGraphicsRootDescriptorTable(kSamplerTableRoot, samplers);

    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot) {
        uint32_t offset = m_boundOffsets[slot];
        Buffer& buffer =
            boundBuffer(m_boundBuffers[slot], BufferUsage::Storage, m_defaultBuffer, offset);
        require(buffer, kSampled);
        m_list->SetGraphicsRootShaderResourceView(kStorageRoot + slot, buffer.address + offset);
    }
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
        uint32_t offset = m_boundUniformOffsets[slot];
        const Buffer& buffer =
            boundBuffer(m_boundUniforms[slot], BufferUsage::Uniform, m_defaultUniform, offset);
        m_list->SetGraphicsRootConstantBufferView(kUniformRoot + slot, buffer.address + offset);
    }

    const Pipeline& pipeline = m_pipelines.at(m_pipeline);
    for (uint32_t slot = 0; slot < kMaxVertexBuffers; ++slot) {
        const auto found = m_buffers.find(m_vertexBuffers[slot].first);
        if (!(pipeline.vertexSlots & (1u << slot)) || found == m_buffers.end()) continue;
        const uint32_t offset = m_vertexBuffers[slot].second;
        const size_t size = found->second.size > offset ? found->second.size - offset : 0;
        const D3D12_VERTEX_BUFFER_VIEW view{found->second.address + offset, static_cast<UINT>(size),
                                            pipeline.strides[slot]};
        m_list->IASetVertexBuffers(slot, 1, &view);
    }
    m_list->SetGraphicsRoot32BitConstants(kConstantRoot, static_cast<UINT>(m_constants.size()),
                                          m_constants.data(), 0);
    m_dirty = false;
    return true;
}

bool D3D12Device::prepareDraw() {
    if (!m_inPass || !m_pipelineMatchesPass || m_emptyScissor) return false;
    const auto pipeline = m_pipelines.find(m_pipeline);
    if (pipeline == m_pipelines.end()) return false;
    if ((pipeline->second.vertexSlots & m_vertexSlots) != pipeline->second.vertexSlots) {
        logging::error("d3d12", "draw is missing a vertex buffer");
        return false;
    }
    return !m_dirty || flushBindings();
}

void D3D12Device::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                       uint32_t firstInstance) {
    const std::lock_guard lock(m_mutex);
    if (vertexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    const std::array<uint32_t, 2> base{firstVertex, firstInstance};
    m_list->SetGraphicsRoot32BitConstants(kVertexInfoRoot, 2, base.data(), 0);
    m_list->DrawInstanced(vertexCount, instanceCount, firstVertex, firstInstance);
}

void D3D12Device::drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                              int32_t vertexOffset, uint32_t firstInstance) {
    const std::lock_guard lock(m_mutex);
    const auto indices = m_buffers.find(m_indexBuffer);
    if (indices == m_buffers.end()) {
        logging::error("d3d12", "indexed draw without an index buffer");
        return;
    }
    if (indexCount == 0 || instanceCount == 0 || !prepareDraw()) return;
    const size_t size =
        indices->second.size > m_indexOffset ? indices->second.size - m_indexOffset : 0;
    const D3D12_INDEX_BUFFER_VIEW view{
        indices->second.address + m_indexOffset, static_cast<UINT>(size),
        m_indexType == IndexType::Uint16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
    m_list->IASetIndexBuffer(&view);
    const std::array<uint32_t, 2> base{static_cast<uint32_t>(vertexOffset), firstInstance};
    m_list->SetGraphicsRoot32BitConstants(kVertexInfoRoot, 2, base.data(), 0);
    m_list->DrawIndexedInstanced(indexCount, instanceCount, firstIndex, vertexOffset,
                                 firstInstance);
}

void D3D12Device::setStorageTexture(uint32_t slot, TextureHandle texture, uint32_t mipLevel) {
    const std::lock_guard lock(m_mutex);
    if (slot >= m_limits.storageTextureSlots) return;
    const auto found = m_textures.find(texture.id);
    if (texture && (found == m_textures.end() || mipLevel >= found->second.uavs.size())) {
        logging::error("d3d12", "that texture has no storage level like this");
        texture = {};
    }
    m_boundStorage[slot] = texture.id;
    m_boundStorageLevels[slot] = texture ? mipLevel : 0;
}

bool D3D12Device::clearTexture(TextureHandle texture, Color value) {
    const std::lock_guard lock(m_mutex);
    const auto found = m_textures.find(texture.id);
    if (!m_recording || m_inPass || found == m_textures.end() || found->second.uavs.empty()) {
        logging::error("d3d12", "a storage texture is cleared inside a frame, outside a pass");
        return false;
    }

    Frame& frame = m_frames[m_frameIndex];
    const Texture& target = found->second;
    DescriptorTable table;
    if (!frame.views.allocate(static_cast<UINT>(target.uavs.size()), table)) return false;
    ID3D12DescriptorHeap* heaps[] = {frame.views.heap(), frame.samplers.heap()};
    m_list->SetDescriptorHeaps(heaps[1] ? 2 : 1, heaps);

    ID3D12Resource* resource = target.resource.Get();
    transition(m_list.Get(), resource, kSampled, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const UINT increment =
        m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const std::array<float, 4> floats{value.r, value.g, value.b, value.a};
    const std::array<UINT, 4> words{clearWord(value.r), 0, 0, 0};
    for (UINT level = 0; level < target.uavs.size(); ++level) {
        const D3D12_CPU_DESCRIPTOR_HANDLE cpu = frame.views.offset(table.cpu, level);
        const D3D12_GPU_DESCRIPTOR_HANDLE gpu{table.gpu.ptr + UINT64{level} * increment};
        m_device->CopyDescriptorsSimple(1, cpu, target.uavs[level],
                                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        if (target.shape.format == TextureFormat::R32Uint)
            m_list->ClearUnorderedAccessViewUint(gpu, target.uavs[level], resource, words.data(), 0,
                                                 nullptr);
        else
            m_list->ClearUnorderedAccessViewFloat(gpu, target.uavs[level], resource, floats.data(),
                                                  0, nullptr);
    }
    transition(m_list.Get(), resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSampled);
    m_dirty = true;
    return true;
}

void D3D12Device::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
    const std::lock_guard lock(m_mutex);
    const auto pipeline = m_pipelines.find(m_computePipeline);
    if (!m_recording || m_inPass || pipeline == m_pipelines.end()) {
        logging::error("d3d12", "dispatch needs a compute pipeline, outside a render pass");
        return;
    }

    Frame& frame = m_frames[m_frameIndex];
    DescriptorTable textures;
    const uint32_t textureSlots = m_limits.textureSlots;
    if (!frame.views.allocate(textureSlots + m_limits.storageTextureSlots, textures)) return;
    copyTextures(textures);
    for (uint32_t slot = 0; slot < textureSlots; ++slot)
        if (isStorageBound(m_boundTextures[slot]))
            m_device->CopyDescriptorsSimple(1, frame.views.offset(textures.cpu, slot),
                                            m_textures.at(m_defaultTexture.id).srv,
                                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    std::vector<ID3D12Resource*> written;
    for (uint32_t slot = 0; slot < m_limits.storageTextureSlots; ++slot) {
        const auto found = m_textures.find(m_boundStorage[slot]);
        const bool bound = found != m_textures.end();
        m_device->CopyDescriptorsSimple(1, frame.views.offset(textures.cpu, textureSlots + slot),
                                        bound ? found->second.uavs[m_boundStorageLevels[slot]]
                                              : m_nullStorage,
                                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        if (bound && std::ranges::find(written, found->second.resource.Get()) == written.end())
            written.push_back(found->second.resource.Get());
    }
    D3D12_GPU_DESCRIPTOR_HANDLE samplers{};
    if (!samplerTable(samplers)) return;
    const D3D12_GPU_DESCRIPTOR_HANDLE images{
        textures.gpu.ptr + UINT64{textureSlots} * m_device->GetDescriptorHandleIncrementSize(
                                                      D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)};

    ID3D12DescriptorHeap* heaps[] = {frame.views.heap(), frame.samplers.heap()};
    m_list->SetDescriptorHeaps(2, heaps);
    m_list->SetComputeRootSignature(m_computeSignature.Get());
    m_list->SetPipelineState(pipeline->second.state.Get());
    m_list->SetComputeRootDescriptorTable(kTextureTableRoot, textures.gpu);
    m_list->SetComputeRootDescriptorTable(kSamplerTableRoot, samplers);
    m_list->SetComputeRootDescriptorTable(kImageRoot, images);
    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot) {
        uint32_t offset = m_boundOffsets[slot];
        Buffer& buffer =
            boundBuffer(m_boundBuffers[slot], BufferUsage::Storage, m_defaultBuffer, offset);
        require(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        m_list->SetComputeRootUnorderedAccessView(kStorageRoot + slot, buffer.address + offset);
    }
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
        uint32_t offset = m_boundUniformOffsets[slot];
        const Buffer& buffer =
            boundBuffer(m_boundUniforms[slot], BufferUsage::Uniform, m_defaultUniform, offset);
        m_list->SetComputeRootConstantBufferView(kUniformRoot + slot, buffer.address + offset);
    }
    m_list->SetComputeRoot32BitConstants(kConstantRoot, static_cast<UINT>(m_constants.size()),
                                         m_constants.data(), 0);

    D3D12_RESOURCE_BARRIER ordering{};
    ordering.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    m_list->ResourceBarrier(1, &ordering);
    for (ID3D12Resource* resource : written)
        transition(m_list.Get(), resource, kSampled, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    m_list->Dispatch(groupsX, groupsY, groupsZ);
    for (ID3D12Resource* resource : written)
        transition(m_list.Get(), resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSampled);
    m_dirty = true;
}

} // namespace stratus::d3d12
