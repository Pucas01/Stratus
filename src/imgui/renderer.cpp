#include "stratus/imgui.h"
#include "stratus/log.h"
#include "stratus/shader_compiler.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "imgui_shader.h"

namespace stratus::imgui {
namespace {

struct Constants {
    std::array<float, 2> scale;
    std::array<float, 2> translate;
};

constexpr IndexType kIndexType =
    sizeof(ImDrawIdx) == sizeof(uint16_t) ? IndexType::Uint16 : IndexType::Uint32;

ShaderHandle loadShader(Device& device, ShaderCompiler& compiler, ShaderStage stage,
                        const char* entryPoint) {
    const std::vector<std::byte> code = compiler.compile({stage, kImGuiShader, entryPoint});
    if (code.empty()) return {};
    return device.createShader({stage, code});
}

std::span<const std::byte> pixelRow(ImTextureData& texture, int x, int y, int width) {
    const auto* row = static_cast<const std::byte*>(texture.GetPixelsAt(x, y));
    return {row, static_cast<size_t>(width) * static_cast<size_t>(texture.BytesPerPixel)};
}

} // namespace

std::unique_ptr<Renderer> Renderer::create(Device& device, const RendererDesc& desc) {
    if (!ImGui::GetCurrentContext()) {
        logging::error("imgui", "create the ImGui context first");
        return nullptr;
    }
    std::unique_ptr<Renderer> renderer(new Renderer(device));
    if (!renderer->init(desc)) return nullptr;
    return renderer;
}

bool Renderer::init(const RendererDesc& desc) {
    ImGuiIO& io = ImGui::GetIO();
    io.BackendRendererName = "stratus";
    io.BackendFlags |=
        ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures;

    const std::unique_ptr<ShaderCompiler> compiler = createShaderCompiler();
    const ShaderHandle vertex = loadShader(m_device, *compiler, ShaderStage::Vertex, "vsMain");
    const ShaderHandle fragment = loadShader(m_device, *compiler, ShaderStage::Fragment, "psMain");

    constexpr std::array<VertexBufferLayout, 1> kBuffers{{{sizeof(ImDrawVert)}}};
    const std::array<VertexAttribute, 3> attributes{{
        {0, 0, VertexFormat::Float2, offsetof(ImDrawVert, pos)},
        {1, 0, VertexFormat::Float2, offsetof(ImDrawVert, uv)},
        {2, 0, VertexFormat::UByte4Norm, offsetof(ImDrawVert, col)},
    }};
    PipelineDesc pipeline;
    pipeline.vertex = vertex;
    pipeline.fragment = fragment;
    pipeline.colorFormat = desc.targetFormat;
    pipeline.vertexBuffers = kBuffers;
    pipeline.attributes = attributes;
    pipeline.blend.enabled = true;
    m_pipeline = m_device.createPipeline(pipeline);
    m_device.destroy(vertex);
    m_device.destroy(fragment);
    m_sampler = m_device.createSampler({});
    return m_pipeline && m_sampler;
}

Renderer::~Renderer() {
    if (ImGui::GetCurrentContext()) {
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures)
            if (texture->RefCount == 1) destroyTexture(*texture);
        ImGuiIO& io = ImGui::GetIO();
        io.BackendRendererName = nullptr;
        io.BackendFlags &=
            ~(ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures);
    }
    m_device.destroy(m_pipeline);
    m_device.destroy(m_sampler);
}

void Renderer::updateTextures(CommandList& commands, const ImDrawData& data) {
    if (!data.Textures) return;
    for (ImTextureData* texture : *data.Textures)
        if (texture->Status != ImTextureStatus_OK) updateTexture(commands, *texture);
}

void Renderer::updateTexture(CommandList& commands, ImTextureData& texture) {
    if (texture.Status == ImTextureStatus_WantDestroy) {
        if (texture.UnusedFrames > 0) destroyTexture(texture);
        return;
    }
    if (texture.Status != ImTextureStatus_WantCreate &&
        texture.Status != ImTextureStatus_WantUpdates)
        return;
    if (texture.Format != ImTextureFormat_RGBA32) {
        logging::error("imgui", "only RGBA32 ImGui textures are supported");
        return;
    }

    if (texture.Status == ImTextureStatus_WantCreate) {
        const auto row = pixelRow(texture, 0, 0, texture.Width);
        const TextureHandle created = m_device.createTexture(
            {.width = static_cast<uint32_t>(texture.Width),
             .height = static_cast<uint32_t>(texture.Height),
             .data = {row.data(), row.size() * static_cast<size_t>(texture.Height)}});
        if (!created) return;
        texture.SetTexID(textureId(created));
    } else {
        const ImTextureRect& area = texture.UpdateRect;
        std::vector<std::byte> pixels;
        for (int y = area.y; y < area.y + area.h; ++y) {
            const auto row = pixelRow(texture, area.x, y, area.w);
            pixels.insert(pixels.end(), row.begin(), row.end());
        }
        const TextureHandle target{static_cast<uint32_t>(texture.GetTexID())};
        if (!commands.updateTexture(target, {area.x, area.y, area.w, area.h}, pixels)) return;
    }
    texture.SetStatus(ImTextureStatus_OK);
}

void Renderer::destroyTexture(ImTextureData& texture) {
    if (texture.GetTexID() != ImTextureID_Invalid)
        m_device.destroy(TextureHandle{static_cast<uint32_t>(texture.GetTexID())});
    texture.SetTexID(ImTextureID_Invalid);
    texture.SetStatus(ImTextureStatus_Destroyed);
}

void Renderer::setState(CommandList& commands, const ImDrawData& data, const BufferSlice& vertices,
                        const BufferSlice& indices) {
    const float scaleX = 2.0f / data.DisplaySize.x;
    const float scaleY = -2.0f / data.DisplaySize.y;
    const Constants constants{
        {scaleX, scaleY}, {-1.0f - data.DisplayPos.x * scaleX, 1.0f - data.DisplayPos.y * scaleY}};

    commands.setPipeline(m_pipeline);
    commands.setViewport({.width = data.DisplaySize.x * data.FramebufferScale.x,
                          .height = data.DisplaySize.y * data.FramebufferScale.y});
    commands.setSampler(0, m_sampler);
    commands.setVertexBuffer(0, vertices.buffer, vertices.offset);
    commands.setIndexBuffer(indices.buffer, kIndexType, indices.offset);
    commands.setConstants(std::as_bytes(std::span(&constants, 1)));
}

void Renderer::draw(CommandList& commands, const ImDrawData& data) {
    const float width = data.DisplaySize.x * data.FramebufferScale.x;
    const float height = data.DisplaySize.y * data.FramebufferScale.y;
    if (width < 1.0f || height < 1.0f || data.TotalVtxCount <= 0) return;

    std::vector<ImDrawVert> vertexData;
    std::vector<ImDrawIdx> indexData;
    vertexData.reserve(static_cast<size_t>(data.TotalVtxCount));
    indexData.reserve(static_cast<size_t>(data.TotalIdxCount));
    for (const ImDrawList* list : data.CmdLists) {
        vertexData.insert(vertexData.end(), list->VtxBuffer.begin(), list->VtxBuffer.end());
        indexData.insert(indexData.end(), list->IdxBuffer.begin(), list->IdxBuffer.end());
    }
    const BufferSlice vertices =
        commands.writeTransient(std::as_bytes(std::span(vertexData)), BufferUsage::Vertex);
    const BufferSlice indices =
        commands.writeTransient(std::as_bytes(std::span(indexData)), BufferUsage::Index);
    if (!vertices || !indices) return;
    setState(commands, data, vertices, indices);

    uint32_t firstVertex = 0;
    uint32_t firstIndex = 0;
    for (const ImDrawList* list : data.CmdLists) {
        for (const ImDrawCmd& command : list->CmdBuffer) {
            if (command.UserCallback) {
                if (command.UserCallback == ImDrawCallback_ResetRenderState)
                    setState(commands, data, vertices, indices);
                else
                    command.UserCallback(list, &command);
                continue;
            }
            const auto edge = [&](float value, float origin, float scale, float limit) {
                return std::clamp((value - origin) * scale, 0.0f, limit);
            };
            const float left =
                edge(command.ClipRect.x, data.DisplayPos.x, data.FramebufferScale.x, width);
            const float top =
                edge(command.ClipRect.y, data.DisplayPos.y, data.FramebufferScale.y, height);
            const float right =
                edge(command.ClipRect.z, data.DisplayPos.x, data.FramebufferScale.x, width);
            const float bottom =
                edge(command.ClipRect.w, data.DisplayPos.y, data.FramebufferScale.y, height);
            const auto clipWidth = static_cast<uint32_t>(right - left);
            const auto clipHeight = static_cast<uint32_t>(bottom - top);
            if (clipWidth == 0 || clipHeight == 0) continue;

            commands.setScissor(
                {static_cast<int32_t>(left), static_cast<int32_t>(top), clipWidth, clipHeight});
            commands.setTexture(0, {static_cast<uint32_t>(command.GetTexID())});
            commands.drawIndexed(command.ElemCount, 1, firstIndex + command.IdxOffset,
                                 static_cast<int32_t>(firstVertex + command.VtxOffset));
        }
        firstVertex += static_cast<uint32_t>(list->VtxBuffer.Size);
        firstIndex += static_cast<uint32_t>(list->IdxBuffer.Size);
    }
}

} // namespace stratus::imgui
