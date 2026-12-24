#pragma once

/// @file imgui.h
/// @brief Dear ImGui renderer.

#include "stratus/stratus.h"

#include <imgui.h>

#include <memory>
#include <optional>

/// @brief Dear ImGui renderer, in the separate stratus::imgui library.
namespace stratus::imgui {

/// @brief Options for Renderer::create.
struct RendererDesc {
    /// Format of the target ImGui draws into. Leave empty for the window.
    std::optional<TextureFormat> targetFormat;
};

/// @brief Turns a texture into an ID for ImGui::Image.
inline ImTextureID textureId(TextureHandle texture) {
    return static_cast<ImTextureID>(texture.id);
}

/// @brief Draws ImGui draw data with a Device.
class Renderer {
public:
    /// @brief Creates a renderer. The ImGui context has to exist already.
    /// @return nullptr on failure.
    static std::unique_ptr<Renderer> create(Device& device, const RendererDesc& desc = {});
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    /// @brief Uploads changed ImGui textures. Call outside a render pass.
    void updateTextures(CommandList& commands, const ImDrawData& data);
    /// @brief Draws the data. Call inside a render pass.
    void draw(CommandList& commands, const ImDrawData& data);

private:
    explicit Renderer(Device& device) : m_device(device) {}

    bool init(const RendererDesc& desc);
    void updateTexture(CommandList& commands, ImTextureData& texture);
    void destroyTexture(ImTextureData& texture);
    void setState(CommandList& commands, const ImDrawData& data, const BufferSlice& vertices,
                  const BufferSlice& indices);

    Device& m_device;
    PipelineHandle m_pipeline;
    SamplerHandle m_sampler;
};

} // namespace stratus::imgui
