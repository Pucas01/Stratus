#pragma once

#include "stratus/stratus.h"

#include <imgui.h>

#include <memory>
#include <optional>

namespace stratus::imgui {

struct RendererDesc {
    std::optional<TextureFormat> targetFormat;
};

inline ImTextureID textureId(TextureHandle texture) {
    return static_cast<ImTextureID>(texture.id);
}

class Renderer {
public:
    static std::unique_ptr<Renderer> create(Device& device, const RendererDesc& desc = {});
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void updateTextures(CommandList& commands, const ImDrawData& data);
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
