#pragma once

#include "opengl/functions.h"
#include "opengl/translate.h"
#include "platform/gl_context.h"
#include "stratus/stratus.h"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratus::opengl {

class OpenGLDevice final : public Device, public CommandList {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~OpenGLDevice() override;

    BufferHandle createBuffer(const BufferDesc& desc) override;
    TextureHandle createTexture(const TextureDesc& desc) override;
    SamplerHandle createSampler(const SamplerDesc& desc) override;
    ShaderHandle createShader(const ShaderDesc& desc) override;
    PipelineHandle createPipeline(const PipelineDesc& desc) override;
    void destroy(BufferHandle buffer) override;
    void destroy(TextureHandle texture) override;
    void destroy(SamplerHandle sampler) override;
    void destroy(ShaderHandle shader) override;
    void destroy(PipelineHandle pipeline) override;

    void resize(uint32_t width, uint32_t height) override;
    CommandList* beginFrame() override;
    void endFrame() override;
    bool readTexture(TextureHandle texture, std::span<std::byte> pixels) override;
    void waitIdle() override;
    const char* adapterName() const override { return m_adapterName.c_str(); }

    void beginRenderPass(const RenderPassDesc& desc) override;
    void endRenderPass() override;
    void setPipeline(PipelineHandle pipeline) override;
    void setTexture(uint32_t slot, TextureHandle texture) override;
    void setSampler(uint32_t slot, SamplerHandle sampler) override;
    void setBuffer(uint32_t slot, BufferHandle buffer) override;
    void setConstants(std::span<const std::byte> data) override;
    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
              uint32_t firstInstance) override;

private:
    struct Texture {
        GLuint name = 0;
        GLenum target = 0;
        GLuint framebuffer = 0;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    struct Shader {
        GLuint name = 0;
        ShaderStage stage = ShaderStage::Vertex;
        std::vector<SamplerBinding> samplers;
    };

    struct Pipeline {
        GLuint program = 0;
        GLint baseInstance = -1;
        std::vector<SamplerBinding> samplers;
        bool drawsToTexture = false;
    };

    OpenGLDevice() = default;

    bool init(const DeviceDesc& desc);
    bool createDefaultResources();
    bool resizeBackbuffer();
    void bindSamplers(const Pipeline& pipeline);
    void bindBuffers();

    std::unique_ptr<platform::IGlContext> m_context;
    Functions m_gl;
    bool m_es = false;
    bool m_headless = false;
    bool m_inPass = false;
    std::string m_adapterName;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_backbufferDirty = true;
    bool m_recording = false;
    uint32_t m_target = 0;
    GLuint m_framebuffer = 0;
    GLuint m_colorBuffer = 0;
    GLuint m_vertexArray = 0;
    GLuint m_constantBuffer = 0;

    uint32_t m_pipeline = 0;
    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundBuffers{};
    TextureHandle m_defaultTexture;
    TextureHandle m_defaultTextureArray;
    SamplerHandle m_defaultSampler;
    BufferHandle m_defaultBuffer;
    std::unordered_map<uint32_t, Texture> m_textures;
    std::unordered_map<uint32_t, GLuint> m_samplers;
    std::unordered_map<uint32_t, GLuint> m_buffers;
    std::unordered_map<uint32_t, Shader> m_shaders;
    std::unordered_map<uint32_t, Pipeline> m_pipelines;
    uint32_t m_nextId = 1;
};

} // namespace stratus::opengl
