#pragma once

#include "debug_groups.h"
#include "gpu_timer.h"
#include "handle_table.h"
#include "opengl/functions.h"
#include "opengl/program_cache.h"
#include "opengl/translate.h"
#include "platform/gl_context.h"
#include "stratus/stratus.h"
#include "texture_format.h"
#include "transient_pool.h"
#include "vertex_layout.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace stratus::opengl {

inline constexpr uint32_t kFramesInFlight = 2;
inline constexpr unsigned kMaxCompileContexts = 8;
inline constexpr uint32_t kCachedTextureUnits = 32;

struct GlFormat {
    GLenum internal = 0;
    GLenum layout = 0;
    GLenum type = 0;
};

class OpenGLDevice final : public Device, public CommandList {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~OpenGLDevice() override;

    BufferHandle createBuffer(const BufferDesc& desc) override;
    bool updateBuffer(BufferHandle buffer, uint32_t offset,
                      std::span<const std::byte> data) override;
    TextureHandle createTexture(const TextureDesc& desc) override;
    SamplerHandle createSampler(const SamplerDesc& desc) override;
    ShaderHandle createShader(const ShaderDesc& desc) override;
    PipelineHandle createPipeline(const PipelineDesc& desc) override;
    void destroy(BufferHandle buffer) override;
    void destroy(TextureHandle texture) override;
    void destroy(SamplerHandle sampler) override;
    void destroy(ShaderHandle shader) override;
    void destroy(PipelineHandle pipeline) override;
    void destroy(ReadbackHandle readback) override;

    bool supportsFormat(TextureFormat format) const override;
    bool supportsWireframe() const override { return !m_es; }
    bool supportsDepthClamp() const override { return m_hasDepthClamp; }
    uint32_t maxSamples() const override { return m_maxSamples; }
    const DeviceLimits& limits() const override { return m_limits; }
    std::vector<GpuTiming> timings() override;
    MemoryStats memoryStats() override;
    void resize(uint32_t width, uint32_t height) override;
    void setVsync(bool vsync) override;
    bool setWindow(const NativeWindow& window) override;
    CommandList* beginFrame() override;
    bool record(uint32_t parts,
                const std::function<void(CommandList&, uint32_t)>& draw) override;
    bool endFrame() override;
    bool isLost() const override;
    bool readTexture(TextureHandle texture, std::span<std::byte> pixels) override;
    void waitIdle() override;
    const char* adapterName() const override { return m_adapterName.c_str(); }

    void beginRenderPass(const RenderPassDesc& desc) override;
    void endRenderPass() override;
    void pushGroup(const char* name) override;
    void popGroup() override;
    void setPipeline(PipelineHandle pipeline) override;
    void setTexture(uint32_t slot, TextureHandle texture) override;
    void setSampler(uint32_t slot, SamplerHandle sampler) override;
    void setBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) override;
    void setUniformBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) override;
    BufferSlice writeTransient(std::span<const std::byte> data, BufferUsage usage) override;
    void setVertexBuffer(uint32_t slot, BufferHandle buffer, uint32_t offset) override;
    void setIndexBuffer(BufferHandle buffer, IndexType type, uint32_t offset) override;
    void setConstants(std::span<const std::byte> data) override;
    void setStencilReference(uint8_t reference) override;
    bool updateTexture(TextureHandle texture, const TextureRegion& region,
                       std::span<const std::byte> data) override;
    bool generateMipmaps(TextureHandle texture) override;
    bool blit(const BlitDesc& desc) override;
    ReadbackHandle readback(TextureHandle texture, std::span<const Rect> areas) override;
    ReadbackStatus collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) override;
    void setViewport(const Viewport& viewport) override;
    void setScissor(const Rect& scissor) override;
    void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                     int32_t vertexOffset, uint32_t firstInstance) override;
    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
              uint32_t firstInstance) override;

private:
    struct Texture {
        GLuint name = 0;
        GLenum target = 0;
        GLuint framebuffer = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        bool depth = false;
        TextureShape shape;
        GLuint resolved = 0;
    };

    struct Buffer {
        GLuint name = 0;
        BufferUsage usage = BufferUsage::Storage;
        size_t size = 0;
        bool transient = false;
        std::byte* mapped = nullptr;
    };

    struct VertexBinding {
        uint32_t buffer = 0;
        uint32_t offset = 0;
    };

    struct Shader {
        GLuint name = 0;
        ShaderStage stage = ShaderStage::Vertex;
        std::vector<SamplerBinding> samplers;
        std::string source;
    };

    struct Readback {
        GLuint buffer = 0;
        GLsync fence = nullptr;
        size_t size = 0;
        size_t sourceSize = 0;
        TextureFormat format = TextureFormat::RGBA8;
        bool depth = false;
        uint64_t serial = 0;
    };

    struct Pipeline {
        GLuint program = 0;
        GLint baseInstance = -1;
        std::vector<SamplerBinding> samplers;
        PassLayout layout;
        std::vector<VertexBufferLayout> vertexBuffers;
        std::vector<VertexAttribute> attributes;
        DepthState depth;
        StencilState stencil;
        CullMode cull = CullMode::None;
        std::vector<ColorTarget> targets;
        PrimitiveTopology topology = PrimitiveTopology::Triangles;
        FillMode fill = FillMode::Solid;
        bool depthClip = true;
    };

    struct Program {
        uint64_t shaders = 0;
        GLuint name = 0;
        uint32_t uses = 0;
        GLint baseInstance = -1;
    };

    struct BoundUnit {
        GLuint texture = 0;
        GLuint sampler = 0;
    };

    struct BoundRange {
        GLuint buffer = 0;
        size_t offset = 0;
        size_t size = 0;
        bool operator==(const BoundRange&) const = default;
    };

    struct BoundAttribute {
        GLuint buffer = 0;
        size_t offset = 0;
        uint32_t stride = 0;
        VertexFormat format = VertexFormat::Float;
        bool instanced = false;
        bool operator==(const BoundAttribute&) const = default;
    };

    struct Applied {
        uint32_t pipeline = 0;
        int64_t baseInstance = -1;
        bool constants = false;
        bool samplersCurrent = false;
        bool buffersCurrent = false;
        bool verticesCurrent = false;
        uint32_t firstInstance = 0;
        bool attributesKnown = false;
        uint32_t enabledAttributes = 0;
        GLuint indexBuffer = 0;
        int32_t baseVertex = 0;
        std::array<BoundUnit, kCachedTextureUnits> units{};
        std::array<BoundRange, kMaxBufferSlots> storage{};
        std::array<BoundRange, kMaxUniformSlots> uniforms{};
        std::array<BoundAttribute, kMaxVertexAttributes> attributes{};
    };

    class Scope {
    public:
        explicit Scope(OpenGLDevice& device) : m_device(device) { m_device.acquire(); }
        ~Scope() { m_device.release(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        OpenGLDevice& m_device;
    };

    class CompileScope {
    public:
        CompileScope(OpenGLDevice& device, bool recording);
        ~CompileScope();
        CompileScope(const CompileScope&) = delete;
        CompileScope& operator=(const CompileScope&) = delete;
        bool separate() const { return m_context != nullptr; }

    private:
        OpenGLDevice& m_device;
        platform::IGlContext* m_context = nullptr;
        std::optional<Scope> m_scope;
    };

    OpenGLDevice() = default;

    void createCompileContexts();

    BufferHandle makeBuffer(const BufferDesc& desc);
    TextureHandle makeTexture(const TextureDesc& desc);
    PipelineHandle makePipeline(const PipelineDesc& desc);
    void setName(GLenum kind, GLuint object, const char* name);
    void emitPushGroup(const char* name);
    void emitPopGroup();
    void createTimers();
    void beginTiming();
    void writeTimestamp(std::optional<uint32_t> query);

    void acquire();
    void release();
    bool recordingHere() const;
    void applyPending();
    bool attachFramebuffer(Texture& texture);

    bool init(const DeviceDesc& desc);
    bool createDefaultResources();
    void queryExtensions();
    void writeRegion(const Texture& texture, const TextureRegion& region,
                     std::span<const std::byte> data);
    bool resizeBackbuffer();
    BufferHandle allocateBuffer(size_t size, BufferUsage usage, const void* data, bool transient);
    void bindSamplers(const Pipeline& pipeline);
    void bindBuffers();
    bool isTarget(uint32_t texture) const;
    void querySamples();
    uint32_t sampleCounts() const { return m_maxSamples * 2 - 1; }
    TextureHandle createMultisampled(const TextureShape& shape);
    void attachResolve(TextureHandle texture);
    void copySamples(const Texture& source, GLuint target);
    GLuint resolveSamples(Texture& texture);
    bool readColor(const Texture& texture, std::span<std::byte> pixels);
    bool readDepth(const Texture& texture, std::span<std::byte> pixels);
    void dispatchDepthRead(const Texture& texture, std::span<const Rect> areas);
    void deleteReadback(const Readback& readback);
    bool createDepthReadProgram();
    void applyState(const Pipeline& pipeline, const Pipeline* previous);
    void attachDepthStencil(TextureHandle texture, uint32_t width, uint32_t height);
    const Pipeline* prepareDraw(uint32_t firstInstance, int32_t baseVertex);
    bool bindVertexBuffers(const Pipeline& pipeline, uint32_t firstInstance, int32_t baseVertex);
    void attach(GLenum framebuffer, GLenum attachment, GLenum target, GLuint name);
    void deleteStorage(const Texture& texture);
    void bindForUpload(BufferUsage usage, GLuint buffer);
    GLenum uploadTarget(BufferUsage usage) const;

    std::recursive_mutex m_mutex;
    std::condition_variable_any m_frameEnded;
    uint32_t m_contextDepth = 0;
    bool m_windowless = false;
    std::unique_ptr<platform::IGlContext> m_context;
    std::unique_ptr<platform::IGlContext> m_shared;
    std::vector<std::unique_ptr<platform::IGlContext>> m_compileContexts;
    std::vector<platform::IGlContext*> m_idleCompileContexts;
    std::mutex m_compileMutex;
    std::condition_variable m_compileIdle;
    std::thread::id m_recorder;
    bool m_usingShared = false;
    std::vector<GLsync> m_uploadFences;
    std::vector<uint32_t> m_pendingFramebuffers;
    std::vector<GLuint> m_deadFramebuffers;
    std::optional<bool> m_pendingVsync;
    uint32_t m_nextWidth = 0;
    uint32_t m_nextHeight = 0;
    Functions m_gl;
    bool m_es = false;
    bool m_headless = false;
    DebugGroups m_groups;
    std::vector<GpuTiming> m_timings;
    bool m_gpuTimings = false;
    bool m_hasTimers = false;
    std::array<std::array<GLuint, kTimerQueries>, kFramesInFlight> m_queries{};
    std::array<TimerSpans, kFramesInFlight> m_spans;
    bool m_hasDebug = false;
    DeviceLimits m_limits;
    bool m_inPass = false;
    bool m_hasS3tc = false;
    bool m_hasS3tcSrgb = false;
    bool m_hasBptc = false;
    bool m_hasAstc = false;
    bool m_hasNorm16 = false;
    bool m_hasBufferStorage = false;
    bool m_hasDepthClamp = false;
    std::array<GLsync, kFramesInFlight> m_frameFences{};
    float m_maxAnisotropy = 1.0f;
    uint32_t m_maxSamples = 1;
    std::string m_adapterName;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_backbufferDirty = true;
    bool m_recording = false;
    bool m_passHasDepth = false;
    uint8_t m_stencilReference = 0;
    uint32_t m_depthTarget = 0;
    uint32_t m_resolveTarget = 0;
    GLuint m_depthReadProgram = 0;
    SamplerHandle m_nearestSampler;
    uint32_t m_frameIndex = 0;
    uint64_t m_frameSerial = 0;
    HandleTable<Readback> m_readbacks;
    std::array<TransientPool, kFramesInFlight> m_transient;
    std::array<VertexBinding, kMaxVertexBuffers> m_vertexBindings{};
    VertexBinding m_indexBinding;
    IndexType m_indexType = IndexType::Uint16;
    uint32_t m_target = 0;
    std::array<uint32_t, kMaxColorTargets - 1> m_extraTargets{};
    PassLayout m_passLayout;
    GLuint m_framebuffer = 0;
    GLuint m_colorBuffer = 0;
    GLuint m_vertexArray = 0;
    std::array<GLuint, 2> m_copyFramebuffers{};
    GLuint m_constantBuffer = 0;
    std::array<std::byte, kMaxConstantBytes> m_constantData{};
    GLuint m_constantName = 0;
    size_t m_constantOffset = 0;

    uint32_t m_pipeline = 0;
    std::array<uint32_t, kMaxTextureSlots> m_boundTextures{};
    std::array<uint32_t, kMaxSamplerSlots> m_boundSamplers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundBuffers{};
    std::array<uint32_t, kMaxBufferSlots> m_boundOffsets{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniforms{};
    std::array<uint32_t, kMaxUniformSlots> m_boundUniformOffsets{};
    size_t m_maxUniformRange = 0;
    TextureHandle m_defaultTexture;
    TextureHandle m_defaultTextureArray;
    TextureHandle m_defaultTextureCube;
    SamplerHandle m_defaultSampler;
    BufferHandle m_defaultBuffer;
    BufferHandle m_defaultUniform;
    HandleTable<Texture> m_textures;
    HandleTable<GLuint> m_samplers;
    HandleTable<Buffer> m_buffers;
    HandleTable<Shader> m_shaders;
    HandleTable<Pipeline> m_pipelines;
    std::vector<Program> m_programs;
    ProgramCache m_programCache;
    bool compileShader(Shader& shader);
    GLuint linkProgram(Shader& vertex, Shader& fragment);
    void releaseProgram(GLuint name);
    void bindBlocks(GLuint program);
    Applied m_applied;
};

} // namespace stratus::opengl
