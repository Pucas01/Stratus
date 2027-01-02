#include "opengl/device.h"
#if defined(__EMSCRIPTEN__)
#include "platform/impl/web_context.h"
#else
#include "platform/platform_factory.h"
#endif
#include "stratus/log.h"

#include <algorithm>
#include <bit>
#include <string_view>
#include <thread>

namespace stratus::opengl {
namespace {

void STRATUS_GL_CALL logMessage(GLenum, GLenum type, GLuint, GLenum severity, GLsizei,
                                const GLchar* message, const void*) {
    if (severity == GL_DEBUG_SEVERITY_NOTIFICATION) return;
    if (type == GL_DEBUG_TYPE_ERROR || severity == GL_DEBUG_SEVERITY_HIGH)
        logging::error("gl", "%s", message);
    else if (severity == GL_DEBUG_SEVERITY_MEDIUM)
        logging::warn("gl", "%s", message);
    else
        logging::info("gl", "%s", message);
}

constexpr GLenum kMaxTextureMaxAnisotropy = 0x84FF;

} // namespace

std::unique_ptr<Device> OpenGLDevice::create(const DeviceDesc& desc) {
    std::unique_ptr<OpenGLDevice> device(new OpenGLDevice());
    if (!device->init(desc)) return nullptr;
    return device;
}

bool OpenGLDevice::init(const DeviceDesc& desc) {
    m_headless = desc.window.system == WindowSystem::None;
    if (!m_headless && !desc.window.window) {
        logging::error("gl", "no window");
        return false;
    }
    m_es = kWebGl || desc.backend == Backend::OpenGLES;
    m_width = m_nextWidth = desc.width;
    m_height = m_nextHeight = desc.height;

    const platform::GlContextDesc context{m_es, desc.validation, desc.vsync, desc.transparent};
#if defined(__EMSCRIPTEN__)
    m_context = platform::createWebGlContext(desc.window, context);
#else
    const auto platform = platform::createPlatform();
    m_context = platform->createGlContext(desc.window, desc.width, desc.height, context);
#endif
    if (!m_context || !loadFunctions(*m_context, m_gl)) return false;
    m_shared = m_context->createShared();
    if (m_shared && m_shared->makeCurrent()) {
        if (desc.validation) {
            m_gl.Enable(GL_DEBUG_OUTPUT);
            m_gl.Enable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
            m_gl.DebugMessageCallback(logMessage, nullptr);
        }
        m_gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
        m_shared->releaseCurrent();
        createCompileContexts();
    } else {
        if (!kWebGl)
            logging::warn("gl", "no shared context, other threads wait for the frame to end");
        m_shared.reset();
    }
    const Scope scope(*this);

    const auto* renderer = reinterpret_cast<const char*>(m_gl.GetString(GL_RENDERER));
    const auto* version = reinterpret_cast<const char*>(m_gl.GetString(GL_VERSION));
    m_adapterName = std::string(renderer ? renderer : "unknown") + ", " + (m_es ? "" : "OpenGL ") +
                    (version ? version : "");

    if (desc.validation && !kWebGl) {
        m_gl.Enable(GL_DEBUG_OUTPUT);
        m_gl.Enable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
        m_gl.DebugMessageCallback(logMessage, nullptr);
    }
    queryExtensions();
    querySamples();
    m_programCache.init(m_gl, desc.cacheDirectory, m_es);
    m_gpuTimings = desc.gpuTimings;
    createTimers();
#if !defined(__ANDROID__) && !defined(__EMSCRIPTEN__)
    if (!m_es && !m_gl.PolygonMode) {
        logging::error("gl", "glPolygonMode is missing");
        return false;
    }
#endif
    GLint uniformRange = 0;
    m_gl.GetIntegerv(GL_MAX_UNIFORM_BLOCK_SIZE, &uniformRange);
    m_maxUniformRange = std::min<size_t>(static_cast<size_t>(uniformRange), kMaxUniformBytes);
    const auto integer = [this](GLenum name) {
        GLint value = 0;
        m_gl.GetIntegerv(name, &value);
        return static_cast<uint32_t>(value);
    };
    m_limits = {integer(GL_MAX_TEXTURE_SIZE), integer(GL_MAX_CUBE_MAP_TEXTURE_SIZE),
                integer(GL_MAX_ARRAY_TEXTURE_LAYERS), static_cast<uint32_t>(m_maxUniformRange),
                m_maxAnisotropy};
    m_limits.textureSlots = resolveSlots(desc.textureSlots, kMaxTextureSlots,
                                         integer(GL_MAX_TEXTURE_IMAGE_UNITS), "texture", "gl");
    m_limits.storageBuffers = !kWebGl;
    m_gl.Disable(GL_DITHER);
#if defined(GL_PROGRAM_POINT_SIZE)
    if (!m_es) m_gl.Enable(GL_PROGRAM_POINT_SIZE);
    if (!m_es) m_gl.Enable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
#endif
    m_gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);

    m_gl.GenVertexArrays(1, &m_vertexArray);
    m_gl.BindVertexArray(m_vertexArray);
    m_gl.GenBuffers(1, &m_constantBuffer);
    m_gl.BindBuffer(GL_UNIFORM_BUFFER, m_constantBuffer);
    m_gl.BufferData(GL_UNIFORM_BUFFER, kMaxConstantBytes, nullptr, GL_DYNAMIC_DRAW);
    m_gl.GenFramebuffers(1, &m_framebuffer);
    m_gl.GenRenderbuffers(1, &m_colorBuffer);
    m_gl.GenFramebuffers(2, m_copyFramebuffers.data());

    logging::info("gl", "using %s", m_adapterName.c_str());

    return createDefaultResources();
}

OpenGLDevice::~OpenGLDevice() {
    if (!m_context || !m_gl.Viewport || !m_context->makeCurrent()) return;
    m_recording = false;
    for (const GLsync fence : m_uploadFences)
        m_gl.DeleteSync(fence);
    for (const GLuint framebuffer : m_deadFramebuffers)
        m_gl.DeleteFramebuffers(1, &framebuffer);
    for (const Program& program : m_programs)
        m_gl.DeleteProgram(program.name);
    m_shaders.forEach([this](const Shader& shader) { m_gl.DeleteShader(shader.name); });
    m_buffers.forEach([this](const Buffer& buffer) { m_gl.DeleteBuffers(1, &buffer.name); });
    m_textures.forEach([this](const Texture& texture) {
        m_gl.DeleteFramebuffers(1, &texture.framebuffer);
        deleteStorage(texture);
    });
    m_samplers.forEach([this](const GLuint sampler) { m_gl.DeleteSamplers(1, &sampler); });
    m_readbacks.forEach([this](const Readback& readback) { deleteReadback(readback); });
    for (const GLsync fence : m_frameFences)
        if (fence) m_gl.DeleteSync(fence);
    if (m_depthReadProgram) m_gl.DeleteProgram(m_depthReadProgram);
    m_gl.DeleteBuffers(1, &m_constantBuffer);
    m_gl.DeleteVertexArrays(1, &m_vertexArray);
    m_gl.DeleteRenderbuffers(1, &m_colorBuffer);
    m_gl.DeleteFramebuffers(1, &m_framebuffer);
    m_gl.DeleteFramebuffers(2, m_copyFramebuffers.data());
}

void OpenGLDevice::createCompileContexts() {
    const unsigned count =
        std::clamp(std::thread::hardware_concurrency() / 2, 1u, kMaxCompileContexts);
    for (unsigned i = 0; i < count; ++i) {
        std::unique_ptr<platform::IGlContext> context = m_context->createShared();
        if (!context) return;
        m_idleCompileContexts.push_back(context.get());
        m_compileContexts.push_back(std::move(context));
    }
}

OpenGLDevice::CompileScope::CompileScope(OpenGLDevice& device, bool recording)
    : m_device(device) {
    if (!recording && !device.m_compileContexts.empty()) {
        std::unique_lock lock(device.m_compileMutex);
        device.m_compileIdle.wait(lock, [&] { return !device.m_idleCompileContexts.empty(); });
        m_context = device.m_idleCompileContexts.back();
        device.m_idleCompileContexts.pop_back();
        lock.unlock();
        if (m_context->makeCurrent()) return;
        lock.lock();
        device.m_idleCompileContexts.push_back(m_context);
        device.m_compileIdle.notify_one();
        m_context = nullptr;
    }
    m_scope.emplace(device);
}

OpenGLDevice::CompileScope::~CompileScope() {
    if (!m_context) return;
    m_context->releaseCurrent();
    {
        const std::lock_guard lock(m_device.m_compileMutex);
        m_device.m_idleCompileContexts.push_back(m_context);
    }
    m_device.m_compileIdle.notify_one();
}

void OpenGLDevice::waitIdle() {
    const Scope scope(*this);
    if (m_usingShared)
        for (const GLsync fence : m_frameFences)
            if (fence) m_gl.ClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED);
    m_gl.Finish();
}

void OpenGLDevice::setVsync(bool vsync) {
    const std::lock_guard lock(m_mutex);
    if (m_headless) return;
    m_pendingVsync = vsync;
    if (!m_recording) const Scope scope(*this);
}

bool OpenGLDevice::recordingHere() const {
    return m_recording && m_recorder == std::this_thread::get_id();
}

void OpenGLDevice::acquire() {
    m_mutex.lock();
    if (m_contextDepth++ != 0) return;
    if (!recordingHere()) {
        if (m_recording && m_shared) {
            m_usingShared = true;
            m_shared->makeCurrent();
            m_applied = {};
            return;
        }
        if (m_recording) {
            m_contextDepth = 0;
            m_frameEnded.wait(m_mutex, [this] { return !m_recording; });
            m_contextDepth = 1;
        }
        m_context->makeCurrent();
    }
    applyPending();
}

void OpenGLDevice::applyPending() {
    for (const GLsync fence : m_uploadFences) {
        m_gl.WaitSync(fence, 0, GL_TIMEOUT_IGNORED);
        m_gl.DeleteSync(fence);
    }
    if (!m_uploadFences.empty()) m_applied = {};
    m_uploadFences.clear();

    if (!m_inPass) {
        for (const uint32_t id : m_pendingFramebuffers) {
            if (Texture* found = m_textures.find(id)) attachFramebuffer(*found);
        }
        m_pendingFramebuffers.clear();
        for (const GLuint framebuffer : m_deadFramebuffers)
            m_gl.DeleteFramebuffers(1, &framebuffer);
        m_deadFramebuffers.clear();
    }

    if (m_pendingVsync && !m_recording) {
        m_context->setVsync(*m_pendingVsync);
        m_pendingVsync.reset();
    }
}

void OpenGLDevice::release() {
    if (--m_contextDepth == 0) {
        if (m_usingShared) {
            m_uploadFences.push_back(m_gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0));
            m_gl.Flush();
            m_shared->releaseCurrent();
            m_usingShared = false;
        } else if (!recordingHere()) {
            m_context->releaseCurrent();
        }
    }
    m_mutex.unlock();
}

void OpenGLDevice::querySamples() {
    GLint color = 1;
    GLint depth = 1;
    if constexpr (kWebGl) {
        m_gl.GetIntegerv(GL_MAX_SAMPLES, &color);
        depth = color;
    } else {
        m_gl.GetIntegerv(GL_MAX_COLOR_TEXTURE_SAMPLES, &color);
        m_gl.GetIntegerv(GL_MAX_DEPTH_TEXTURE_SAMPLES, &depth);
    }
    m_maxSamples = std::bit_floor(static_cast<uint32_t>(std::max(std::min(color, depth), 1)));
}

void OpenGLDevice::queryExtensions() {
    GLint count = 0;
    m_gl.GetIntegerv(GL_NUM_EXTENSIONS, &count);
    bool anisotropy = false;
    bool viewportArray = !m_es;
    m_hasBptc = !m_es;
    m_hasAstc = m_es && !kWebGl;
    m_hasDepthClamp = !m_es;
    for (GLint i = 0; i < count; ++i) {
        const auto* name =
            reinterpret_cast<const char*>(m_gl.GetStringi(GL_EXTENSIONS, static_cast<GLuint>(i)));
        const std::string_view extension = name ? name : "";
        if (extension == "GL_EXT_texture_compression_s3tc") m_hasS3tc = true;
        if (kWebGl && extension == "GL_WEBGL_compressed_texture_s3tc") m_hasS3tc = true;
        if (kWebGl && extension == "GL_WEBGL_compressed_texture_s3tc_srgb") m_hasS3tcSrgb = true;
        if (kWebGl && extension == "GL_WEBGL_compressed_texture_astc") m_hasAstc = true;
        if (extension == "GL_EXT_texture_sRGB" ||
            extension == "GL_EXT_texture_compression_s3tc_srgb")
            m_hasS3tcSrgb = true;
        if (extension == "GL_EXT_texture_compression_bptc") m_hasBptc = true;
        if (extension == "GL_KHR_texture_compression_astc_ldr") m_hasAstc = true;
        if (extension == "GL_EXT_depth_clamp") m_hasDepthClamp = true;
        if (extension == "GL_EXT_texture_norm16") m_hasNorm16 = true;
        if (extension == "GL_OES_viewport_array") viewportArray = true;
        if (extension == "GL_KHR_debug")
            m_hasDebug = m_gl.ObjectLabel && m_gl.PushDebugGroup && m_gl.PopDebugGroup;
        if (extension == "GL_ARB_buffer_storage" || extension == "GL_EXT_buffer_storage")
            m_hasBufferStorage = m_gl.BufferStorage != nullptr;
        if (extension == "GL_EXT_texture_filter_anisotropic" ||
            extension == "GL_ARB_texture_filter_anisotropic")
            anisotropy = true;
    }
    if (!viewportArray) m_gl.ViewportIndexedf = nullptr;
    if (anisotropy) m_gl.GetFloatv(kMaxTextureMaxAnisotropy, &m_maxAnisotropy);
}

} // namespace stratus::opengl
