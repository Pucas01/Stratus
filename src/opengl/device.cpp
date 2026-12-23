#include "opengl/device.h"
#include "platform/platform_factory.h"
#include "stratus/log.h"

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
    m_es = desc.backend == Backend::OpenGLES;
    m_width = desc.width;
    m_height = desc.height;

    const auto platform = platform::createPlatform();
    m_context = platform->createGlContext(desc.window, desc.width, desc.height,
                                          {m_es, desc.validation, desc.vsync});
    if (!m_context || !loadFunctions(*m_context, m_gl)) return false;

    const auto* renderer = reinterpret_cast<const char*>(m_gl.GetString(GL_RENDERER));
    const auto* version = reinterpret_cast<const char*>(m_gl.GetString(GL_VERSION));
    m_adapterName = std::string(renderer ? renderer : "unknown") + ", " + (m_es ? "" : "OpenGL ") +
                    (version ? version : "");

    if (desc.validation) {
        m_gl.Enable(GL_DEBUG_OUTPUT);
        m_gl.Enable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
        m_gl.DebugMessageCallback(logMessage, nullptr);
    }
    m_gl.Disable(GL_DITHER);
#if defined(GL_PROGRAM_POINT_SIZE)
    if (!m_es) m_gl.Enable(GL_PROGRAM_POINT_SIZE);
#endif
    m_gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);

    m_gl.GenVertexArrays(1, &m_vertexArray);
    m_gl.BindVertexArray(m_vertexArray);
    m_gl.GenBuffers(1, &m_constantBuffer);
    m_gl.BindBuffer(GL_UNIFORM_BUFFER, m_constantBuffer);
    m_gl.BufferData(GL_UNIFORM_BUFFER, kMaxConstantBytes, nullptr, GL_DYNAMIC_DRAW);
    m_gl.GenFramebuffers(1, &m_framebuffer);
    m_gl.GenRenderbuffers(1, &m_colorBuffer);

    logging::info("gl", "using %s", m_adapterName.c_str());

    return createDefaultResources();
}

OpenGLDevice::~OpenGLDevice() {
    if (!m_context || !m_gl.Viewport || !m_context->makeCurrent()) return;
    for (auto& [id, pipeline] : m_pipelines)
        m_gl.DeleteProgram(pipeline.program);
    for (auto& [id, shader] : m_shaders)
        m_gl.DeleteShader(shader.name);
    for (auto& [id, buffer] : m_buffers)
        m_gl.DeleteBuffers(1, &buffer.name);
    for (auto& [id, texture] : m_textures) {
        m_gl.DeleteFramebuffers(1, &texture.framebuffer);
        m_gl.DeleteTextures(1, &texture.name);
    }
    for (auto& [id, sampler] : m_samplers)
        m_gl.DeleteSamplers(1, &sampler);
    m_gl.DeleteProgram(m_depthReadProgram);
    m_gl.DeleteBuffers(1, &m_constantBuffer);
    m_gl.DeleteVertexArrays(1, &m_vertexArray);
    m_gl.DeleteRenderbuffers(1, &m_colorBuffer);
    m_gl.DeleteFramebuffers(1, &m_framebuffer);
}

void OpenGLDevice::waitIdle() {
    m_gl.Finish();
}

} // namespace stratus::opengl
