#define EGL_NO_X11

#include "platform/impl/egl_context.h"
#include "stratus/log.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <map>
#include <mutex>

#if !defined(__ANDROID__)
#include <wayland-egl.h>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace stratus::platform::impl {
namespace {

std::mutex s_displayMutex;
std::map<EGLDisplay, uint32_t> s_displayUsers;

constexpr EGLint kColorBits = 8;
constexpr EGLint kHeadlessSize = 1;
constexpr EGLint kDesktopMajor = 4;
constexpr EGLint kDesktopMinor = 3;
constexpr EGLint kEsMajor = 3;
constexpr EGLint kEsMinor = 2;

class EglContext final : public IGlContext {
public:
    EglContext() = default;
    ~EglContext() override;

    bool init(const NativeWindow& window, uint32_t width, uint32_t height,
              const GlContextDesc& desc);

    std::unique_ptr<IGlContext> createShared() override;
    bool makeCurrent() override;
    void releaseCurrent() override;
    void* procAddress(const char* name) const override;
    void resize(int width, int height) override;
#if defined(__ANDROID__)
    bool setWindow(const NativeWindow& window) override;
#endif
    void swapBuffers() override;
    void setVsync(bool vsync) override;

private:
    bool openDisplay(const NativeWindow& window);
    bool chooseConfig(bool es, EGLint surfaceType, EGLConfig& config) const;
    bool createSurface(const NativeWindow& window, EGLConfig config, uint32_t width,
                       uint32_t height);

    EGLDisplay m_display = EGL_NO_DISPLAY;
    EGLSurface m_surface = EGL_NO_SURFACE;
    EGLContext m_context = EGL_NO_CONTEXT;
    EGLenum m_api = EGL_OPENGL_API;
    EGLConfig m_config = nullptr;
    std::vector<EGLint> m_attributes;
    bool m_shared = false;
    bool m_vsync = true;
#if !defined(__ANDROID__)
    wl_egl_window* m_waylandWindow = nullptr;
#endif
};

bool fail(const char* what) {
    logging::error("egl", "%s failed (EGL 0x%x)", what, static_cast<unsigned>(eglGetError()));
    return false;
}

EGLDisplay headlessDisplay() {
#if !defined(__ANDROID__)
    const char* extensions = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
    if (extensions && std::strstr(extensions, "EGL_MESA_platform_surfaceless"))
        return eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
#endif
    return eglGetDisplay(EGL_DEFAULT_DISPLAY);
}

bool EglContext::openDisplay(const NativeWindow& window) {
    switch (window.system) {
        case WindowSystem::None: m_display = headlessDisplay(); break;
#if defined(__ANDROID__)
        case WindowSystem::Android: m_display = eglGetDisplay(EGL_DEFAULT_DISPLAY); break;
#else
        case WindowSystem::Wayland:
            m_display = eglGetPlatformDisplay(EGL_PLATFORM_WAYLAND_KHR, window.display, nullptr);
            break;
        case WindowSystem::Xlib:
            m_display = eglGetPlatformDisplay(EGL_PLATFORM_X11_KHR, window.display, nullptr);
            break;
#endif
        default: break;
    }
    if (m_display == EGL_NO_DISPLAY) return fail("eglGetDisplay");
    const std::lock_guard lock(s_displayMutex);
    if (!eglInitialize(m_display, nullptr, nullptr)) return fail("eglInitialize");
    ++s_displayUsers[m_display];
    return true;
}

bool EglContext::chooseConfig(bool es, EGLint surfaceType, EGLConfig& config) const {
    const std::array<EGLint, 11> attributes{EGL_SURFACE_TYPE,
                                            surfaceType,
                                            EGL_RENDERABLE_TYPE,
                                            es ? EGL_OPENGL_ES3_BIT : EGL_OPENGL_BIT,
                                            EGL_RED_SIZE,
                                            kColorBits,
                                            EGL_GREEN_SIZE,
                                            kColorBits,
                                            EGL_BLUE_SIZE,
                                            kColorBits,
                                            EGL_NONE};
    EGLint count = 0;
    if (!eglChooseConfig(m_display, attributes.data(), nullptr, 0, &count) || count == 0)
        return fail("eglChooseConfig");
    std::vector<EGLConfig> configs(static_cast<size_t>(count));
    if (!eglChooseConfig(m_display, attributes.data(), configs.data(), count, &count))
        return fail("eglChooseConfig");

    config = configs.front();
    for (EGLConfig candidate : configs) {
        EGLint red = 0;
        EGLint alpha = 0;
        eglGetConfigAttrib(m_display, candidate, EGL_RED_SIZE, &red);
        eglGetConfigAttrib(m_display, candidate, EGL_ALPHA_SIZE, &alpha);
        if (red == kColorBits && alpha == 0) {
            config = candidate;
            break;
        }
    }
    return true;
}

bool EglContext::createSurface(const NativeWindow& window, EGLConfig config,
                               [[maybe_unused]] uint32_t width, [[maybe_unused]] uint32_t height) {
    if (window.system == WindowSystem::None) {
        const std::array<EGLint, 5> size{EGL_WIDTH, kHeadlessSize, EGL_HEIGHT, kHeadlessSize,
                                         EGL_NONE};
        m_surface = eglCreatePbufferSurface(m_display, config, size.data());
        return m_surface != EGL_NO_SURFACE || fail("eglCreatePbufferSurface");
    }
#if defined(__ANDROID__)
    m_surface = eglCreateWindowSurface(m_display, config,
                                       static_cast<EGLNativeWindowType>(window.window), nullptr);
#else
    if (window.system == WindowSystem::Wayland) {
        m_waylandWindow = wl_egl_window_create(static_cast<wl_surface*>(window.window),
                                               static_cast<int>(width), static_cast<int>(height));
        if (!m_waylandWindow) return fail("wl_egl_window_create");
        m_surface = eglCreatePlatformWindowSurface(m_display, config, m_waylandWindow, nullptr);
    } else {
        unsigned long xid = reinterpret_cast<uintptr_t>(window.window);
        m_surface = eglCreatePlatformWindowSurface(m_display, config, &xid, nullptr);
    }
#endif
    return m_surface != EGL_NO_SURFACE || fail("eglCreateWindowSurface");
}

bool EglContext::init(const NativeWindow& window, uint32_t width, uint32_t height,
                      const GlContextDesc& desc) {
    if (!openDisplay(window)) return false;

    m_api = desc.es ? EGL_OPENGL_ES_API : EGL_OPENGL_API;
    if (!eglBindAPI(m_api)) return fail("eglBindAPI");

    EGLConfig config = nullptr;
    const EGLint surfaceType =
        window.system == WindowSystem::None ? EGL_PBUFFER_BIT : EGL_WINDOW_BIT;
    if (!chooseConfig(desc.es, surfaceType, config) ||
        !createSurface(window, config, width, height))
        return false;

    std::vector<EGLint> attributes{EGL_CONTEXT_MAJOR_VERSION, desc.es ? kEsMajor : kDesktopMajor,
                                   EGL_CONTEXT_MINOR_VERSION, desc.es ? kEsMinor : kDesktopMinor};
    if (!desc.es) {
        attributes.push_back(EGL_CONTEXT_OPENGL_PROFILE_MASK);
        attributes.push_back(EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT);
    }
    if (desc.debug) {
        attributes.push_back(EGL_CONTEXT_OPENGL_DEBUG);
        attributes.push_back(EGL_TRUE);
    }
    attributes.push_back(EGL_NONE);
    m_config = config;
    m_attributes = attributes;

    m_context = eglCreateContext(m_display, config, EGL_NO_CONTEXT, attributes.data());
    if (m_context == EGL_NO_CONTEXT) return fail("eglCreateContext");
    if (!makeCurrent()) return false;
    setVsync(desc.vsync);
    return true;
}

std::unique_ptr<IGlContext> EglContext::createShared() {
    auto shared = std::make_unique<EglContext>();
    shared->m_shared = true;
    shared->m_display = m_display;
    shared->m_api = m_api;

    const char* extensions = eglQueryString(m_display, EGL_EXTENSIONS);
    if (!extensions || !std::strstr(extensions, "EGL_KHR_surfaceless_context")) {
        const std::array<EGLint, 5> size{EGL_WIDTH, kHeadlessSize, EGL_HEIGHT, kHeadlessSize,
                                         EGL_NONE};
        shared->m_surface = eglCreatePbufferSurface(m_display, m_config, size.data());
        if (shared->m_surface == EGL_NO_SURFACE) return nullptr;
    }
    if (!eglBindAPI(m_api)) return nullptr;
    shared->m_context = eglCreateContext(m_display, m_config, m_context, m_attributes.data());
    if (shared->m_context == EGL_NO_CONTEXT) return nullptr;
    return shared;
}

EglContext::~EglContext() {
    if (m_display == EGL_NO_DISPLAY) return;
    if (m_shared) {
        if (m_context != EGL_NO_CONTEXT) eglDestroyContext(m_display, m_context);
        if (m_surface != EGL_NO_SURFACE) eglDestroySurface(m_display, m_surface);
        return;
    }
    eglMakeCurrent(m_display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (m_context != EGL_NO_CONTEXT) eglDestroyContext(m_display, m_context);
    if (m_surface != EGL_NO_SURFACE) eglDestroySurface(m_display, m_surface);
#if !defined(__ANDROID__)
    if (m_waylandWindow) wl_egl_window_destroy(m_waylandWindow);
#endif
    const std::lock_guard lock(s_displayMutex);
    const auto users = s_displayUsers.find(m_display);
    if (users != s_displayUsers.end() && --users->second == 0) {
        eglTerminate(m_display);
        s_displayUsers.erase(users);
    }
}

bool EglContext::makeCurrent() {
    if (!eglBindAPI(m_api) || !eglMakeCurrent(m_display, m_surface, m_surface, m_context))
        return fail("eglMakeCurrent");
    return true;
}

#if defined(__ANDROID__)
bool EglContext::setWindow(const NativeWindow& window) {
    releaseCurrent();
    if (m_surface != EGL_NO_SURFACE) eglDestroySurface(m_display, m_surface);
    m_surface = EGL_NO_SURFACE;
    if (!window.window) return true;
    if (!createSurface(window, m_config, 0, 0) || !makeCurrent()) return false;
    setVsync(m_vsync);
    return true;
}
#endif

void EglContext::setVsync(bool vsync) {
    m_vsync = vsync;
    if (!eglSwapInterval(m_display, vsync ? 1 : 0)) fail("eglSwapInterval");
}

void EglContext::releaseCurrent() {
    if (!eglMakeCurrent(m_display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT))
        fail("eglMakeCurrent");
}

void* EglContext::procAddress(const char* name) const {
    return reinterpret_cast<void*>(eglGetProcAddress(name));
}

void EglContext::resize([[maybe_unused]] int width, [[maybe_unused]] int height) {
#if !defined(__ANDROID__)
    if (m_waylandWindow) wl_egl_window_resize(m_waylandWindow, width, height, 0, 0);
#endif
}

void EglContext::swapBuffers() {
    if (!eglSwapBuffers(m_display, m_surface)) fail("eglSwapBuffers");
}

} // namespace

std::unique_ptr<IGlContext> createEglContext(const NativeWindow& window, uint32_t width,
                                             uint32_t height, const GlContextDesc& desc) {
    auto context = std::make_unique<EglContext>();
    if (!context->init(window, width, height, desc)) return nullptr;
    return context;
}

} // namespace stratus::platform::impl
