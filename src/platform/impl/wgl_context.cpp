#include <windows.h>

#include "platform/impl/wgl_context.h"
#include "stratus/log.h"

#include <GL/glcorearb.h>
#include <GL/wglext.h>

#include <array>
#include <cstdint>

namespace stratus::platform::impl {
namespace {

constexpr int kColorBits = 24;
constexpr int kMajorVersion = 4;
constexpr int kMinorVersion = 3;
constexpr intptr_t kLastProcError = 3;

bool fail(const char* what) {
    logging::error("wgl", "%s failed (error 0x%lx)", what, GetLastError());
    return false;
}

void* wglProc(const char* name) {
    void* address = reinterpret_cast<void*>(wglGetProcAddress(name));
    const auto value = reinterpret_cast<intptr_t>(address);
    return value >= -1 && value <= kLastProcError ? nullptr : address;
}

class WglContext final : public IGlContext {
public:
    WglContext() = default;
    ~WglContext() override;

    bool init(const NativeWindow& window, const GlContextDesc& desc);

    std::unique_ptr<IGlContext> createShared() override;
    bool makeCurrent() override;
    void releaseCurrent() override;
    void* procAddress(const char* name) const override;
    void resize(int width, int height) override;
    void swapBuffers() override;
    void setVsync(bool vsync) override;

private:
    bool setPixelFormat();
    bool createContext(const GlContextDesc& desc);

    HWND m_window = nullptr;
    bool m_ownsWindow = false;
    HDC m_deviceContext = nullptr;
    HGLRC m_context = nullptr;
    HMODULE m_library = nullptr;
    PFNWGLCREATECONTEXTATTRIBSARBPROC m_createAttribs = nullptr;
    std::array<int, 9> m_attributes{};
    bool m_shared = false;
};

bool WglContext::setPixelFormat() {
    if (GetPixelFormat(m_deviceContext) != 0) return true;

    PIXELFORMATDESCRIPTOR descriptor{};
    descriptor.nSize = sizeof(descriptor);
    descriptor.nVersion = 1;
    descriptor.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    descriptor.iPixelType = PFD_TYPE_RGBA;
    descriptor.cColorBits = kColorBits;

    const int format = ChoosePixelFormat(m_deviceContext, &descriptor);
    if (format == 0 || !SetPixelFormat(m_deviceContext, format, &descriptor))
        return fail("SetPixelFormat");
    return true;
}

bool WglContext::createContext(const GlContextDesc& desc) {
    const HGLRC bootstrap = wglCreateContext(m_deviceContext);
    if (!bootstrap) return fail("wglCreateContext");

    PFNWGLCREATECONTEXTATTRIBSARBPROC createAttribs = nullptr;
    if (wglMakeCurrent(m_deviceContext, bootstrap))
        createAttribs = reinterpret_cast<PFNWGLCREATECONTEXTATTRIBSARBPROC>(
            wglProc("wglCreateContextAttribsARB"));

    if (createAttribs) {
        const std::array<int, 9> attributes{WGL_CONTEXT_MAJOR_VERSION_ARB,
                                            kMajorVersion,
                                            WGL_CONTEXT_MINOR_VERSION_ARB,
                                            kMinorVersion,
                                            WGL_CONTEXT_PROFILE_MASK_ARB,
                                            WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
                                            WGL_CONTEXT_FLAGS_ARB,
                                            desc.debug ? WGL_CONTEXT_DEBUG_BIT_ARB : 0,
                                            0};
        m_context = createAttribs(m_deviceContext, nullptr, attributes.data());
        m_createAttribs = createAttribs;
        m_attributes = attributes;
    }

    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(bootstrap);
    return m_context || fail("wglCreateContextAttribsARB");
}

bool WglContext::init(const NativeWindow& window, const GlContextDesc& desc) {
    m_ownsWindow = window.system == WindowSystem::None;
    m_window = m_ownsWindow ? CreateWindowExA(0, "STATIC", "", WS_POPUP, 0, 0, 1, 1, nullptr,
                                              nullptr, GetModuleHandleA(nullptr), nullptr)
                            : static_cast<HWND>(window.window);
    if (!m_window) return fail("CreateWindow");
    m_deviceContext = GetDC(m_window);
    if (!m_deviceContext) return fail("GetDC");
    m_library = LoadLibraryA("opengl32.dll");
    if (!m_library) return fail("LoadLibrary");

    if (!setPixelFormat() || !createContext(desc) || !makeCurrent()) return false;

    setVsync(desc.vsync);
    return true;
}

std::unique_ptr<IGlContext> WglContext::createShared() {
    auto shared = std::make_unique<WglContext>();
    shared->m_shared = true;
    shared->m_deviceContext = m_deviceContext;
    shared->m_library = m_library;
    shared->m_context = m_createAttribs(m_deviceContext, m_context, m_attributes.data());
    if (!shared->m_context) return nullptr;
    return shared;
}

WglContext::~WglContext() {
    if (m_shared) {
        if (m_context) wglDeleteContext(m_context);
        return;
    }
    if (m_context) {
        wglMakeCurrent(nullptr, nullptr);
        wglDeleteContext(m_context);
    }
    if (m_deviceContext) ReleaseDC(m_window, m_deviceContext);
    if (m_ownsWindow && m_window) DestroyWindow(m_window);
    if (m_library) FreeLibrary(m_library);
}

bool WglContext::makeCurrent() {
    return wglMakeCurrent(m_deviceContext, m_context) || fail("wglMakeCurrent");
}

void WglContext::setVsync(bool vsync) {
    const auto swapInterval =
        reinterpret_cast<PFNWGLSWAPINTERVALEXTPROC>(wglProc("wglSwapIntervalEXT"));
    if (swapInterval) swapInterval(vsync ? 1 : 0);
}

void WglContext::releaseCurrent() {
    if (!wglMakeCurrent(nullptr, nullptr)) fail("wglMakeCurrent");
}

void* WglContext::procAddress(const char* name) const {
    if (void* address = wglProc(name)) return address;
    return reinterpret_cast<void*>(GetProcAddress(m_library, name));
}

void WglContext::resize(int, int) {}

void WglContext::swapBuffers() {
    if (!SwapBuffers(m_deviceContext)) fail("SwapBuffers");
}

} // namespace

std::unique_ptr<IGlContext> createWglContext(const NativeWindow& window,
                                             const GlContextDesc& desc) {
    auto context = std::make_unique<WglContext>();
    if (!context->init(window, desc)) return nullptr;
    return context;
}

} // namespace stratus::platform::impl
