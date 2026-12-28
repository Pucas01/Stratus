#include "platform/impl/web_context.h"
#include "stratus/log.h"

#include <emscripten/html5.h>
#include <emscripten/html5_webgl.h>

#include <string>

namespace stratus::platform {
namespace {

constexpr int kWebGlVersion = 2;

class WebGlContext final : public IGlContext {
public:
    WebGlContext(EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context, std::string canvas)
        : m_context(context), m_canvas(std::move(canvas)) {}
    ~WebGlContext() override { emscripten_webgl_destroy_context(m_context); }

    std::unique_ptr<IGlContext> createShared() override { return nullptr; }
    bool makeCurrent() override {
        return emscripten_webgl_make_context_current(m_context) == EMSCRIPTEN_RESULT_SUCCESS;
    }
    void releaseCurrent() override {}
    void* procAddress(const char* name) const override {
        return emscripten_webgl_get_proc_address(name);
    }
    void resize(int width, int height) override {
        emscripten_set_canvas_element_size(m_canvas.c_str(), width, height);
    }
    void swapBuffers() override {}
    void setVsync(bool) override {}

private:
    EMSCRIPTEN_WEBGL_CONTEXT_HANDLE m_context;
    std::string m_canvas;
};

} // namespace

std::unique_ptr<IGlContext> createWebGlContext(const NativeWindow& window,
                                               const GlContextDesc& desc) {
    if (window.system != WindowSystem::HtmlCanvas || !window.window) {
        logging::error("webgl", "the window has to be an HTML canvas selector");
        return nullptr;
    }
    const char* canvas = static_cast<const char*>(window.window);

    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = kWebGlVersion;
    attributes.minorVersion = 0;
    attributes.alpha = desc.transparent;
    attributes.premultipliedAlpha = true;
    attributes.depth = false;
    attributes.stencil = false;
    attributes.antialias = false;
    attributes.powerPreference = EM_WEBGL_POWER_PREFERENCE_HIGH_PERFORMANCE;

    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context =
        emscripten_webgl_create_context(canvas, &attributes);
    if (context <= 0 ||
        emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        logging::error("webgl", "this browser gave no WebGL 2 context");
        return nullptr;
    }
    return std::make_unique<WebGlContext>(context, canvas);
}

} // namespace stratus::platform
