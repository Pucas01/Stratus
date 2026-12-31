#pragma once

#include "stratus/stratus.h"

#include <memory>

namespace stratus::platform {

struct GlContextDesc {
    bool es = false;
    bool debug = false;
    bool vsync = true;
    bool transparent = false;
};

class IGlContext {
public:
    virtual ~IGlContext() = default;

    virtual std::unique_ptr<IGlContext> createShared() = 0;
    virtual bool makeCurrent() = 0;
    virtual void releaseCurrent() = 0;
    virtual void* procAddress(const char* name) const = 0;
    virtual void resize(int width, int height) = 0;
    virtual bool setWindow(const NativeWindow&) { return false; }
    virtual void swapBuffers() = 0;
    virtual void setVsync(bool vsync) = 0;
};

} // namespace stratus::platform
