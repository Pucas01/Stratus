#pragma once

#include "platform/gl_context.h"
#include "stratus/stratus.h"

namespace stratus::platform {

std::unique_ptr<IGlContext> createWebGlContext(const NativeWindow& window,
                                               const GlContextDesc& desc);

} // namespace stratus::platform
