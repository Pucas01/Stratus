#pragma once

#include "platform/gl_context.h"
#include "stratus/stratus.h"

#include <memory>

namespace stratus::platform::impl {

std::unique_ptr<IGlContext> createEglContext(const NativeWindow& window, uint32_t width,
                                             uint32_t height, const GlContextDesc& desc);

} // namespace stratus::platform::impl
