#pragma once

#include "platform/gl_context.h"
#include "stratus/stratus.h"

#include <memory>

namespace stratus::platform::impl {

std::unique_ptr<IGlContext> createWglContext(const NativeWindow& window, const GlContextDesc& desc);

} // namespace stratus::platform::impl
