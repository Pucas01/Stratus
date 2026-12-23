#pragma once

#include "platform/iplatform.h"

#include <memory>

namespace stratus::platform {

std::unique_ptr<IPlatform> createPlatform();

} // namespace stratus::platform
