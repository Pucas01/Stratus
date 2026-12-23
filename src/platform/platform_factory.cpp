#include "platform/platform_factory.h"

#if defined(_WIN32)
#include "platform/impl/platform_windows.h"
#elif defined(__ANDROID__)
#include "platform/impl/platform_android.h"
#elif defined(__linux__)
#include "platform/impl/platform_linux.h"
#endif

namespace stratus::platform {

std::unique_ptr<IPlatform> createPlatform() {
#if defined(_WIN32)
    return std::make_unique<impl::PlatformWindows>();
#elif defined(__ANDROID__)
    return std::make_unique<impl::PlatformAndroid>();
#elif defined(__linux__)
    return std::make_unique<impl::PlatformLinux>();
#else
#error "No platform implementation selected"
#endif
}

} // namespace stratus::platform
