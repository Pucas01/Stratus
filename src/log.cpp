#include "stratus/log.h"

#if defined(__ANDROID__)
#include <android/log.h>
#endif

#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>

namespace stratus::logging {
namespace {

constexpr size_t kStackBytes = 1024;

#if defined(NDEBUG)
std::atomic<LogLevel> s_minLevel{LogLevel::Warn};
#else
std::atomic<LogLevel> s_minLevel{LogLevel::Debug};
#endif

std::mutex s_mutex;
Callback s_callback = nullptr;
void* s_user = nullptr;

#if defined(__ANDROID__)
void print(LogLevel level, const char* tag, const char* message, void*) {
    int priority = ANDROID_LOG_DEBUG;
    if (level == LogLevel::Info) priority = ANDROID_LOG_INFO;
    if (level == LogLevel::Warn) priority = ANDROID_LOG_WARN;
    if (level == LogLevel::Error) priority = ANDROID_LOG_ERROR;
    __android_log_print(priority, "stratus", "[%s] %s", tag, message);
}
#else
const char* levelPrefix(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return "debug: ";
        case LogLevel::Warn: return "warning: ";
        case LogLevel::Error: return "error: ";
        default: return "";
    }
}

void print(LogLevel level, const char* tag, const char* message, void*) {
    std::FILE* stream = level >= LogLevel::Warn ? stderr : stdout;
    std::fprintf(stream, "[stratus.%s] %s%s\n", tag, levelPrefix(level), message);
    std::fflush(stream);
}
#endif

void write(LogLevel level, const char* tag, const char* format, va_list args) {
    if (level < s_minLevel.load(std::memory_order_relaxed)) return;

    std::array<char, kStackBytes> stack{};
    va_list copy;
    va_copy(copy, args);
    const int needed = std::vsnprintf(stack.data(), stack.size(), format, args);

    std::string heap;
    const char* message = stack.data();
    if (needed >= static_cast<int>(stack.size())) {
        heap.resize(static_cast<size_t>(needed) + 1);
        std::vsnprintf(heap.data(), heap.size(), format, copy);
        message = heap.c_str();
    }
    va_end(copy);
    if (needed < 0) return;

    Callback callback = nullptr;
    void* user = nullptr;
    {
        const std::lock_guard<std::mutex> lock(s_mutex);
        callback = s_callback;
        user = s_user;
    }
    (callback ? callback : print)(level, tag, message, user);
}

} // namespace

void setCallback(Callback callback, void* user) {
    const std::lock_guard<std::mutex> lock(s_mutex);
    s_callback = callback;
    s_user = user;
}

void setMinLevel(LogLevel level) {
    s_minLevel.store(level, std::memory_order_relaxed);
}

LogLevel getMinLevel() {
    return s_minLevel.load(std::memory_order_relaxed);
}

#define STRATUS_LOG_LEVEL(function, level)                                                         \
    void function(const char* tag, const char* format, ...) {                                      \
        va_list args;                                                                              \
        va_start(args, format);                                                                    \
        write(level, tag, format, args);                                                           \
        va_end(args);                                                                              \
    }

STRATUS_LOG_LEVEL(debug, LogLevel::Debug)
STRATUS_LOG_LEVEL(info, LogLevel::Info)
STRATUS_LOG_LEVEL(warn, LogLevel::Warn)
STRATUS_LOG_LEVEL(error, LogLevel::Error)

#undef STRATUS_LOG_LEVEL

} // namespace stratus::logging
