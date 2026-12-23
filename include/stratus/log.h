#pragma once

#if defined(__GNUC__) || defined(__clang__)
#define STRATUS_PRINTF(text, first) __attribute__((format(__printf__, text, first)))
#else
#define STRATUS_PRINTF(text, first)
#endif

namespace stratus {

enum class LogLevel {
    Debug,
    Info,
    Warn,
    Error,
    Off,
};

namespace logging {

using Callback = void (*)(LogLevel level, const char* tag, const char* message, void* user);

void setCallback(Callback callback, void* user = nullptr);
void setMinLevel(LogLevel level);
LogLevel getMinLevel();

void debug(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);
void info(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);
void warn(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);
void error(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);

} // namespace logging
} // namespace stratus
