#pragma once

/// @file log.h
/// @brief Logging.

#if defined(__GNUC__) || defined(__clang__)
#define STRATUS_PRINTF(text, first) __attribute__((format(__printf__, text, first)))
#else
#define STRATUS_PRINTF(text, first)
#endif

namespace stratus {

/// @brief Severity of a log message.
enum class LogLevel {
    Debug,
    Info,
    Warn,
    Error,
    /// As a minimum level, silences all messages.
    Off,
};

/// @brief Log callback, level and logging functions.
namespace logging {

/// @brief Receives formatted messages.
using Callback = void (*)(LogLevel level, const char* tag, const char* message, void* user);

/// @brief Replaces the default output to the console, or Logcat on Android.
/// @param callback nullptr restores the default.
void setCallback(Callback callback, void* user = nullptr);
/// @brief Drops messages below this level. The default is Warn in release builds, Debug otherwise.
void setMinLevel(LogLevel level);
/// @brief The current minimum level.
LogLevel getMinLevel();

/// @name Logging with printf formatting
/// @{
void debug(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);
void info(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);
void warn(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);
void error(const char* tag, const char* format, ...) STRATUS_PRINTF(2, 3);
/// @}

} // namespace logging
} // namespace stratus
