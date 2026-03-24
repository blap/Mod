/**
 * Minimal errors header for Flash Attention
 */

#ifndef INFERENCE_PIO_ERRORS_H
#define INFERENCE_PIO_ERRORS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    LOG_LEVEL_DEBUG = 0,
    LOG_LEVEL_INFO = 1,
    LOG_LEVEL_WARNING = 2,
    LOG_LEVEL_ERROR = 3,
    LOG_LEVEL_FATAL = 4
} LogLevel;

typedef enum {
    SUCCESS = 0,
    ERROR_INVALID_ARG = -1,
    ERROR_MEMORY = -2,
    ERROR_FILE_NOT_FOUND = -3,
    ERROR_FILE_READ = -4,
    ERROR_FILE_WRITE = -5,
    ERROR_CUDA = -6,
    ERROR_OPENCL = -7,
    ERROR_CPU_FEATURE = -8,
    ERROR_UNKNOWN = -99
} ErrorCode;

#ifdef __cplusplus

// C++ only logging function
static inline void log_message(LogLevel level, const char* message,
                               const char* file, int line) {
    const char* level_str;
    switch (level) {
        case LOG_LEVEL_DEBUG:   level_str = "DEBUG"; break;
        case LOG_LEVEL_INFO:    level_str = "INFO"; break;
        case LOG_LEVEL_WARNING: level_str = "WARNING"; break;
        case LOG_LEVEL_ERROR:   level_str = "ERROR"; break;
        case LOG_LEVEL_FATAL:   level_str = "FATAL"; break;
        default:                level_str = "UNKNOWN"; break;
    }
    FILE* out = (level >= LOG_LEVEL_ERROR) ? stderr : stdout;
    fprintf(out, "[%s] %s:%d: %s\n", level_str, file, line, message);
    fflush(out);
}

#define LOG_ERROR(message, file, line) log_message(LOG_LEVEL_ERROR, message, file, line)
#define LOG_WARNING(message, file, line) log_message(LOG_LEVEL_WARNING, message, file, line)
#define LOG_INFO(message, file, line) log_message(LOG_LEVEL_INFO, message, file, line)
#define CHECK(condition, error_code, message) do { if (!(condition)) { LOG_ERROR(message, __FILE__, __LINE__); return (error_code); } } while (0)
#define CHECK_NOT_NULL(ptr) CHECK((ptr) != NULL, ERROR_INVALID_ARG, "Null pointer")
#define CHECK_CPU(condition) CHECK(condition, nullptr, "CPU check failed")
#define CHECK_CPU_RET(condition, ret) if (!(condition)) return (ret)

#else

// C version - no logging macros
#define CHECK_CPU(condition) do { if (!(condition)) return NULL; } while (0)
#define CHECK_CPU_RET(condition, ret) if (!(condition)) return (ret)

#endif

#endif
