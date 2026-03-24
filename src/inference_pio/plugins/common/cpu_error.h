/**
 * =============================================================================
 * CPU_ERROR.H - CPU Error Handling Macros
 * =============================================================================
 *
 * Provides error checking macros for CPU operations.
 * 
 * Author: Inference PIO Team
 * Date: 2026
 * =============================================================================
 */

#ifndef INFERENCE_PIO_CPU_ERROR_H
#define INFERENCE_PIO_CPU_ERROR_H

#include <stdio.h>
#include <stdlib.h>

/**
 * Check CPU condition and log error if failed.
 * Does not terminate execution.
 */
#define CHECK_CPU(condition, msg) \
    do { \
        if (!(condition)) { \
            fprintf(stderr, "[CPU_ERROR] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        } \
    } while (0)

/**
 * Check CPU condition and terminate if failed.
 */
#define CHECK_CPU_FATAL(condition, msg) \
    do { \
        if (!(condition)) { \
            fprintf(stderr, "[CPU_ERROR:FATAL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            exit(1); \
        } \
    } while (0)

/**
 * Check memory allocation and terminate if failed.
 */
#define CHECK_ALLOC(ptr, msg) \
    do { \
        if ((ptr) == NULL) { \
            fprintf(stderr, "[CPU_ERROR:ALLOC] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            exit(1); \
        } \
    } while (0)

#endif /* INFERENCE_PIO_CPU_ERROR_H */
