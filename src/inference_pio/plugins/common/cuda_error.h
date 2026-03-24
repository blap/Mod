#ifndef CUDA_ERROR_H
#define CUDA_ERROR_H

#include <cuda_runtime.h>
#include <stdio.h>

// CUDA_CHECK - For functions that return int (returns -1 on error)
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            return -1; \
        } \
    } while (0)

// CUDA_CHECK_CALL - For functions that return int (returns -1 on error)
#define CUDA_CHECK_CALL(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            return -1; \
        } \
    } while (0)

// CUDA_CHECK_VOID - For void functions (logs error but doesn't return)
#define CUDA_CHECK_VOID(call) \
    do { \
        cudaError_t err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
        } \
    } while (0)

// CUDA_CHECK_CALL_VOID - For void functions (logs error but doesn't return)
#define CUDA_CHECK_CALL_VOID(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
        } \
    } while (0)

#endif // CUDA_ERROR_H
