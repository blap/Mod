/**
 * =============================================================================
 * CUDA SOFTMAX MODULE
 * =============================================================================
 * 
 * Módulo dedicado para operações de Softmax em CUDA.
 * Este arquivo foi separado do tensor_ops_cuda.cu para melhor organização.
 * 
 * Operações implementadas:
 * - Softmax default (parallel reduction)
 * - Softmax single-thread (para sequências curtas)
 * - Softmax com mascaramento
 * 
 * Autor: Inference PIO Team
 * Data: 2026-02-27
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../../common/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * MACROS E CONSTANTES
 * ============================================================================ */

#ifdef _WIN32
    #define SOFTMAX_EXPORT __declspec(dllexport)
#else
    #define SOFTMAX_EXPORT __attribute__((visibility("default")))
#endif

// Constantes para estabilidade numérica
#define SOFTMAX_NEG_INF -1e20f
#define SOFTMAX_EPSILON 1e-6f

// Logging macro - replaced undefined log_error_cuda/log_error_cpu with fprintf
#define LOG_LEVEL_ERROR 0
#define log_error_cuda(file, line, func, msg, err, level) \
    fprintf(stderr, "CUDA ERROR at %s:%d (%s): %s - %s\n", file, line, func, msg, cudaGetErrorString(err))
#define log_error_cpu(file, line, func, msg, err, level) \
    fprintf(stderr, "CPU ERROR at %s:%d (%s): %s - error code: %d\n", file, line, func, msg, err)

/* ============================================================================
 * KERNEL: SOFTMAX PARALLEL REDUCTION
 * ============================================================================ */

/**
 * Kernel de Softmax usando redução paralela.
 * Otimizado para sequências longas (cols >= 256).
 */
__global__ void softmax_kernel(
    const float* input,
    float* output,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid = threadIdx.x;
    int blockDimx = blockDim.x;

    // Validates cols
    if (cols <= 0) {
        return;
    }

    // Shared memory para redução
    extern __shared__ float shared_data[];
    float* shared_max = shared_data;
    float* shared_sum = &shared_data[blockDimx];

    // Initializes shared memory
    if (tid == 0) {
        shared_max[0] = SOFTMAX_NEG_INF;
        shared_sum[0] = 0.0f;
    }
    __syncthreads();

    // Encontrar máximo local
    float local_max = SOFTMAX_NEG_INF;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        if (val > local_max) {
            local_max = val;
        }
    }

    // Armazenar máximo local
    shared_max[tid + 1] = local_max;
    __syncthreads();

    // Redução para máximo global
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int idx1 = (tid * 2 + 1) + 1;
            int idx2 = idx1 + 1;
            if (idx2 <= blockDimx + 1) {
                if (shared_max[idx2] > shared_max[idx1]) {
                    shared_max[idx1] = shared_max[idx2];
                }
            }
        }
        __syncthreads();
    }

    float max_val = shared_max[1];
    __syncthreads();

    // Calculates soma de exp
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        local_sum += expf(val - max_val);
    }

    shared_sum[tid + 1] = local_sum;
    __syncthreads();

    // Redução para soma global
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid + 1] += shared_sum[(tid * 2 + 1) + 1];
        }
        __syncthreads();
    }

    float sum = shared_sum[1];
    float inv_sum = 1.0f / (sum + SOFTMAX_EPSILON);

    // Normalizar
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        output[row * cols + i] = expf(val - max_val) * inv_sum;
    }
}

/* ============================================================================
 * KERNEL: SOFTMAX SINGLE THREAD
 * ============================================================================ */

/**
 * Kernel de Softmax usando single thread por row.
 * Mais eficiente para sequências curtas (cols < 256).
 */
__global__ void softmax_kernel_single_thread(
    const float* input,
    float* output,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    if (cols <= 0) return;

    // Encontrar máximo
    float max_val = SOFTMAX_NEG_INF;
    for (int i = 0; i < cols; i++) {
        float val = input[row * cols + i];
        if (val > max_val) {
            max_val = val;
        }
    }

    // Calculates soma de exp
    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        sum += expf(input[row * cols + i] - max_val);
    }

    float inv_sum = 1.0f / (sum + SOFTMAX_EPSILON);

    // Normalizar
    for (int i = 0; i < cols; i++) {
        output[row * cols + i] = expf(input[row * cols + i] - max_val) * inv_sum;
    }
}

/* ============================================================================
 * KERNEL: SOFTMAX COM MÁSCARA
 * ============================================================================ */

/**
 * Kernel de Softmax com máscara (para attention padding).
 */
__global__ void softmax_masked_kernel(
    const float* input,
    const float* mask,
    float* output,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid = threadIdx.x;
    int blockDimx = blockDim.x;

    if (cols <= 0) return;

    // Shared memory para redução
    extern __shared__ float shared_data[];
    float* shared_max = shared_data;
    float* shared_sum = &shared_data[blockDimx];

    if (tid == 0) {
        shared_max[0] = SOFTMAX_NEG_INF;
        shared_sum[0] = 0.0f;
    }
    __syncthreads();

    // Encontrar máximo (respeitando máscara)
    float local_max = SOFTMAX_NEG_INF;
    for (int i = tid; i < cols; i += blockDimx) {
        float mask_val = (mask != NULL) ? mask[row * cols + i] : 1.0f;
        if (mask_val != 0.0f) {
            float val = input[row * cols + i];
            if (val > local_max) {
                local_max = val;
            }
        }
    }

    shared_max[tid + 1] = local_max;
    __syncthreads();

    // Redução para máximo global
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int idx1 = (tid * 2 + 1) + 1;
            int idx2 = idx1 + 1;
            if (idx2 <= blockDimx + 1) {
                if (shared_max[idx2] > shared_max[idx1]) {
                    shared_max[idx1] = shared_max[idx2];
                }
            }
        }
        __syncthreads();
    }

    float max_val = shared_max[1];
    __syncthreads();

    // Calculates soma de exp (respeitando máscara)
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float mask_val = (mask != NULL) ? mask[row * cols + i] : 1.0f;
        if (mask_val != 0.0f) {
            local_sum += expf(input[row * cols + i] - max_val);
        }
    }

    shared_sum[tid + 1] = local_sum;
    __syncthreads();

    // Redução para soma global
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid + 1] += shared_sum[(tid * 2 + 1) + 1];
        }
        __syncthreads();
    }

    float sum = shared_sum[1];
    float inv_sum = 1.0f / (sum + SOFTMAX_EPSILON);

    // Normalizar (respeitando máscara)
    for (int i = tid; i < cols; i += blockDimx) {
        float mask_val = (mask != NULL) ? mask[row * cols + i] : 1.0f;
        if (mask_val != 0.0f) {
            output[row * cols + i] = expf(input[row * cols + i] - max_val) * inv_sum;
        } else {
            output[row * cols + i] = 0.0f;
        }
    }
}

/* ============================================================================
 * WRAPPERS DE EXPORTAÇÃO
 * ============================================================================ */

/**
 * Softmax wrapper main.
 * Seleciona automaticamente o kernel baseado no tamanho da sequência.
 */
SOFTMAX_EXPORT void tensor_softmax(Tensor* input, Tensor* out) {
    if (out->device_id < 0) {
        log_error_cpu(__FILE__, __LINE__, __func__,
                     "Output tensor must be on CUDA device",
                     -1, LOG_LEVEL_ERROR);
        return;
    }

    // Validates ponteiros
    if (input == NULL || out == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax: NULL tensor pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    if (input->data == NULL || out->data == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax: NULL data pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    int rows = input->size / input->shape[input->ndim - 1];
    int cols = input->shape[input->ndim - 1];

    // Validates dimensões
    if (rows <= 0 || cols <= 0) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax: invalid dimensions",
                      cudaErrorInvalidValue, LOG_LEVEL_ERROR);
        return;
    }

    // Selecionar kernel baseado no tamanho da sequência
    if (cols < 256) {
        // Single thread por row - correto para qualquer tamanho
        int threads = 256;
        int blocks = (rows + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;

        softmax_kernel_single_thread<<<blocks, threads>>>(
            input->data, out->data, rows, cols
        );
    } else {
        // Parallel reduction - mais rápido para sequências longas
        int threads = 256;
        if (cols > 256) threads = 512;
        if (cols > 512) threads = 1024;
        if (threads > 1024) threads = 1024;

        int blocks = rows;
        if (blocks > 65535) blocks = 65535;

        size_t shared_mem = threads * 2 * sizeof(float);

        softmax_kernel<<<blocks, threads, shared_mem>>>(
            input->data, out->data, rows, cols
        );
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax kernel launch failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax kernel execution failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }
}

/**
 * Softmax com máscara wrapper.
 */
SOFTMAX_EXPORT void tensor_softmax_masked(
    Tensor* input,
    Tensor* mask,
    Tensor* out
) {
    if (out->device_id < 0) {
        log_error_cpu(__FILE__, __LINE__, __func__,
                     "Output tensor must be on CUDA device",
                     -1, LOG_LEVEL_ERROR);
        return;
    }

    // Validates ponteiros
    if (input == NULL || out == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax_masked: NULL tensor pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    if (input->data == NULL || out->data == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax_masked: NULL data pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    int rows = input->size / input->shape[input->ndim - 1];
    int cols = input->shape[input->ndim - 1];

    // Validates dimensões
    if (rows <= 0 || cols <= 0) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax_masked: invalid dimensions",
                      cudaErrorInvalidValue, LOG_LEVEL_ERROR);
        return;
    }

    // Configures kernel
    int threads = 256;
    if (cols > 256) threads = 512;
    if (threads > 1024) threads = 1024;

    int blocks = rows;
    if (blocks > 65535) blocks = 65535;

    size_t shared_mem = threads * 2 * sizeof(float);
    const float* mask_data = (mask != NULL) ? mask->data : NULL;

    // Lançar kernel
    softmax_masked_kernel<<<blocks, threads, shared_mem>>>(
        input->data, mask_data, out->data, rows, cols
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax_masked kernel launch failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_softmax_masked kernel execution failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }
}

/* ============================================================================
 * FUNÇÕES DE BAIXO NÍVEL (C API)
 * ============================================================================ */

/**
 * Softmax C API de baixo nível.
 */
SOFTMAX_EXPORT int cuda_softmax_forward(
    const float* input,
    float* output,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (input == NULL || output == NULL) {
        return -1;
    }

    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    if (cols < 256) {
        int threads = 256;
        int blocks = (rows + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;

        softmax_kernel_single_thread<<<blocks, threads, 0, stream>>>(
            input, output, rows, cols
        );
    } else {
        int threads = 256;
        if (cols > 256) threads = 512;
        if (threads > 1024) threads = 1024;

        int blocks = rows;
        if (blocks > 65535) blocks = 65535;

        size_t shared_mem = threads * 2 * sizeof(float);

        softmax_kernel<<<blocks, threads, shared_mem, stream>>>(
            input, output, rows, cols
        );
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

#ifdef __cplusplus
}
#endif
