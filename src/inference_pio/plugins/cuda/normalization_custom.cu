/**
 * =============================================================================
 * NORMALIZATION OTIMIZADO - CUSTOM CUDA KERNELS
 * =============================================================================
 * 
 * Implementation 100% código próprio de operações de normalização otimizadas.
 * 
 * Operações implementadas:
 * - RMSNorm (Root Mean Square Layer Normalization)
 * - LayerNorm (Layer Normalization completa)
 * - Fused Add + RMSNorm
 * 
 * Técnicas de otimização:
 * - Shared memory reduction tree
 * - Warp-level primitives
 * - Multi-pass para evitar atomic operations
 * - Register blocking
 * 
 * Arquiteturas suportadas: sm_61, sm_75, sm_80, sm_86
 * 
 * Kernels implementados:
 * 1. rms_norm_shared() - RMSNorm com shared memory reduction
 * 2. layer_norm_shared() - LayerNorm com mean+variance
 * 3. fused_add_rms_norm() - Fused add + RMSNorm em um kernel
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// CONFIGURAÇÕES E MACROS
// ============================================================================

#define NORM_BLOCK_SIZE 256
#define NORM_WARP_SIZE 32
#define NORM_MAX_HIDDEN 8192
#define NORM_EPSILON 1e-6f

// Macro para checksção de errors CUDA
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
        } \
    } while (0)

// Macro para exportação de funções
#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT __attribute__((visibility("default")))
#endif

// ============================================================================
// FASE 6.1: RMS NORM COM SHARED MEMORY REDUCTION
// ============================================================================

/**
 * Kernel RMSNorm usando reduction tree em shared memory.
 * 
 * RMSNorm calculates:
 *   rms = sqrt(mean(x^2) + eps)
 *   output = x / rms * weight
 * 
 * @param input Tensor de entrada [rows, hidden]
 * @param weight Weight [hidden]
 * @param output Tensor de saída [rows, hidden]
 * @param rows Número de rows
 * @param hidden Dimensão hidden
 * @param eps Epsilon para estabilidade numérica
 */
__global__ void rms_norm_shared_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid = threadIdx.x;
    int blockDimx = blockDim.x;

    // CRITICAL FIX: Use blockDim.x for shared memory size calculatestion
    // blockDim.x may be less than threads, causing out of bounds access
    // shared_mem must be sized as blockDim.x * sizeof(float), not threads * sizeof(float)
    extern __shared__ float shared_mem[];
    float* s_sum = shared_mem;

    // Bounds check: ensure tid is within blockDim.x
    if (tid >= blockDimx) return;

    // Initializesr shared memory
    s_sum[tid] = 0.0f;
    __syncthreads();
    
    // Cada thread computa soma parcial de quadrados
    float local_sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDimx) {
        float val = input[row * hidden + i];
        local_sum += val * val;
    }
    
    // Armazenar soma local em shared memory
    s_sum[tid] = local_sum;
    __syncthreads();
    
    // Reduction tree em shared memory
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    
    // Thread 0 computa RMS e normaliza
    if (tid == 0) {
        float rms = sqrtf(s_sum[0] / hidden + eps);
        float inv_rms = 1.0f / rms;
        
        // Aplicar normalização e weight
        for (int i = 0; i < hidden; i++) {
            output[row * hidden + i] = input[row * hidden + i] * inv_rms * weight[i];
        }
    }
}

/**
 * Versão otimizada de RMSNorm com warp-level reduction.
 * 
 * @param input, weight, output Tensors
 * @param rows, hidden Dimensões
 * @param eps Epsilon
 */
__global__ void rms_norm_warp_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    
    int tid = threadIdx.x;
    int lane = tid % NORM_WARP_SIZE;
    int warp_id = tid / NORM_WARP_SIZE;
    int num_warps = (blockDim.x + NORM_WARP_SIZE - 1) / NORM_WARP_SIZE;
    
    extern __shared__ float shared_mem[];
    
    // Calculates soma de quadrados usando warp-level primitives
    float local_sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float val = input[row * hidden + i];
        local_sum += val * val;
    }
    
    // Warp-level reduction
    for (int offset = NORM_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }
    
    // Armazenar soma de cada warp em shared memory
    if (lane == 0) {
        shared_mem[warp_id] = local_sum;
    }
    __syncthreads();
    
    // Reduction final (apenas warp 0)
    if (warp_id == 0) {
        float warp_sum = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        
        // Warp-level reduction para soma final
        for (int offset = NORM_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xffffffff, warp_sum, offset);
        }
        
        if (lane == 0) {
            float rms = sqrtf(warp_sum / hidden + eps);
            float inv_rms = 1.0f / rms;
            shared_mem[0] = inv_rms;
        }
    }
    __syncthreads();
    
    float inv_rms = shared_mem[0];
    
    // Aplicar normalização
    for (int i = tid; i < hidden; i += blockDim.x) {
        output[row * hidden + i] = input[row * hidden + i] * inv_rms * weight[i];
    }
}

/**
 * Wrapper para rms_norm_shared.
 */
EXPORT int rms_norm_shared(
    const float* input,
    const float* weight,
    float* output,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    int threads = NORM_BLOCK_SIZE;
    if (threads > hidden) threads = hidden;
    if (threads < NORM_WARP_SIZE) threads = NORM_WARP_SIZE;
    
    size_t shared_mem = threads * sizeof(float);
    
    // Escolher kernel baseado no hidden size
    if (hidden <= 1024) {
        rms_norm_warp_kernel<<<rows, threads, shared_mem, stream>>>(
            input, weight, output, rows, hidden, eps
        );
    } else {
        rms_norm_shared_kernel<<<rows, threads, shared_mem, stream>>>(
            input, weight, output, rows, hidden, eps
        );
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 6.2: LAYER NORM COM SHARED MEMORY
// ============================================================================

/**
 * Kernel LayerNorm usando shared memory reduction.
 * 
 * LayerNorm calculates:
 *   mean = mean(x)
 *   var = mean((x - mean)^2)
 *   output = (x - mean) / sqrt(var + eps) * weight + bias
 * 
 * @param input Tensor de entrada [rows, hidden]
 * @param weight Weight [hidden]
 * @param bias Bias [hidden]
 * @param output Tensor de saída [rows, hidden]
 * @param rows, hidden Dimensões
 * @param eps Epsilon
 */
__global__ void layer_norm_shared_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid = threadIdx.x;
    int blockDimx = blockDim.x;

    // CRITICAL FIX: Use blockDim.x for shared memory size calculatestion
    // blockDim.x may be less than threads, causing out of bounds access
    // shared_mem must be sized as blockDim.x * sizeof(float), not threads * sizeof(float)
    extern __shared__ float shared_mem[];
    float* s_sum = shared_mem;
    float* s_sum_sq = shared_mem + blockDimx;

    // Bounds check: ensure tid is within blockDim.x
    if (tid >= blockDimx) return;

    // Initializesr shared memory
    s_sum[tid] = 0.0f;
    s_sum_sq[tid] = 0.0f;
    __syncthreads();
    
    // Calculates soma e soma de quadrados
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    
    for (int i = tid; i < hidden; i += blockDimx) {
        float val = input[row * hidden + i];
        local_sum += val;
        local_sum_sq += val * val;
    }
    
    s_sum[tid] = local_sum;
    s_sum_sq[tid] = local_sum_sq;
    __syncthreads();
    
    // Reduction tree para soma
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
        }
        __syncthreads();
    }
    
    // Thread 0 computa mean e variance
    if (tid == 0) {
        float mean = s_sum[0] / hidden;
        float variance = s_sum_sq[0] / hidden - mean * mean;
        float inv_std = 1.0f / sqrtf(variance + eps);
        
        s_sum[0] = mean;
        s_sum_sq[0] = inv_std;
    }
    __syncthreads();
    
    float mean = s_sum[0];
    float inv_std = s_sum_sq[0];
    
    // Aplicar normalização
    for (int i = tid; i < hidden; i += blockDimx) {
        float normalized = (input[row * hidden + i] - mean) * inv_std;
        output[row * hidden + i] = normalized * weight[i] + bias[i];
    }
}

/**
 * Versão otimizada de LayerNorm com warp-level reduction.
 */
__global__ void layer_norm_warp_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    
    int tid = threadIdx.x;
    int lane = tid % NORM_WARP_SIZE;
    int warp_id = tid / NORM_WARP_SIZE;
    int num_warps = (blockDim.x + NORM_WARP_SIZE - 1) / NORM_WARP_SIZE;
    
    extern __shared__ float shared_mem[];
    
    // Calculates soma e soma de quadrados
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    
    for (int i = tid; i < hidden; i += blockDim.x) {
        float val = input[row * hidden + i];
        local_sum += val;
        local_sum_sq += val * val;
    }
    
    // Warp-level reduction
    for (int offset = NORM_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
        local_sum_sq += __shfl_down_sync(0xffffffff, local_sum_sq, offset);
    }
    
    // Armazenar soma de cada warp
    if (lane == 0) {
        shared_mem[warp_id * 2] = local_sum;
        shared_mem[warp_id * 2 + 1] = local_sum_sq;
    }
    __syncthreads();
    
    // Reduction final
    if (warp_id == 0) {
        float warp_sum = (lane < num_warps) ? shared_mem[lane * 2] : 0.0f;
        float warp_sum_sq = (lane < num_warps) ? shared_mem[lane * 2 + 1] : 0.0f;
        
        for (int offset = NORM_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xffffffff, warp_sum, offset);
            warp_sum_sq += __shfl_down_sync(0xffffffff, warp_sum_sq, offset);
        }
        
        if (lane == 0) {
            float mean = warp_sum / hidden;
            float variance = warp_sum_sq / hidden - mean * mean;
            float inv_std = 1.0f / sqrtf(variance + eps);
            
            shared_mem[0] = mean;
            shared_mem[1] = inv_std;
        }
    }
    __syncthreads();
    
    float mean = shared_mem[0];
    float inv_std = shared_mem[1];
    
    // Aplicar normalização
    for (int i = tid; i < hidden; i += blockDim.x) {
        float normalized = (input[row * hidden + i] - mean) * inv_std;
        output[row * hidden + i] = normalized * weight[i] + bias[i];
    }
}

/**
 * Wrapper para layer_norm_shared.
 */
EXPORT int layer_norm_shared(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    int threads = NORM_BLOCK_SIZE;
    if (threads > hidden) threads = hidden;
    if (threads < NORM_WARP_SIZE) threads = NORM_WARP_SIZE;
    
    size_t shared_mem = 2 * threads * sizeof(float);
    
    if (hidden <= 1024) {
        layer_norm_warp_kernel<<<rows, threads, shared_mem, stream>>>(
            input, weight, bias, output, rows, hidden, eps
        );
    } else {
        layer_norm_shared_kernel<<<rows, threads, shared_mem, stream>>>(
            input, weight, bias, output, rows, hidden, eps
        );
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 6.3: FUSED ADD + RMS NORM
// ============================================================================

/**
 * Kernel fused para Add + RMSNorm em uma única passagem.
 * 
 * Computa:
 *   x = input + residual
 *   rms = sqrt(mean(x^2) + eps)
 *   output = x / rms * weight
 * 
 * Esta fusão economiza bandwidth de memory ao evitar
 * writesr e ler o resultado intermediário.
 * 
 * @param input Tensor de entrada [rows, hidden]
 * @param residual Tensor residual [rows, hidden]
 * @param weight Weight [hidden]
 * @param output Tensor de saída [rows, hidden]
 * @param rows, hidden Dimensões
 * @param eps Epsilon
 */
__global__ void fused_add_rms_norm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid = threadIdx.x;
    int blockDimx = blockDim.x;

    // CRITICAL FIX: Use blockDim.x for shared memory size calculatestion
    // blockDim.x may be less than threads, causing out of bounds access
    extern __shared__ float shared_mem[];
    float* s_sum = shared_mem;

    // Bounds check: ensure tid is within blockDim.x
    if (tid >= blockDimx) return;

    s_sum[tid] = 0.0f;
    __syncthreads();
    
    // Calculates soma de quadrados de (input + residual)
    float local_sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDimx) {
        float val = input[row * hidden + i] + residual[row * hidden + i];
        local_sum += val * val;
    }
    
    s_sum[tid] = local_sum;
    __syncthreads();
    
    // Reduction tree
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    
    // Thread 0 computa RMS e aplica normalização
    if (tid == 0) {
        float rms = sqrtf(s_sum[0] / hidden + eps);
        float inv_rms = 1.0f / rms;
        
        for (int i = 0; i < hidden; i++) {
            float val = input[row * hidden + i] + residual[row * hidden + i];
            output[row * hidden + i] = val * inv_rms * weight[i];
        }
    }
}

/**
 * Versão com warp-level reduction.
 */
__global__ void fused_add_rms_norm_warp_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    
    int tid = threadIdx.x;
    int lane = tid % NORM_WARP_SIZE;
    int warp_id = tid / NORM_WARP_SIZE;
    int num_warps = (blockDim.x + NORM_WARP_SIZE - 1) / NORM_WARP_SIZE;
    
    extern __shared__ float shared_mem[];
    
    // Calculates soma de quadrados
    float local_sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float val = input[row * hidden + i] + residual[row * hidden + i];
        local_sum += val * val;
    }
    
    // Warp-level reduction
    for (int offset = NORM_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }
    
    if (lane == 0) {
        shared_mem[warp_id] = local_sum;
    }
    __syncthreads();
    
    // Reduction final
    if (warp_id == 0) {
        float warp_sum = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        
        for (int offset = NORM_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xffffffff, warp_sum, offset);
        }
        
        if (lane == 0) {
            float rms = sqrtf(warp_sum / hidden + eps);
            float inv_rms = 1.0f / rms;
            shared_mem[0] = inv_rms;
        }
    }
    __syncthreads();
    
    float inv_rms = shared_mem[0];
    
    // Aplicar normalização
    for (int i = tid; i < hidden; i += blockDim.x) {
        float val = input[row * hidden + i] + residual[row * hidden + i];
        output[row * hidden + i] = val * inv_rms * weight[i];
    }
}

/**
 * Wrapper para fused_add_rms_norm.
 */
EXPORT int fused_add_rms_norm(
    const float* input,
    const float* residual,
    const float* weight,
    float* output,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    int threads = NORM_BLOCK_SIZE;
    if (threads > hidden) threads = hidden;
    if (threads < NORM_WARP_SIZE) threads = NORM_WARP_SIZE;
    
    size_t shared_mem = threads * sizeof(float);
    
    if (hidden <= 1024) {
        fused_add_rms_norm_warp_kernel<<<rows, threads, shared_mem, stream>>>(
            input, residual, weight, output, rows, hidden, eps
        );
    } else {
        fused_add_rms_norm_kernel<<<rows, threads, shared_mem, stream>>>(
            input, residual, weight, output, rows, hidden, eps
        );
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 6.4: FUSED ADD + LAYER NORM
// ============================================================================

/**
 * Kernel fused para Add + LayerNorm.
 * 
 * @param input, residual, weight, bias, output Tensors
 * @param rows, hidden Dimensões
 * @param eps Epsilon
 */
__global__ void fused_add_layer_norm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    
    int tid = threadIdx.x;
    int blockDimx = blockDim.x;
    
    extern __shared__ float shared_mem[];
    float* s_sum = shared_mem;
    float* s_sum_sq = shared_mem + blockDimx;
    
    s_sum[tid] = 0.0f;
    s_sum_sq[tid] = 0.0f;
    __syncthreads();
    
    // Calculates soma e soma de quadrados de (input + residual)
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    
    for (int i = tid; i < hidden; i += blockDimx) {
        float val = input[row * hidden + i] + residual[row * hidden + i];
        local_sum += val;
        local_sum_sq += val * val;
    }
    
    s_sum[tid] = local_sum;
    s_sum_sq[tid] = local_sum_sq;
    __syncthreads();
    
    // Reduction tree
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float mean = s_sum[0] / hidden;
        float variance = s_sum_sq[0] / hidden - mean * mean;
        float inv_std = 1.0f / sqrtf(variance + eps);
        
        s_sum[0] = mean;
        s_sum_sq[0] = inv_std;
    }
    __syncthreads();
    
    float mean = s_sum[0];
    float inv_std = s_sum_sq[0];
    
    // Aplicar normalização
    for (int i = tid; i < hidden; i += blockDimx) {
        float val = input[row * hidden + i] + residual[row * hidden + i];
        float normalized = (val - mean) * inv_std;
        output[row * hidden + i] = normalized * weight[i] + bias[i];
    }
}

/**
 * Wrapper para fused_add_layer_norm.
 */
EXPORT int fused_add_layer_norm(
    const float* input,
    const float* residual,
    const float* weight,
    const float* bias,
    float* output,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    int threads = NORM_BLOCK_SIZE;
    if (threads > hidden) threads = hidden;
    if (threads < NORM_WARP_SIZE) threads = NORM_WARP_SIZE;
    
    size_t shared_mem = 2 * threads * sizeof(float);
    
    fused_add_layer_norm_kernel<<<rows, threads, shared_mem, stream>>>(
        input, residual, weight, bias, output, rows, hidden, eps
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 6.5: KERNELS AUXILIARES
// ============================================================================

/**
 * Kernel para computar estatísticas de normalização (mean, var).
 */
__global__ void compute_norm_stats_kernel(
    const float* __restrict__ input,
    float* __restrict__ mean,
    float* __restrict__ variance,
    int rows,
    int hidden
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    
    int tid = threadIdx.x;
    int blockDimx = blockDim.x;
    
    extern __shared__ float shared_mem[];
    float* s_sum = shared_mem;
    float* s_sum_sq = shared_mem + blockDimx;
    
    s_sum[tid] = 0.0f;
    s_sum_sq[tid] = 0.0f;
    __syncthreads();
    
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    
    for (int i = tid; i < hidden; i += blockDimx) {
        float val = input[row * hidden + i];
        local_sum += val;
        local_sum_sq += val * val;
    }
    
    s_sum[tid] = local_sum;
    s_sum_sq[tid] = local_sum_sq;
    __syncthreads();
    
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float m = s_sum[0] / hidden;
        float v = s_sum_sq[0] / hidden - m * m;
        
        mean[row] = m;
        variance[row] = v;
    }
}

/**
 * Wrapper para compute_norm_stats.
 */
EXPORT int compute_norm_stats(
    const float* input,
    float* mean,
    float* variance,
    int rows,
    int hidden,
    cudaStream_t stream
) {
    int threads = NORM_BLOCK_SIZE;
    size_t shared_mem = 2 * threads * sizeof(float);
    
    compute_norm_stats_kernel<<<rows, threads, shared_mem, stream>>>(
        input, mean, variance, rows, hidden
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

/**
 * Kernel para aplicar normalização com estatísticas pré-computadas.
 */
__global__ void apply_norm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ mean,
    const float* __restrict__ variance,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    
    int tid = threadIdx.x;
    
    float m = mean[row];
    float inv_std = 1.0f / sqrtf(variance[row] + eps);
    
    for (int i = tid; i < hidden; i += blockDim.x) {
        float normalized = (input[row * hidden + i] - m) * inv_std;
        output[row * hidden + i] = normalized * weight[i] + bias[i];
    }
}

/**
 * Wrapper para apply_norm.
 */
EXPORT int apply_norm(
    const float* input,
    const float* mean,
    const float* variance,
    const float* weight,
    const float* bias,
    float* output,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    int threads = NORM_BLOCK_SIZE;
    
    apply_norm_kernel<<<rows, threads, 0, stream>>>(
        input, mean, variance, weight, bias, output, rows, hidden, eps
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

/**
 * Kernel para initializesr tensor com zeros.
 */
__global__ void zero_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = 0.0f;
    }
}

EXPORT int zero_tensor(float* data, int size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    zero_kernel<<<blocks, threads, 0, stream>>>(data, size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

/**
 * Kernel para copiar tensor.
 */
__global__ void copy_tensor_kernel(const float* src, float* dst, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

EXPORT int copy_tensor(const float* src, float* dst, int size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    copy_tensor_kernel<<<blocks, threads, 0, stream>>>(src, dst, size);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

#ifdef __cplusplus
}
#endif
