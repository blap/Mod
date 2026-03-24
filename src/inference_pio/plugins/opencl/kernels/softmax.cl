/*
=============================================================================
OPENCL KERNELS - SOFTMAX
=============================================================================

Kernels OpenCL para operação Softmax otimizada.
Implementa várias estratégias: naive, stable, e masked.

100% código próprio - ZERO dependências externas.
=============================================================================
*/

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

/* =============================================================================
   KERNEL 1: SOFTMAX NAIVE
   Implementação básica em 3 passes.
   ============================================================================= */

__kernel void softmax_naive(__global const float* input,
                            __global float* output,
                            const int rows,
                            const int cols) {
    int row = get_global_id(0);
    if (row >= rows) return;

    // Pass 1: Encontrar máximo
    float max_val = -INFINITY;
    for (int i = 0; i < cols; i++) {
        float val = input[row * cols + i];
        if (val > max_val) max_val = val;
    }

    // Pass 2: Somar exp
    float sum_exp = 0.0f;
    for (int i = 0; i < cols; i++) {
        float val = input[row * cols + i];
        sum_exp += exp(val - max_val);
    }

    // Pass 3: Normalizar
    float inv_sum = 1.0f / (sum_exp + EPSILON);
    for (int i = 0; i < cols; i++) {
        float val = input[row * cols + i];
        output[row * cols + i] = exp(val - max_val) * inv_sum;
    }
}

/* =============================================================================
   KERNEL 2: SOFTMAX STABLE (2 passes com shared memory)
   Usa local memory para redução paralela.
   ============================================================================= */

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

__kernel void softmax_stable(__global const float* input,
                             __global float* output,
                             const int rows,
                             const int cols) {
    int row = get_global_id(0);
    int tid = get_local_id(0);
    int blockDimx = get_local_size(0);
    
    if (row >= rows) return;

    // Local memory para redução
    __local float shared_max[BLOCK_SIZE];
    __local float shared_sum[BLOCK_SIZE];

    // Inicializar shared memory
    shared_max[tid] = -INFINITY;
    shared_sum[tid] = 0.0f;

    // Pass 1: Encontrar máximo local
    float local_max = -INFINITY;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        if (val > local_max) local_max = val;
    }
    shared_max[tid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução para máximo global
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_max[tid] = max(shared_max[tid], shared_max[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_max = shared_max[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Somar exp
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        local_sum += exp(val - global_max);
    }
    shared_sum[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução para soma global
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_sum = shared_sum[0];
    float inv_sum = 1.0f / (global_sum + EPSILON);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 3: Normalizar
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        output[row * cols + i] = exp(val - global_max) * inv_sum;
    }
}

/* =============================================================================
   KERNEL 3: SOFTMAX MASKED (para attention causal)
   Aplica máscara antes de normalizar.
   ============================================================================= */

__kernel void softmax_masked(__global const float* input,
                             __global float* output,
                             __global const float* mask,  // 0 ou -inf
                             const int rows,
                             const int cols) {
    int row = get_global_id(0);
    int tid = get_local_id(0);
    int blockDimx = get_local_size(0);
    
    if (row >= rows) return;

    __local float shared_max[BLOCK_SIZE];
    __local float shared_sum[BLOCK_SIZE];

    shared_max[tid] = -INFINITY;
    shared_sum[tid] = 0.0f;

    // Pass 1: Máximo com máscara
    float local_max = -INFINITY;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        float masked_val = val + mask[row * cols + i];  // Adiciona máscara (-inf ou 0)
        if (masked_val > local_max) local_max = masked_val;
    }
    shared_max[tid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_max[tid] = max(shared_max[tid], shared_max[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_max = shared_max[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Soma com máscara
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        float masked_val = val + mask[row * cols + i];
        local_sum += exp(masked_val - global_max);
    }
    shared_sum[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_sum = shared_sum[0];
    float inv_sum = 1.0f / (global_sum + EPSILON);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 3: Normalizar com máscara
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        float masked_val = val + mask[row * cols + i];
        output[row * cols + i] = exp(masked_val - global_max) * inv_sum;
    }
}

/* =============================================================================
   KERNEL 4: SOFTMAX SCALE (para attention com scaling)
   Aplica scaling factor antes de softmax.
   ============================================================================= */

__kernel void softmax_scale(__global const float* input,
                            __global float* output,
                            const int rows,
                            const int cols,
                            const float scale) {
    int row = get_global_id(0);
    int tid = get_local_id(0);
    int blockDimx = get_local_size(0);
    
    if (row >= rows) return;

    __local float shared_max[BLOCK_SIZE];
    __local float shared_sum[BLOCK_SIZE];

    shared_max[tid] = -INFINITY;
    shared_sum[tid] = 0.0f;

    // Pass 1: Máximo com scale
    float local_max = -INFINITY;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i] * scale;
        if (val > local_max) local_max = val;
    }
    shared_max[tid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_max[tid] = max(shared_max[tid], shared_max[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_max = shared_max[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Soma com scale
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i] * scale;
        local_sum += exp(val - global_max);
    }
    shared_sum[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_sum = shared_sum[0];
    float inv_sum = 1.0f / (global_sum + EPSILON);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 3: Normalizar com scale
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i] * scale;
        output[row * cols + i] = exp(val - global_max) * inv_sum;
    }
}
