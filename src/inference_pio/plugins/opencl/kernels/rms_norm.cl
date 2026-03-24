/*
=============================================================================
OPENCL KERNELS - RMS NORM & LAYER NORM
=============================================================================

Kernels OpenCL para normalização RMS e Layer Normalization.
Implementa versões fused com residual connection.

100% código próprio - ZERO dependências externas.
=============================================================================
*/

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

/* =============================================================================
   KERNEL 1: RMS NORM
   Root Mean Square Normalization.
   ============================================================================= */

__kernel void rms_norm(__global const float* input,
                       __global const float* weight,
                       __global float* output,
                       const int rows,
                       const int cols,
                       const float eps) {
    int row = get_global_id(0);
    int tid = get_local_id(0);
    int blockDimx = get_local_size(0);
    
    if (row >= rows) return;

    // Local memory para redução
    __local float shared_sum[BLOCK_SIZE];
    shared_sum[tid] = 0.0f;

    // Pass 1: Somar quadrados
    float local_sum_sq = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        local_sum_sq += val * val;
    }
    shared_sum[tid] = local_sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução para soma global
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_sum = shared_sum[0];
    float rms = sqrt(global_sum / cols + eps);
    float inv_rms = 1.0f / rms;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Normalizar e aplicar weight
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        output[row * cols + i] = (val / rms) * weight[i];
    }
}

/* =============================================================================
   KERNEL 2: FUSED ADD + RMS NORM
   Adiciona residual e normaliza em um único kernel.
   ============================================================================= */

__kernel void fused_add_rms_norm(__global float* input,       // x + residual (in-place)
                                 __global const float* residual,
                                 __global const float* weight,
                                 __global float* output,
                                 const int rows,
                                 const int cols,
                                 const float eps) {
    int row = get_global_id(0);
    int tid = get_local_id(0);
    int blockDimx = get_local_size(0);
    
    if (row >= rows) return;

    __local float shared_sum[BLOCK_SIZE];
    shared_sum[tid] = 0.0f;

    // Pass 1: Adicionar residual e somar quadrados
    float local_sum_sq = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float x_val = input[row * cols + i];
        float res_val = residual[row * cols + i];
        float fused = x_val + res_val;
        input[row * cols + i] = fused;  // Store back para residual connection
        local_sum_sq += fused * fused;
    }
    shared_sum[tid] = local_sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_sum = shared_sum[0];
    float rms = sqrt(global_sum / cols + eps);
    float inv_rms = 1.0f / rms;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Normalizar e aplicar weight
    for (int i = tid; i < cols; i += blockDimx) {
        float fused = input[row * cols + i];
        output[row * cols + i] = (fused / rms) * weight[i];
    }
}

/* =============================================================================
   KERNEL 3: LAYER NORM
   Layer Normalization com mean e variance.
   ============================================================================= */

__kernel void layer_norm(__global const float* input,
                         __global const float* weight,
                         __global const float* bias,
                         __global float* output,
                         const int rows,
                         const int cols,
                         const float eps) {
    int row = get_global_id(0);
    int tid = get_local_id(0);
    int blockDimx = get_local_size(0);
    
    if (row >= rows) return;

    __local float shared_mean[BLOCK_SIZE];
    __local float shared_var[BLOCK_SIZE];

    shared_mean[tid] = 0.0f;
    shared_var[tid] = 0.0f;

    // Pass 1: Calcular mean
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        local_sum += val;
    }
    shared_mean[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução para mean
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_mean[tid] += shared_mean[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_mean = shared_mean[0] / cols;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Calcular variance
    float local_var = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        float diff = val - global_mean;
        local_var += diff * diff;
    }
    shared_var[tid] = local_var;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução para variance
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_var[tid] += shared_var[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_var = shared_var[0] / cols;
    float inv_std = 1.0f / sqrt(global_var + eps);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 3: Normalizar com weight e bias
    for (int i = tid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        float normalized = (val - global_mean) * inv_std;
        output[row * cols + i] = normalized * weight[i] + bias[i];
    }
}

/* =============================================================================
   KERNEL 4: FUSED ADD + LAYER NORM
   Adiciona residual e aplica layer norm em um único kernel.
   ============================================================================= */

__kernel void fused_add_layer_norm(__global float* input,
                                   __global const float* residual,
                                   __global const float* weight,
                                   __global const float* bias,
                                   __global float* output,
                                   const int rows,
                                   const int cols,
                                   const float eps) {
    int row = get_global_id(0);
    int tid = get_local_id(0);
    int blockDimx = get_local_size(0);
    
    if (row >= rows) return;

    __local float shared_mean[BLOCK_SIZE];
    __local float shared_var[BLOCK_SIZE];

    shared_mean[tid] = 0.0f;
    shared_var[tid] = 0.0f;

    // Pass 1: Adicionar residual e calcular mean
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float x_val = input[row * cols + i];
        float res_val = residual[row * cols + i];
        float fused = x_val + res_val;
        input[row * cols + i] = fused;
        local_sum += fused;
    }
    shared_mean[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução mean
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_mean[tid] += shared_mean[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_mean = shared_mean[0] / cols;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Calcular variance
    float local_var = 0.0f;
    for (int i = tid; i < cols; i += blockDimx) {
        float fused = input[row * cols + i];
        float diff = fused - global_mean;
        local_var += diff * diff;
    }
    shared_var[tid] = local_var;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução variance
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_var[tid] += shared_var[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float global_var = shared_var[0] / cols;
    float inv_std = 1.0f / sqrt(global_var + eps);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 3: Normalizar com weight e bias
    for (int i = tid; i < cols; i += blockDimx) {
        float fused = input[row * cols + i];
        float normalized = (fused - global_mean) * inv_std;
        output[row * cols + i] = normalized * weight[i] + bias[i];
    }
}
