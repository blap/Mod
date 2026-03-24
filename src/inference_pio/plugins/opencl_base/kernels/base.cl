// ============================================================================
// OpenCL Base Kernels
// ============================================================================
// Common kernels for all OpenCL plugins (generic, Intel, AMD)
// Optimized for performance with parallel reduction and tiling
// ============================================================================

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define FLT_MAX 3.40282347e+38f
#define TILE_SIZE 16

// ============================================================================
// Matrix Multiplication Kernels
// ============================================================================

// Naive MatMul kernel - simple but effective for small matrices
__kernel void matmul_naive(__global const float* A,
                           __global const float* B,
                           __global float* C,
                           const int M, const int N, const int K) {
    int row = get_global_id(0);
    int col = get_global_id(1);

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        sum += A[row * K + i] * B[i * N + col];
    }
    C[row * N + col] = sum;
}

// Tiled MatMul kernel - optimized with local memory
__kernel void matmul_tiled(__global const float* A,
                           __global const float* B,
                           __global float* C,
                           int M, int N, int K) {
    __local float As[TILE_SIZE][TILE_SIZE];
    __local float Bs[TILE_SIZE][TILE_SIZE];

    int bx = get_group_id(0);
    int by = get_group_id(1);
    int tx = get_local_id(0);
    int ty = get_local_id(1);

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        int a_row = row;
        int a_col = t * TILE_SIZE + tx;
        As[ty][tx] = (a_row < M && a_col < K) ? A[a_row * K + a_col] : 0.0f;

        int b_row = t * TILE_SIZE + ty;
        int b_col = col;
        Bs[ty][tx] = (b_row < K && b_col < N) ? B[b_row * N + b_col] : 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ============================================================================
// Softmax Kernel
// ============================================================================

__kernel void softmax(__global const float* input,
                      __global float* output,
                      int rows, int cols) {
    int row = get_global_id(0);
    int lid = get_local_id(0);
    int blockDimx = get_local_size(0);

    if (row >= rows) return;

    // Find max
    float max_val = -FLT_MAX;
    for (int i = lid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        if (val > max_val) max_val = val;
    }

    // Shared memory for reduction
    __local float shared_max[256];
    shared_max[lid] = max_val;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            shared_max[lid] = max(shared_max[lid], shared_max[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    max_val = shared_max[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = lid; i < cols; i += blockDimx) {
        float exp_val = exp(input[row * cols + i] - max_val);
        output[row * cols + i] = exp_val;
        sum += exp_val;
    }

    // Reduction for sum
    __local float shared_sum[256];
    shared_sum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            shared_sum[lid] += shared_sum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    sum = shared_sum[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Normalize
    float inv_sum = 1.0f / (sum + 1e-6f);
    for (int i = lid; i < cols; i += blockDimx) {
        output[row * cols + i] *= inv_sum;
    }
}

// ============================================================================
// RMSNorm Kernel
// ============================================================================

__kernel void rms_norm(__global const float* input,
                       __global const float* weight,
                       __global float* output,
                       int size, float eps) {
    int row = get_global_id(0);
    int lid = get_local_id(0);
    int blockDimx = get_local_size(0);

    if (row >= size / blockDimx) return;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int i = lid; i < blockDimx; i += blockDimx) {
        float val = input[row * blockDimx + i];
        sum_sq += val * val;
    }

    // Shared memory for reduction
    __local float shared_sum[256];
    shared_sum[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            shared_sum[lid] += shared_sum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float rms = sqrt(shared_sum[0] / blockDimx + eps);
    float inv_rms = 1.0f / rms;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Normalize
    for (int i = lid; i < blockDimx; i += blockDimx) {
        float val = input[row * blockDimx + i];
        float w = weight[i];
        output[row * blockDimx + i] = val * inv_rms * w;
    }
}

// ============================================================================
// Activation Kernels
// ============================================================================

// SiLU (Swish) activation: x * sigmoid(x)
__kernel void silu_activation(__global const float* input,
                              __global float* output,
                              int size) {
    int i = get_global_id(0);
    if (i >= size) return;

    float x = input[i];
    float sigmoid = 1.0f / (1.0f + exp(-x));
    output[i] = x * sigmoid;
}

// Vectorized SiLU - processes 4 elements per thread
__kernel void silu_vectorized(__global const float* input,
                              __global float* output,
                              int size) {
    int idx = get_global_id(0) * 4;
    if (idx >= size) return;

    for (int i = idx; i < min(idx + 4, size); i++) {
        float x = input[i];
        float sig = 1.0f / (1.0f + exp(-x));
        output[i] = x * sig;
    }
}

// GELU activation
__kernel void gelu_activation(__global const float* input,
                              __global float* output,
                              int size) {
    int i = get_global_id(0);
    if (i >= size) return;

    float x = input[i];
    const float sqrt_2_over_pi = 0.7978845608f;
    float tanh_arg = sqrt_2_over_pi * (x + 0.044715f * x * x * x);
    output[i] = 0.5f * x * (1.0f + tanh(tanh_arg));
}

// ReLU activation
__kernel void relu_activation(__global const float* input,
                              __global float* output,
                              int size) {
    int i = get_global_id(0);
    if (i >= size) return;

    float x = input[i];
    output[i] = x > 0.0f ? x : 0.0f;
}

// ============================================================================
// Element-wise Kernels
// ============================================================================

__kernel void fill_kernel(__global float* data, float value, int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        data[idx] = value;
    }
}

__kernel void add_kernel(__global const float* a,
                         __global const float* b,
                         __global float* out,
                         int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

__kernel void mul_kernel(__global const float* a,
                         __global const float* b,
                         __global float* out,
                         int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = a[idx] * b[idx];
    }
}

__kernel void scale_kernel(__global const float* input,
                           float scale,
                           __global float* out,
                           int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = input[idx] * scale;
    }
}

// ============================================================================
// RoPE (Rotary Position Embedding) Kernel
// ============================================================================

__kernel void rope_kernel(__global const float* q,
                          __global const float* k,
                          __global const float* cos,
                          __global const float* sin,
                          __global float* out_q,
                          __global float* out_k,
                          int B, int S, int H, int D) {
    int idx = get_global_id(0);
    int total = B * S * H * (D / 2);
    if (idx >= total) return;

    int pair_idx = idx % (D / 2);
    int tmp = idx / (D / 2);
    int h = tmp % H;
    tmp /= H;
    int s = tmp % S;
    int b = tmp / S;

    float cos_val = cos[s * (D/2) + pair_idx];
    float sin_val = sin[s * (D/2) + pair_idx];

    int base = ((b * S + s) * H + h) * D + pair_idx * 2;

    float q0 = q[base];
    float q1 = q[base + 1];
    float k0 = k[base];
    float k1 = k[base + 1];

    float q0_rot = q0 * cos_val - q1 * sin_val;
    float q1_rot = q0 * sin_val + q1 * cos_val;
    float k0_rot = k0 * cos_val - k1 * sin_val;
    float k1_rot = k0 * sin_val + k1 * cos_val;

    out_q[base] = q0_rot;
    out_q[base + 1] = q1_rot;
    out_k[base] = k0_rot;
    out_k[base + 1] = k1_rot;
}

// ============================================================================
// ArgMax Kernel
// ============================================================================

__kernel void argmax_kernel(__global const float* input,
                            __global int* out,
                            int rows, int cols) {
    int row = get_global_id(0);
    int lid = get_local_id(0);
    int blockDimx = get_local_size(0);

    __local float local_max[256];
    __local int local_idx[256];

    float max_val = -FLT_MAX;
    int max_idx = 0;
    for (int i = lid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }
    local_max[lid] = max_val;
    local_idx[lid] = max_idx;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            if (local_max[lid + stride] > local_max[lid]) {
                local_max[lid] = local_max[lid + stride];
                local_idx[lid] = local_idx[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        out[row] = local_idx[0];
    }
}

// ============================================================================
// Embedding Lookup Kernel
// ============================================================================

__kernel void embed_kernel(__global const float* weight,
                           __global const float* indices,
                           __global float* out,
                           int num_indices, int embed_dim) {
    int idx = get_global_id(0);
    int total = num_indices * embed_dim;
    if (idx >= total) return;

    int d = idx % embed_dim;
    int i = idx / embed_dim;
    int token_id = (int)indices[i];
    out[idx] = weight[token_id * embed_dim + d];
}

// ============================================================================
// Concatenate Kernel
// ============================================================================

__kernel void cat_kernel(__global const float* in1,
                         __global const float* in2,
                         __global float* out,
                         int size1, int size2) {
    int idx = get_global_id(0);
    int total = size1 + size2;
    if (idx >= total) return;

    if (idx < size1) {
        out[idx] = in1[idx];
    } else {
        out[idx] = in2[idx - size1];
    }
}

// ============================================================================
// Reshape Copy Kernel
// ============================================================================

__kernel void reshape_copy_kernel(__global const float* input,
                                  __global float* out,
                                  int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = input[idx];
    }
}

// ============================================================================
// Transpose 2D Kernel
// ============================================================================

__kernel void transpose_2d_kernel(__global const float* input,
                                  __global float* out,
                                  int rows, int cols) {
    int row = get_global_id(0);
    int col = get_global_id(1);

    if (row < rows && col < cols) {
        out[col * rows + row] = input[row * cols + col];
    }
}
