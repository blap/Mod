/**
 * CUDA Fused Kernels for Reduced Memory Transfers
 * 
 * Fuses operations like:
 * 1. Linear + Activation (GELU/SiLU)
 * 2. LayerNorm + Linear
 * 3. MatMul + Bias + Activation
 * 4. RMSNorm + residual + Linear
 * 
 * Author: Inference-PIO Team
 * License: MIT
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>
#include <cstdio>

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Constants and Helper Functions
// ============================================================================

#ifndef M_PI
    #define M_PI 3.14159265358979323846
#endif

// Constants for device code (use #define for CUDA device compatibility)
#define SQRT_2_PI 0.7978845608028654f
#define GELU_COEF 0.044715f

// Fast device functions for activations
__device__ __forceinline__ float gelu_op(float x) {
    // GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    float x3 = x * x * x;
    float inner = SQRT_2_PI * (x + GELU_COEF * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float silu_op(float x) {
    // SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float relu_op(float x) {
    return fmaxf(0.0f, x);
}

__device__ __forceinline__ float sigmoid_op(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// FUSED LINEAR + ACTIVATION KERNELS
// ============================================================================

/**
 * Fused Linear + GELU kernel.
 * Computes: GELU(W * x + b)
 * 
 * @param input Input tensor [batch_size, in_features]
 * @param weight Weight matrix [out_features, in_features]
 * @param bias Bias vector [out_features]
 * @param output Output tensor [batch_size, out_features]
 * @param batch_size Batch size
 * @param in_features Input features
 * @param out_features Output features
 */
__global__ void fused_linear_gelu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_features,
    int out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_outputs = batch_size * out_features;
    
    if (idx >= total_outputs) return;
    
    int batch_idx = idx / out_features;
    int out_idx = idx % out_features;
    
    // MatMul: dot product of input row with weight column
    float sum = 0.0f;
    const float* input_row = input + batch_idx * in_features;
    
    #pragma unroll 4
    for (int i = 0; i < in_features; i++) {
        sum += input_row[i] * weight[out_features * i + out_idx];
    }
    
    // Add bias
    sum += bias[out_idx];
    
    // GELU activation
    output[idx] = gelu_op(sum);
}

/**
 * Fused Linear + SiLU kernel.
 * Computes: SiLU(W * x + b)
 */
__global__ void fused_linear_silu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_features,
    int out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_outputs = batch_size * out_features;
    
    if (idx >= total_outputs) return;
    
    int batch_idx = idx / out_features;
    int out_idx = idx % out_features;
    
    // MatMul
    float sum = 0.0f;
    const float* input_row = input + batch_idx * in_features;
    
    #pragma unroll 4
    for (int i = 0; i < in_features; i++) {
        sum += input_row[i] * weight[out_features * i + out_idx];
    }
    
    // Add bias
    sum += bias[out_idx];
    
    // SiLU activation
    output[idx] = silu_op(sum);
}

/**
 * Fused Linear + ReLU kernel.
 * Computes: ReLU(W * x + b)
 */
__global__ void fused_linear_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_features,
    int out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_outputs = batch_size * out_features;
    
    if (idx >= total_outputs) return;
    
    int batch_idx = idx / out_features;
    int out_idx = idx % out_features;
    
    // MatMul
    float sum = 0.0f;
    const float* input_row = input + batch_idx * in_features;
    
    #pragma unroll 4
    for (int i = 0; i < in_features; i++) {
        sum += input_row[i] * weight[out_features * i + out_idx];
    }
    
    // Add bias and ReLU
    output[idx] = relu_op(sum + bias[out_idx]);
}

// ============================================================================
// FUSED LAYERNORM + LINEAR KERNELS
// ============================================================================

/**
 * Fused LayerNorm + Linear kernel.
 * Computes: Linear(LayerNorm(x))
 * 
 * @param input Input tensor [batch_size, features]
 * @param ln_weight LayerNorm weight [features]
 * @param ln_bias LayerNorm bias [features]
 * @param weight Linear weight [features, features]
 * @param bias Linear bias [features]
 * @param output Output tensor [batch_size, features]
 * @param batch_size Batch size
 * @param features Number of features
 * @param eps Epsilon for numerical stability
 */
__global__ void fused_layernorm_linear_kernel(
    const float* __restrict__ input,
    const float* __restrict__ ln_weight,
    const float* __restrict__ ln_bias,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int features,
    float eps
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    int tid = threadIdx.x;
    
    // Use shared memory for reduction
    extern __shared__ float shared[];
    float* shared_sum = shared;
    float* shared_sq_sum = shared + blockDim.x;
    
    // Initialize shared memory
    shared_sum[tid] = 0.0f;
    shared_sq_sum[tid] = 0.0f;
    __syncthreads();
    
    // Each thread computes partial sum
    float local_sum = 0.0f;
    float local_sq_sum = 0.0f;
    
    for (int i = tid; i < features; i += blockDim.x) {
        float val = input[batch_idx * features + i];
        local_sum += val;
        local_sq_sum += val * val;
    }
    
    shared_sum[tid] = local_sum;
    shared_sq_sum[tid] = local_sq_sum;
    __syncthreads();
    
    // Reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
            shared_sq_sum[tid] += shared_sq_sum[tid + stride];
        }
        __syncthreads();
    }
    
    float mean = shared_sum[0] / features;
    float variance = shared_sq_sum[0] / features - mean * mean;
    float inv_std = rsqrtf(variance + eps);
    
    __syncthreads();
    
    // Apply LayerNorm and Linear
    for (int i = tid; i < features; i += blockDim.x) {
        // LayerNorm
        float normalized = (input[batch_idx * features + i] - mean) * inv_std;
        normalized = normalized * ln_weight[i] + ln_bias[i];
        
        // Linear (simplified - same features in/out)
        float out_sum = 0.0f;
        for (int j = 0; j < features; j++) {
            out_sum += normalized * weight[i * features + j];
        }
        output[batch_idx * features + i] = out_sum + bias[i];
    }
}

/**
 * Fused RMSNorm + Linear kernel (more efficient than LayerNorm).
 * Computes: Linear(RMSNorm(x))
 */
__global__ void fused_rmsnorm_linear_kernel(
    const float* __restrict__ input,
    const float* __restrict__ rms_weight,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int features,
    float eps
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    int tid = threadIdx.x;
    
    // Shared memory for reduction
    extern __shared__ float shared[];
    shared[tid] = 0.0f;
    __syncthreads();
    
    // Compute sum of squares
    float local_sq_sum = 0.0f;
    for (int i = tid; i < features; i += blockDim.x) {
        float val = input[batch_idx * features + i];
        local_sq_sum += val * val;
    }
    
    shared[tid] = local_sq_sum;
    __syncthreads();
    
    // Reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    float rms = rsqrtf(shared[0] / features + eps);
    __syncthreads();
    
    // Apply RMSNorm and Linear
    for (int i = tid; i < features; i += blockDim.x) {
        // RMSNorm
        float normalized = input[batch_idx * features + i] * rms * rms_weight[i];
        
        // Linear
        float out_sum = 0.0f;
        for (int j = 0; j < features; j++) {
            out_sum += normalized * weight[i * features + j];
        }
        output[batch_idx * features + i] = out_sum + bias[i];
    }
}

// ============================================================================
// FUSED MATMUL + BIAS + ACTIVATION KERNELS
// ============================================================================

/**
 * Fused MatMul + Bias + Activation kernel.
 * Computes: Activation(A * B + bias)
 * 
 * @param A Input matrix [M, K]
 * @param B Weight matrix [K, N]
 * @param bias Bias vector [N]
 * @param C Output matrix [M, N]
 * @param M Rows of A and C
 * @param N Columns of B and C
 * @param K Columns of A, rows of B
 * @param activation_type 0=none, 1=gelu, 2=silu, 3=relu, 4=sigmoid
 */
__global__ void fused_matmul_bias_activation_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int activation_type
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= M || col >= N) return;
    
    // MatMul
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        sum += A[row * K + i] * B[i * N + col];
    }
    
    // Add bias
    sum += bias[col];
    
    // Activation
    switch (activation_type) {
        case 1: // GELU
            C[row * N + col] = gelu_op(sum);
            break;
        case 2: // SiLU
            C[row * N + col] = silu_op(sum);
            break;
        case 3: // ReLU
            C[row * N + col] = relu_op(sum);
            break;
        case 4: // Sigmoid
            C[row * N + col] = sigmoid_op(sum);
            break;
        default: // No activation
            C[row * N + col] = sum;
            break;
    }
}

/**
 * Tiled version of fused MatMul for better performance.
 * Uses shared memory tiling for improved memory access patterns.
 */
__global__ void fused_matmul_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int activation_type
) {
    const int TILE_SIZE = 16;
    
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    float sum = 0.0f;
    
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        // Load tile of A
        int a_col = t * TILE_SIZE + threadIdx.x;
        if (row < M && a_col < K) {
            As[threadIdx.y][threadIdx.x] = A[row * K + a_col];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        // Load tile of B
        int b_row = t * TILE_SIZE + threadIdx.y;
        if (b_row < K && col < N) {
            Bs[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        __syncthreads();
        
        // Compute partial dot product
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        // Add bias
        sum += bias[col];
        
        // Activation
        switch (activation_type) {
            case 1: // GELU
                C[row * N + col] = gelu_op(sum);
                break;
            case 2: // SiLU
                C[row * N + col] = silu_op(sum);
                break;
            case 3: // ReLU
                C[row * N + col] = relu_op(sum);
                break;
            case 4: // Sigmoid
                C[row * N + col] = sigmoid_op(sum);
                break;
            default:
                C[row * N + col] = sum;
                break;
        }
    }
}

// ============================================================================
// FUSED ATTENTION KERNELS
// ============================================================================

/**
 * Fused QKV projection kernel.
 * Computes Q, K, V from hidden state in a single kernel.
 */
__global__ void fused_qkv_projection_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ W_q,
    const float* __restrict__ W_k,
    const float* __restrict__ W_v,
    const float* __restrict__ b_q,
    const float* __restrict__ b_k,
    const float* __restrict__ b_v,
    float* __restrict__ Q,
    float* __restrict__ K,
    float* __restrict__ V,
    int batch_size,
    int seq_len,
    int hidden_dim,
    int num_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_len * hidden_dim;
    
    if (idx >= total) return;
    
    int tmp = idx;
    int d = tmp % head_dim;
    tmp /= head_dim;
    int h = tmp % num_heads;
    tmp /= num_heads;
    int s = tmp % seq_len;
    int b = tmp / seq_len;
    
    int hidden_idx = ((b * seq_len + s) * hidden_dim + h * head_dim) + d;
    float h_val = hidden[hidden_idx];
    
    // Project to Q, K, V
    int qkv_idx = (b * num_heads + h) * seq_len * head_dim + s * head_dim + d;
    
    // Q projection
    float q_sum = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        q_sum += hidden[(b * seq_len + s) * hidden_dim + i] * 
                 W_q[h * head_dim * hidden_dim + d * hidden_dim + i];
    }
    Q[qkv_idx] = q_sum + b_q[h * head_dim + d];
    
    // K projection
    float k_sum = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        k_sum += hidden[(b * seq_len + s) * hidden_dim + i] * 
                 W_k[h * head_dim * hidden_dim + d * hidden_dim + i];
    }
    K[qkv_idx] = k_sum + b_k[h * head_dim + d];
    
    // V projection
    float v_sum = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        v_sum += hidden[(b * seq_len + s) * hidden_dim + i] * 
                 W_v[h * head_dim * hidden_dim + d * hidden_dim + i];
    }
    V[qkv_idx] = v_sum + b_v[h * head_dim + d];
}

// ============================================================================
// FUSED RESIDUAL + NORM KERNELS
// ============================================================================

/**
 * Fused Add + RMSNorm kernel.
 * Computes: RMSNorm(x + residual)
 */
__global__ void fused_add_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch_size,
    int features,
    float eps
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    int tid = threadIdx.x;
    
    // Shared memory for reduction
    extern __shared__ float shared[];
    shared[tid] = 0.0f;
    __syncthreads();
    
    // Compute sum of squares of (x + residual)
    float local_sq_sum = 0.0f;
    for (int i = tid; i < features; i += blockDim.x) {
        float val = x[batch_idx * features + i] + residual[batch_idx * features + i];
        local_sq_sum += val * val;
    }
    
    shared[tid] = local_sq_sum;
    __syncthreads();
    
    // Reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    float rms = rsqrtf(shared[0] / features + eps);
    __syncthreads();
    
    // Apply normalization
    for (int i = tid; i < features; i += blockDim.x) {
        float val = x[batch_idx * features + i] + residual[batch_idx * features + i];
        output[batch_idx * features + i] = val * rms * weight[i];
    }
}

/**
 * Fused Add + RMSNorm + Linear kernel.
 * Computes: Linear(RMSNorm(x + residual))
 */
__global__ void fused_add_rmsnorm_linear_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ rms_weight,
    const float* __restrict__ linear_weight,
    const float* __restrict__ linear_bias,
    float* __restrict__ output,
    int batch_size,
    int features,
    float eps
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    int tid = threadIdx.x;
    
    // Shared memory
    extern __shared__ float shared[];
    shared[tid] = 0.0f;
    __syncthreads();
    
    // Compute RMS
    float local_sq_sum = 0.0f;
    for (int i = tid; i < features; i += blockDim.x) {
        float val = x[batch_idx * features + i] + residual[batch_idx * features + i];
        local_sq_sum += val * val;
    }
    
    shared[tid] = local_sq_sum;
    __syncthreads();
    
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    float rms = rsqrtf(shared[0] / features + eps);
    __syncthreads();
    
    // Apply RMSNorm + Linear
    for (int i = tid; i < features; i += blockDim.x) {
        float val = x[batch_idx * features + i] + residual[batch_idx * features + i];
        float normalized = val * rms * rms_weight[i];
        
        float out_sum = 0.0f;
        for (int j = 0; j < features; j++) {
            out_sum += normalized * linear_weight[i * features + j];
        }
        output[batch_idx * features + i] = out_sum + linear_bias[i];
    }
}

// ============================================================================
// WRAPPER FUNCTIONS (C API)
// ============================================================================

/**
 * Launch fused Linear + GELU kernel.
 */
EXPORT cudaError_t cuda_fused_linear_gelu(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    cudaStream_t stream
) {
    int total_outputs = batch_size * out_features;
    int threads_per_block = 256;
    int num_blocks = (total_outputs + threads_per_block - 1) / threads_per_block;
    
    fused_linear_gelu_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        input, weight, bias, output,
        batch_size, in_features, out_features
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused Linear + SiLU kernel.
 */
EXPORT cudaError_t cuda_fused_linear_silu(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    cudaStream_t stream
) {
    int total_outputs = batch_size * out_features;
    int threads_per_block = 256;
    int num_blocks = (total_outputs + threads_per_block - 1) / threads_per_block;
    
    fused_linear_silu_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        input, weight, bias, output,
        batch_size, in_features, out_features
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused Linear + ReLU kernel.
 */
EXPORT cudaError_t cuda_fused_linear_relu(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    cudaStream_t stream
) {
    int total_outputs = batch_size * out_features;
    int threads_per_block = 256;
    int num_blocks = (total_outputs + threads_per_block - 1) / threads_per_block;
    
    fused_linear_relu_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        input, weight, bias, output,
        batch_size, in_features, out_features
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused LayerNorm + Linear kernel.
 */
EXPORT cudaError_t cuda_fused_layernorm_linear(
    const float* input,
    const float* ln_weight,
    const float* ln_bias,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int features,
    float eps,
    cudaStream_t stream
) {
    int threads_per_block = 256;
    int shared_mem_size = 2 * threads_per_block * sizeof(float);
    
    fused_layernorm_linear_kernel<<<batch_size, threads_per_block, shared_mem_size, stream>>>(
        input, ln_weight, ln_bias, weight, bias, output,
        batch_size, features, eps
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused RMSNorm + Linear kernel.
 */
EXPORT cudaError_t cuda_fused_rmsnorm_linear(
    const float* input,
    const float* rms_weight,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int features,
    float eps,
    cudaStream_t stream
) {
    int threads_per_block = 256;
    int shared_mem_size = threads_per_block * sizeof(float);
    
    fused_rmsnorm_linear_kernel<<<batch_size, threads_per_block, shared_mem_size, stream>>>(
        input, rms_weight, weight, bias, output,
        batch_size, features, eps
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused MatMul + Bias + Activation kernel.
 */
EXPORT cudaError_t cuda_fused_matmul_bias_activation(
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    int M,
    int N,
    int K,
    int activation_type,
    cudaStream_t stream
) {
    dim3 threads_per_block(16, 16);
    dim3 num_blocks(
        (N + threads_per_block.x - 1) / threads_per_block.x,
        (M + threads_per_block.y - 1) / threads_per_block.y
    );
    
    fused_matmul_bias_activation_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        A, B, bias, C, M, N, K, activation_type
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused MatMul (tiled) + Bias + Activation kernel.
 */
EXPORT cudaError_t cuda_fused_matmul_tiled(
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    int M,
    int N,
    int K,
    int activation_type,
    cudaStream_t stream
) {
    dim3 threads_per_block(16, 16);
    dim3 num_blocks(
        (N + threads_per_block.x - 1) / threads_per_block.x,
        (M + threads_per_block.y - 1) / threads_per_block.y
    );
    
    fused_matmul_tiled_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        A, B, bias, C, M, N, K, activation_type
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused QKV projection kernel.
 */
EXPORT cudaError_t cuda_fused_qkv_projection(
    const float* hidden,
    const float* W_q,
    const float* W_k,
    const float* W_v,
    const float* b_q,
    const float* b_k,
    const float* b_v,
    float* Q,
    float* K,
    float* V,
    int batch_size,
    int seq_len,
    int hidden_dim,
    int num_heads,
    int head_dim,
    cudaStream_t stream
) {
    int total = batch_size * seq_len * hidden_dim;
    int threads_per_block = 256;
    int num_blocks = (total + threads_per_block - 1) / threads_per_block;
    
    fused_qkv_projection_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        hidden, W_q, W_k, W_v, b_q, b_k, b_v, Q, K, V,
        batch_size, seq_len, hidden_dim, num_heads, head_dim
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused Add + RMSNorm kernel.
 */
EXPORT cudaError_t cuda_fused_add_rmsnorm(
    const float* x,
    const float* residual,
    const float* weight,
    float* output,
    int batch_size,
    int features,
    float eps,
    cudaStream_t stream
) {
    int threads_per_block = 256;
    int shared_mem_size = threads_per_block * sizeof(float);
    
    fused_add_rmsnorm_kernel<<<batch_size, threads_per_block, shared_mem_size, stream>>>(
        x, residual, weight, output,
        batch_size, features, eps
    );
    
    return cudaGetLastError();
}

/**
 * Launch fused Add + RMSNorm + Linear kernel.
 */
EXPORT cudaError_t cuda_fused_add_rmsnorm_linear(
    const float* x,
    const float* residual,
    const float* rms_weight,
    const float* linear_weight,
    const float* linear_bias,
    float* output,
    int batch_size,
    int features,
    float eps,
    cudaStream_t stream
) {
    int threads_per_block = 256;
    int shared_mem_size = threads_per_block * sizeof(float);
    
    fused_add_rmsnorm_linear_kernel<<<batch_size, threads_per_block, shared_mem_size, stream>>>(
        x, residual, rms_weight, linear_weight, linear_bias, output,
        batch_size, features, eps
    );
    
    return cudaGetLastError();
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

/**
 * Get activation type from string name.
 */
EXPORT int cuda_get_activation_type(const char* name) {
    if (name == nullptr) return 0;
    
    if (strcmp(name, "gelu") == 0 || strcmp(name, "GELU") == 0) return 1;
    if (strcmp(name, "silu") == 0 || strcmp(name, "SiLU") == 0) return 2;
    if (strcmp(name, "relu") == 0 || strcmp(name, "ReLU") == 0) return 3;
    if (strcmp(name, "sigmoid") == 0 || strcmp(name, "Sigmoid") == 0) return 4;
    
    return 0; // none
}

/**
 * Get recommended block size for fused kernels.
 */
EXPORT int cuda_get_recommended_block_size(int problem_size) {
    if (problem_size < 256) return problem_size;
    if (problem_size < 512) return 256;
    if (problem_size < 1024) return 512;
    return 1024;
}

#ifdef __cplusplus
}
#endif
