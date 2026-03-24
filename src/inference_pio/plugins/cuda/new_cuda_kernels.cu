// New Optimized CUDA Kernels for Inference
// Compatible with sm_61 and CUDA 12.9+

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include "./common/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define EXPORT __declspec(dllexport)

// Helper for CUDA error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            return -1; \
        } \
    } while (0)

// ============================================================================
// OPTIMIZED CUDA KERNELS FOR INFERENCE
// ============================================================================

/**
 * CUDA LM Head Forward Kernel
 * Projects hidden states to vocabulary logits with optional bias.
 * Optimized with #pragma unroll.
 */
__global__ void cuda_lm_head_forward_kernel(const float* __restrict__ hidden_states,
                                            const float* __restrict__ weight,
                                            const float* __restrict__ bias,
                                            float* __restrict__ output,
                                            int batch_seq,
                                            int hidden_size,
                                            int vocab_size) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= batch_seq || col >= vocab_size) return;

    float sum = 0.0f;
    const float* hidden_ptr = hidden_states + row * hidden_size;
    const float* weight_ptr = weight + col * hidden_size;

    // Unrolled dot product for better performance
    #pragma unroll 4
    for (int k = 0; k < hidden_size; k += 4) {
        #pragma unroll 4
        for (int u = 0; u < 4 && k + u < hidden_size; u++) {
            sum += hidden_ptr[k + u] * weight_ptr[k + u];
        }
    }

    // Add bias if provided
    if (bias != NULL) {
        sum += bias[col];
    }

    output[row * vocab_size + col] = sum;
}

/**
 * Launch CUDA LM Head Forward kernel.
 */
EXPORT int cuda_lm_head_forward(const float* hidden_states,
                                const float* weight,
                                const float* bias,
                                float* output,
                                int batch_seq,
                                int hidden_size,
                                int vocab_size) {
    if (hidden_states == NULL || weight == NULL || output == NULL) {
        return -1;
    }

    dim3 blockDim(256);
    dim3 gridDim((vocab_size + 255) / 256, batch_seq);

    cuda_lm_head_forward_kernel<<<gridDim, blockDim>>>(
        hidden_states, weight, bias, output, batch_seq, hidden_size, vocab_size
    );

    CUDA_CHECK(cudaGetLastError());
    return 0;
}

/**
 * CUDA Embedding Lookup Kernel
 * Looks up embeddings for input token indices.
 */
__global__ void cuda_embedding_lookup_kernel(const float* __restrict__ embedding_table,
                                             const int* __restrict__ indices,
                                             float* __restrict__ output,
                                             int num_tokens,
                                             int vocab_size,
                                             int hidden_size) {
    int token_idx = blockIdx.x;
    int dim_idx = threadIdx.x + blockIdx.y * blockDim.x;

    if (token_idx >= num_tokens || dim_idx >= hidden_size) return;

    int token_id = indices[token_idx];
    if (token_id < 0 || token_id >= vocab_size) {
        output[token_idx * hidden_size + dim_idx] = 0.0f;
        return;
    }

    output[token_idx * hidden_size + dim_idx] = embedding_table[token_id * hidden_size + dim_idx];
}

/**
 * Launch CUDA Embedding Lookup kernel.
 */
EXPORT int cuda_embedding_lookup(const float* embedding_table,
                                 const int* indices,
                                 float* output,
                                 int num_tokens,
                                 int vocab_size,
                                 int hidden_size) {
    if (embedding_table == NULL || indices == NULL || output == NULL) {
        return -1;
    }

    dim3 blockDim(256);
    dim3 gridDim(num_tokens, (hidden_size + 255) / 256);

    cuda_embedding_lookup_kernel<<<gridDim, blockDim>>>(
        embedding_table, indices, output, num_tokens, vocab_size, hidden_size
    );

    CUDA_CHECK(cudaGetLastError());
    return 0;
}

/**
 * CUDA RMSNorm Forward Kernel
 * Applies Root Mean Square Layer Normalization.
 */
__global__ void cuda_rmsnorm_forward_kernel(const float* __restrict__ input,
                                            const float* __restrict__ weight,
                                            float* __restrict__ output,
                                            int rows,
                                            int hidden_size,
                                            float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;

    extern __shared__ float shared_sum[];
    int tid = threadIdx.x;
    int blockDimx = blockDim.x;

    if (tid == 0) {
        shared_sum[0] = 0.0f;
    }
    __syncthreads();

    float local_sum = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < hidden_size; i += blockDimx) {
        float val = input[row * hidden_size + i];
        local_sum += val * val;
    }

    shared_sum[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float rms = rsqrtf(shared_sum[0] / hidden_size + eps);
        shared_sum[0] = rms;
    }
    __syncthreads();

    float scale = shared_sum[0];

    #pragma unroll 4
    for (int i = tid; i < hidden_size; i += blockDimx) {
        output[row * hidden_size + i] = input[row * hidden_size + i] * scale * weight[i];
    }
}

/**
 * Launch CUDA RMSNorm Forward kernel.
 */
EXPORT int cuda_rmsnorm_forward(const float* input,
                                const float* weight,
                                float* output,
                                int rows,
                                int hidden_size,
                                float eps) {
    if (input == NULL || weight == NULL || output == NULL) {
        return -1;
    }

    int threads = 256;
    if (hidden_size < 256) threads = hidden_size;
    if (threads < 32) threads = 32;
    if (threads > 256) threads = 256;

    dim3 blockDim(threads);
    dim3 gridDim(rows);
    size_t shared_mem_size = threads * sizeof(float);

    cuda_rmsnorm_forward_kernel<<<gridDim, blockDim, shared_mem_size>>>(
        input, weight, output, rows, hidden_size, eps
    );

    CUDA_CHECK(cudaGetLastError());
    return 0;
}

/**
 * CUDA SiLU Forward Kernel
 * Computes SiLU(x) = x * sigmoid(x)
 */
__global__ void cuda_silu_forward_kernel(const float* __restrict__ input,
                                         float* __restrict__ output,
                                         int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int base_idx = idx * 4;
    if (base_idx >= size) return;

    #pragma unroll 4
    for (int i = 0; i < 4; i++) {
        int i_idx = base_idx + i;
        if (i_idx < size) {
            float x = input[i_idx];
            float sigmoid = 1.0f / (1.0f + expf(-x));
            output[i_idx] = x * sigmoid;
        }
    }
}

/**
 * Launch CUDA SiLU Forward kernel.
 */
EXPORT int cuda_silu_forward(const float* input,
                             float* output,
                             int size) {
    if (input == NULL || output == NULL) {
        return -1;
    }

    dim3 blockDim(256);
    dim3 gridDim((size + 256 * 4 - 1) / (256 * 4));

    cuda_silu_forward_kernel<<<gridDim, blockDim>>>(input, output, size);

    CUDA_CHECK(cudaGetLastError());
    return 0;
}

/**
 * CUDA GELU Forward Kernel
 * Computes GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */
__global__ void cuda_gelu_forward_kernel(const float* __restrict__ input,
                                         float* __restrict__ output,
                                         int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int base_idx = idx * 4;
    if (base_idx >= size) return;

    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;

    #pragma unroll 4
    for (int i = 0; i < 4; i++) {
        int i_idx = base_idx + i;
        if (i_idx < size) {
            float x = input[i_idx];
            float x3 = x * x * x;
            float inner = sqrt_2_over_pi * (x + coeff * x3);
            float tanh_val = tanhf(inner);
            output[i_idx] = 0.5f * x * (1.0f + tanh_val);
        }
    }
}

/**
 * Launch CUDA GELU Forward kernel.
 */
EXPORT int cuda_gelu_forward(const float* input,
                             float* output,
                             int size) {
    if (input == NULL || output == NULL) {
        return -1;
    }

    dim3 blockDim(256);
    dim3 gridDim((size + 256 * 4 - 1) / (256 * 4));

    cuda_gelu_forward_kernel<<<gridDim, blockDim>>>(input, output, size);

    CUDA_CHECK(cudaGetLastError());
    return 0;
}

#ifdef __cplusplus
}
#endif
