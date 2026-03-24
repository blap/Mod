/**
 * =============================================================================
 * CUDA KERNELS MODULE - MLP OPERATIONS
 * =============================================================================
 *
 * Módulo dedicado para operações de MLP em CUDA.
 *
 * Operações implementadas:
 * - SwiGLU MLP (gate, up, down projections) - Forward/Backward
 * - CUDA Memory operations (malloc, memcpy, free)
 *
 * Autor: AI Assistant
 * Data: 2026-03-12
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * MACROS E CONSTANTES
 * ============================================================================ */

#ifdef _WIN32
    #define KERNELS_EXPORT __declspec(dllexport)
#else
    #define KERNELS_EXPORT __attribute__((visibility("default")))
#endif

/* ============================================================================
 * FUNÇÕES DEVICE AUXILIARES
 * ============================================================================ */

/**
 * SiLU activation function: SiLU(x) = x / (1 + exp(-x))
 * Numericamente estável para valores grandes
 */
__device__ __forceinline__ float silu(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return 0.0f;
    }
    return x / (1.0f + __expf(-x));
}

/**
 * Derivada do SiLU: d/dx SiLU(x) = SiLU(x) + x * sigmoid(x) * (1 - sigmoid(x))
 */
__device__ __forceinline__ float silu_derivative(float x) {
    if (x > 20.0f) {
        return 1.0f;
    }
    if (x < -20.0f) {
        return 0.0f;
    }
    float exp_neg_x = __expf(-x);
    float sigmoid = 1.0f / (1.0f + exp_neg_x);
    float silu_x = x * sigmoid;
    return silu_x + x * sigmoid * (1.0f - sigmoid);
}

/* ============================================================================
 * KERNEL: SWIGLU ACTIVATION
 * ============================================================================ */

/**
 * SwiGLU activation: out = SiLU(gate) * up
 */
__global__ void swiglu_activation_kernel(float* gate, float* up, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    if (gate == NULL || up == NULL || out == NULL) return;

    float g = gate[idx];
    float silu_g = silu(g);
    out[idx] = silu_g * up[idx];
}

/**
 * MatMul simples: C = A @ B
 * A: [M, K], B: [K, N], C: [M, N]
 */
__global__ void simple_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;
    if (M <= 0 || K <= 0 || N <= 0) return;
    if (A == NULL || B == NULL || C == NULL) return;

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

/* ============================================================================
 * KERNEL: SWIGLU MLP FORWARD (FUSED)
 * ============================================================================ */

/**
 * SwiGLU MLP Forward - Fused kernel
 * 
 * Computa: out = (SiLU(X @ W_gate) * (X @ W_up)) @ W_down
 * 
 * Estratégia:
 * - Cada thread block processa um token (posição no batch × seq_len)
 * - Threads dentro do block colaboram para computar projeções
 * - Shared memory para reutilização de dados
 * 
 * @param X Input tensor [batch * seq_len, hidden_size]
 * @param W_gate Gate weights [hidden_size, intermediate_size]
 * @param W_up Up weights [hidden_size, intermediate_size]
 * @param W_down Down weights [intermediate_size, hidden_size]
 * @param Out Output tensor [batch * seq_len, hidden_size]
 * @param num_tokens Número total de tokens (batch * seq_len)
 * @param hidden_size Dimensão de entrada/saída
 * @param intermediate_size Dimensão intermediária
 */
__global__ void swiglu_mlp_forward_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W_gate,
    const float* __restrict__ W_up,
    const float* __restrict__ W_down,
    float* __restrict__ Out,
    int num_tokens,
    int hidden_size,
    int intermediate_size
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;

    extern __shared__ float shared_mem[];
    float* shared_gate = shared_mem;
    float* shared_up = shared_mem + intermediate_size;

    const float* x_ptr = X + token_idx * hidden_size;
    float* out_ptr = Out + token_idx * hidden_size;

    int tid = threadIdx.x;
    int threads_per_block = blockDim.x;

    for (int i = tid; i < intermediate_size; i += threads_per_block) {
        float gate_val = 0.0f;
        float up_val = 0.0f;

        for (int k = 0; k < hidden_size; k++) {
            float x_k = x_ptr[k];
            gate_val += x_k * W_gate[k * intermediate_size + i];
            up_val += x_k * W_up[k * intermediate_size + i];
        }

        shared_gate[i] = gate_val;
        shared_up[i] = up_val;
    }

    __syncthreads();

    for (int i = tid; i < hidden_size; i += threads_per_block) {
        float out_val = 0.0f;

        for (int k = 0; k < intermediate_size; k++) {
            float activated = silu(shared_gate[k]) * shared_up[k];
            out_val += activated * W_down[k * hidden_size + i];
        }

        out_ptr[i] = out_val;
    }
}

/**
 * SwiGLU MLP Forward - Versão otimizada com tiling
 * 
 * Usa register blocking para reduzir register pressure e melhorar occupancy.
 * Ideal para sm_61 (Pascal) com 64KB registers por SM.
 */
__global__ void swiglu_mlp_forward_tiled_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W_gate,
    const float* __restrict__ W_up,
    const float* __restrict__ W_down,
    float* __restrict__ Out,
    int num_tokens,
    int hidden_size,
    int intermediate_size
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;

    const float* x_ptr = X + token_idx * hidden_size;
    float* out_ptr = Out + token_idx * hidden_size;

    int tid = threadIdx.x;
    int threads_per_block = blockDim.x;

    const int UNROLL_FACTOR = 4;
    float gate_regs[UNROLL_FACTOR];
    float up_regs[UNROLL_FACTOR];

    for (int i_base = tid * UNROLL_FACTOR; i_base < intermediate_size; i_base += threads_per_block * UNROLL_FACTOR) {
        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR && i_base + u < intermediate_size; u++) {
            gate_regs[u] = 0.0f;
            up_regs[u] = 0.0f;
        }

        for (int k = 0; k < hidden_size; k++) {
            float x_k = x_ptr[k];
            
            #pragma unroll
            for (int u = 0; u < UNROLL_FACTOR && i_base + u < intermediate_size; u++) {
                int i = i_base + u;
                gate_regs[u] += x_k * W_gate[k * intermediate_size + i];
                up_regs[u] += x_k * W_up[k * intermediate_size + i];
            }
        }

        extern __shared__ float shared_activated[];
        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR && i_base + u < intermediate_size; u++) {
            int i = i_base + u;
            float activated = silu(gate_regs[u]) * up_regs[u];
            shared_activated[i] = activated;
        }

        __syncthreads();
    }

    float out_regs[UNROLL_FACTOR];

    for (int i_base = tid * UNROLL_FACTOR; i_base < hidden_size; i_base += threads_per_block * UNROLL_FACTOR) {
        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR && i_base + u < hidden_size; u++) {
            out_regs[u] = 0.0f;
        }

        extern __shared__ float shared_activated[];

        for (int k = 0; k < intermediate_size; k++) {
            float activated = shared_activated[k];
            
            #pragma unroll
            for (int u = 0; u < UNROLL_FACTOR && i_base + u < hidden_size; u++) {
                int i = i_base + u;
                out_regs[u] += activated * W_down[k * hidden_size + i];
            }
        }

        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR && i_base + u < hidden_size; u++) {
            out_ptr[i_base + u] = out_regs[u];
        }
    }
}

/* ============================================================================
 * KERNEL: SWIGLU MLP BACKWARD
 * ============================================================================ */

/**
 * SwiGLU MLP Backward - Computa gradientes
 * 
 * Backward pass do SwiGLU MLP:
 * 1. d_activated = dOut @ W_down^T
 * 2. d_gate = d_activated * up * silu'(gate)
 * 3. d_up = d_activated * SiLU(gate)
 * 4. dX = d_gate @ W_gate^T + d_up @ W_up^T
 * 5. dW_gate = X^T @ d_gate
 * 6. dW_up = X^T @ d_up
 * 7. dW_down = activated^T @ dOut
 */
__global__ void swiglu_mlp_backward_kernel(
    const float* __restrict__ dOut,
    const float* __restrict__ X,
    const float* __restrict__ W_gate,
    const float* __restrict__ W_up,
    const float* __restrict__ W_down,
    float* __restrict__ dX,
    float* __restrict__ dW_gate,
    float* __restrict__ dW_up,
    float* __restrict__ dW_down,
    int num_tokens,
    int hidden_size,
    int intermediate_size
) {
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;

    const float* x_ptr = X + token_idx * hidden_size;
    const float* dout_ptr = dOut + token_idx * hidden_size;
    float* dx_ptr = dX + token_idx * hidden_size;

    int tid = threadIdx.x;
    int threads_per_block = blockDim.x;

    extern __shared__ float shared_mem[];
    float* shared_gate = shared_mem;
    float* shared_up = shared_mem + intermediate_size;
    float* shared_activated = shared_mem + 2 * intermediate_size;
    float* shared_d_activated = shared_mem + 3 * intermediate_size;

    for (int i = tid; i < intermediate_size; i += threads_per_block) {
        float gate_val = 0.0f;
        float up_val = 0.0f;

        for (int k = 0; k < hidden_size; k++) {
            float x_k = x_ptr[k];
            gate_val += x_k * W_gate[k * intermediate_size + i];
            up_val += x_k * W_up[k * intermediate_size + i];
        }

        shared_gate[i] = gate_val;
        shared_up[i] = up_val;
        shared_activated[i] = silu(gate_val) * up_val;
    }

    __syncthreads();

    for (int i = tid; i < intermediate_size; i += threads_per_block) {
        float d_act_val = 0.0f;

        for (int k = 0; k < hidden_size; k++) {
            d_act_val += dout_ptr[k] * W_down[i * hidden_size + k];
        }

        shared_d_activated[i] = d_act_val;
    }

    __syncthreads();

    float* shared_d_gate = shared_mem;
    float* shared_d_up = shared_mem + intermediate_size;

    for (int i = tid; i < intermediate_size; i += threads_per_block) {
        float g = shared_gate[i];
        float u = shared_up[i];
        float activated = shared_activated[i];
        float d_act = shared_d_activated[i];

        shared_d_up[i] = d_act * (activated / (u + 1e-8f));
        shared_d_gate[i] = d_act * u * silu_derivative(g);
    }

    __syncthreads();

    for (int i = tid; i < hidden_size; i += threads_per_block) {
        float dx_val = 0.0f;

        for (int k = 0; k < intermediate_size; k++) {
            dx_val += shared_d_gate[k] * W_gate[i * intermediate_size + k];
            dx_val += shared_d_up[k] * W_up[i * intermediate_size + k];
        }

        dx_ptr[i] = dx_val;
    }

    for (int i = tid; i < hidden_size; i += threads_per_block) {
        for (int j = 0; j < intermediate_size; j++) {
            float grad = x_ptr[i] * shared_d_gate[j];
            atomicAdd(&dW_gate[i * intermediate_size + j], grad);
            grad = x_ptr[i] * shared_d_up[j];
            atomicAdd(&dW_up[i * intermediate_size + j], grad);
        }
    }

    for (int i = tid; i < intermediate_size; i += threads_per_block) {
        for (int j = 0; j < hidden_size; j++) {
            float grad = shared_activated[i] * dout_ptr[j];
            atomicAdd(&dW_down[i * hidden_size + j], grad);
        }
    }
}

/* ============================================================================
 * WRAPPER PARA PIPELINE C++ - SWIGLU MLP FORWARD
 * ============================================================================ */

/**
 * SwiGLU MLP forward wrapper para pipeline C++.
 */
KERNELS_EXPORT void swiglu_mlp_forward(
    float* hidden,
    float* gate_w, float* up_w, float* down_w,
    int batch, int seq_len, int hidden_size, int intermediate_size
) {
    if (!hidden || !gate_w || !up_w || !down_w) {
        fprintf(stderr, "[CUDA MLP Forward] Invalid parameters - NULL pointers\n");
        return;
    }

    if (batch <= 0 || seq_len <= 0 || hidden_size <= 0 || intermediate_size <= 0) {
        fprintf(stderr, "[CUDA MLP Forward] Invalid dimensions\n");
        return;
    }

    int num_tokens = batch * seq_len;

    float *d_X, *d_W_gate, *d_W_up, *d_W_down, *d_Out;
    size_t hidden_bytes = num_tokens * hidden_size * sizeof(float);
    size_t gate_up_bytes = hidden_size * intermediate_size * sizeof(float);
    size_t down_bytes = intermediate_size * hidden_size * sizeof(float);

    cudaError_t err;

    err = cudaMalloc(&d_X, hidden_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Forward] Failed to allocate d_X: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_W_gate, gate_up_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_X);
        fprintf(stderr, "[CUDA MLP Forward] Failed to allocate d_W_gate: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_W_up, gate_up_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_X);
        cudaFree(d_W_gate);
        fprintf(stderr, "[CUDA MLP Forward] Failed to allocate d_W_up: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_W_down, down_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        fprintf(stderr, "[CUDA MLP Forward] Failed to allocate d_W_down: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_Out, hidden_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        fprintf(stderr, "[CUDA MLP Forward] Failed to allocate d_Out: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMemcpy(d_X, hidden, hidden_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Forward] Failed to copy X: %s\n", cudaGetErrorString(err));
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        cudaFree(d_Out);
        return;
    }

    err = cudaMemcpy(d_W_gate, gate_w, gate_up_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Forward] Failed to copy W_gate: %s\n", cudaGetErrorString(err));
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        cudaFree(d_Out);
        return;
    }

    err = cudaMemcpy(d_W_up, up_w, gate_up_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Forward] Failed to copy W_up: %s\n", cudaGetErrorString(err));
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        cudaFree(d_Out);
        return;
    }

    err = cudaMemcpy(d_W_down, down_w, down_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Forward] Failed to copy W_down: %s\n", cudaGetErrorString(err));
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        cudaFree(d_Out);
        return;
    }

    int threads_per_block = 256;
    int num_blocks = num_tokens;
    size_t shared_mem_size = (2 * intermediate_size + hidden_size) * sizeof(float);

    swiglu_mlp_forward_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
        d_X, d_W_gate, d_W_up, d_W_down, d_Out,
        num_tokens, hidden_size, intermediate_size
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Forward] Kernel launch failed: %s\n", cudaGetErrorString(err));
    }

    err = cudaMemcpy(hidden, d_Out, hidden_bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Forward] Failed to copy result: %s\n", cudaGetErrorString(err));
    }

    cudaFree(d_X);
    cudaFree(d_W_gate);
    cudaFree(d_W_up);
    cudaFree(d_W_down);
    cudaFree(d_Out);
}

/* ============================================================================
 * WRAPPER PARA PIPELINE C++ - SWIGLU MLP BACKWARD
 * ============================================================================ */

/**
 * SwiGLU MLP backward wrapper para pipeline C++.
 */
KERNELS_EXPORT void swiglu_mlp_backward(
    float* dOut,
    float* X,
    float* gate_w, float* up_w, float* down_w,
    float* dX,
    float* dW_gate, float* dW_up, float* dW_down,
    int batch, int seq_len, int hidden_size, int intermediate_size
) {
    if (!dOut || !X || !gate_w || !up_w || !down_w || !dX || !dW_gate || !dW_up || !dW_down) {
        fprintf(stderr, "[CUDA MLP Backward] Invalid parameters - NULL pointers\n");
        return;
    }

    if (batch <= 0 || seq_len <= 0 || hidden_size <= 0 || intermediate_size <= 0) {
        fprintf(stderr, "[CUDA MLP Backward] Invalid dimensions\n");
        return;
    }

    int num_tokens = batch * seq_len;

    float *d_dOut, *d_X, *d_W_gate, *d_W_up, *d_W_down;
    float *d_dX, *d_dW_gate, *d_dW_up, *d_dW_down;
    
    size_t hidden_bytes = num_tokens * hidden_size * sizeof(float);
    size_t gate_up_bytes = hidden_size * intermediate_size * sizeof(float);
    size_t down_bytes = intermediate_size * hidden_size * sizeof(float);

    cudaError_t err;

    err = cudaMalloc(&d_dOut, hidden_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_dOut: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_X, hidden_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_X: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_W_gate, gate_up_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        cudaFree(d_X);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_W_gate: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_W_up, gate_up_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        cudaFree(d_X);
        cudaFree(d_W_gate);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_W_up: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_W_down, down_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_W_down: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_dX, hidden_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_dX: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_dW_gate, gate_up_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        cudaFree(d_dX);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_dW_gate: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_dW_up, gate_up_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        cudaFree(d_dX);
        cudaFree(d_dW_gate);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_dW_up: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_dW_down, down_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_dOut);
        cudaFree(d_X);
        cudaFree(d_W_gate);
        cudaFree(d_W_up);
        cudaFree(d_W_down);
        cudaFree(d_dX);
        cudaFree(d_dW_gate);
        cudaFree(d_dW_up);
        fprintf(stderr, "[CUDA MLP Backward] Failed to allocate d_dW_down: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMemcpy(d_dOut, dOut, hidden_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy dOut: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemcpy(d_X, X, hidden_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy X: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemcpy(d_W_gate, gate_w, gate_up_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy W_gate: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemcpy(d_W_up, up_w, gate_up_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy W_up: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemcpy(d_W_down, down_w, down_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy W_down: %s\n", cudaGetErrorString(err));
    }

    err = cudaMemset(d_dX, 0, hidden_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to memset d_dX: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemset(d_dW_gate, 0, gate_up_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to memset d_dW_gate: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemset(d_dW_up, 0, gate_up_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to memset d_dW_up: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemset(d_dW_down, 0, down_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to memset d_dW_down: %s\n", cudaGetErrorString(err));
    }

    int threads_per_block = 256;
    int num_blocks = num_tokens;
    size_t shared_mem_size = (4 * intermediate_size + hidden_size) * sizeof(float);

    swiglu_mlp_backward_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
        d_dOut, d_X, d_W_gate, d_W_up, d_W_down,
        d_dX, d_dW_gate, d_dW_up, d_dW_down,
        num_tokens, hidden_size, intermediate_size
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Kernel launch failed: %s\n", cudaGetErrorString(err));
    }

    err = cudaMemcpy(dX, d_dX, hidden_bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy dX: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemcpy(dW_gate, d_dW_gate, gate_up_bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy dW_gate: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemcpy(dW_up, d_dW_up, gate_up_bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy dW_up: %s\n", cudaGetErrorString(err));
    }
    err = cudaMemcpy(dW_down, d_dW_down, down_bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA MLP Backward] Failed to copy dW_down: %s\n", cudaGetErrorString(err));
    }

    cudaFree(d_dOut);
    cudaFree(d_X);
    cudaFree(d_W_gate);
    cudaFree(d_W_up);
    cudaFree(d_W_down);
    cudaFree(d_dX);
    cudaFree(d_dW_gate);
    cudaFree(d_dW_up);
    cudaFree(d_dW_down);
}

/* ============================================================================
 * WRAPPER ADICIONAL - RMS NORM SIMPLIFICADO
 * ============================================================================ */

KERNELS_EXPORT void rms_norm_simple(float* output, float* weight, float* input, int size, float eps) {
    if (!input || !output || !weight || size <= 0) {
        fprintf(stderr, "[CUDA RMSNorm] Invalid parameters\n");
        return;
    }

    int threads = 256;
    if (size < 256) threads = size;
    if (threads < 32) threads = 32;
    if (threads > 256) threads = 256;

    float* d_rms;
    cudaMalloc(&d_rms, sizeof(float));

    fprintf(stderr, "[CUDA RMSNorm] Simple implementation - placeholder\n");

    cudaFree(d_rms);
}

#ifdef __cplusplus
}
#endif
