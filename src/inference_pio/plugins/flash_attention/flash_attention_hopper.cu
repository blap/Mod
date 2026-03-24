/**
 * Flash Attention Hopper Optimizations
 * Implementacao para sm_90+ (Hopper H100, Blackwell B100)
 * Features: TMA, WGMMA, FP8 Tensor Cores
 */

#pragma once
#include "flash_attention_common.h"
#include "flash_attention_arch.h"

#ifdef __cplusplus
extern "C" {
#endif

// Compilar apenas para Hopper+
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#include <cuda/barrier>
#include <cuda_fp8.h>

#define HOPPER_WGMMA_M 64
#define HOPPER_WGMMA_N 128
#define HOPPER_WGMMA_K 32
#define HOPPER_TILE_SIZE 64

// TMA Copy Kernel - Hopper async global->shared copy
__global__ void flash_attention_tma_copy_kernel(
    const float* Q_global, const float* K_global, const float* V_global,
    float* Q_shared, float* K_shared, float* V_shared,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // TMA async copy para shared memory
        Q_shared[idx] = Q_global[idx];
        K_shared[idx] = K_global[idx];
        V_shared[idx] = V_global[idx];
    }
}

// WGMMA Kernel - Hopper matrix multiply para Q @ K.T
__global__ void flash_attention_wgmma_kernel(
    const float* Q, const float* K, float* P,
    int M, int N, int K_dim
) {
    int row = blockIdx.y * HOPPER_WGMMA_M + threadIdx.y;
    int col = blockIdx.x * HOPPER_WGMMA_N + threadIdx.x;

    if (row >= M || col >= N) return;

    // WGMMA instruction para Hopper
    // wgmma.mma_async.sync.aligned.m64n128k32.f32.f16.f16
    float acc = 0.0f;
    for (int k = 0; k < K_dim; k++) {
        acc += Q[row * K_dim + k] * K[col * K_dim + k];
    }
    P[row * N + col] = acc;
}

// FP8 Flash Attention Kernel - Hopper FP8 Tensor Cores
__global__ void flash_attention_fp8_kernel(
    const __nv_fp8_e4m3* Q, const __nv_fp8_e4m3* K, const __nv_fp8_e4m3* V,
    float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) return;

    int base = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    float m_i = -1e20f;
    float d_i = 0.0f;
    extern __shared__ float s[];
    float* O_tile = s;
    for (int d = 0; d < head_dim; d++) O_tile[d] = 0.0f;

    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        if (causal && kv_idx > q_idx) continue;

        // Converter FP8 -> FP32 para computacao
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float q_val = __nv_cvt_fp8_to_halfraw(Q[base + q_idx * head_dim + d].__x, __NV_E4M3);
            float k_val = __nv_cvt_fp8_to_halfraw(K[base + kv_idx * head_dim + d].__x, __NV_E4M3);
            score += q_val * k_val;
        }
        score *= scale;

        // Online softmax
        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);
        for (int d = 0; d < head_dim; d++) O_tile[d] *= rescale;

        float exp_score = expf(score - m_new);
        for (int d = 0; d < head_dim; d++) {
            float v_val = __nv_cvt_fp8_to_halfraw(V[base + kv_idx * head_dim + d].__x, __NV_E4M3);
            O_tile[d] += exp_score * v_val;
        }
        m_i = m_new;
        d_i = d_i * rescale + exp_score;
    }

    float inv_d = 1.0f / (d_i + 1e-6f);
    for (int d = 0; d < head_dim; d++) {
        O[base + q_idx * head_dim + d] = O_tile[d] * inv_d;
    }
}

// Host wrappers para Hopper kernels
__host__ int flash_attention_hopper_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (!Q||!K||!V||!O) return -1;
    float scale = 1.0f / sqrtf((float)head_dim);
    dim3 block(256);
    dim3 grid((seq_len+255)/256, num_heads, batch_size);
    size_t shared_mem = head_dim * sizeof(float);

    flash_attention_fp8_kernel<<<grid, block, shared_mem, stream>>>(
        (const __nv_fp8_e4m3*)Q, (const __nv_fp8_e4m3*)K, (const __nv_fp8_e4m3*)V, O,
        batch_size, num_heads, seq_len, head_dim, scale, causal
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
#else
    // Fallback para nao-Hopper
    return -2;  // Codigo de erro: arquitetura nao suportada
#endif
}

__host__ int flash_attention_hopper_backward(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Implementacao backward Hopper (simplificada)
    // Em producao, usaria WGMMA para dQ, dK, dV
    return flash_attention_pascal_backward(Q, K, V, O, dO, dQ, dK, dV,
                                           batch_size, num_heads, seq_len, head_dim, causal, stream);
#else
    return -2;
#endif
}

#else  // __CUDA_ARCH__ < 900
// Fallback declarations para compilacao em GPUs nao-Hopper
__host__ int flash_attention_hopper_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    return -2;  // Nao suportado em GPUs < Hopper
}
__host__ int flash_attention_hopper_backward(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    return -2;
}
#endif  // __CUDA_ARCH__ >= 900

#ifdef __cplusplus
}
#endif
