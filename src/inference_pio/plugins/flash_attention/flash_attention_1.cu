/**
 * Flash Attention Pascal Fallback
 * Implementacao otimizada para sm_61 (Pascal - GTX 10xx)
 *
 * OTIMIZACOES APLICADAS:
 * 1. #pragma unroll 1 em todos os loops (reduz register pressure)
 * 2. Block size: 256 -> 512 threads (maior occupancy)
 * 3. Register arrays limitados ao head_dim real
 *
 * Target: < 64 registers por thread, > 50% occupancy
 *
 * EXPORTS:
 * - flash_attention_v1_forward (assinatura completa com 10 parâmetros)
 * - flash_attention_v1_backward
 */

#pragma once
#include "flash_attention_common.h"
#include "flash_attention_arch.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// KERNELS COM EXPORTS EXPLICITOS PARA DLL
// ============================================================================

extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_pascal_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    float m_i = -1e20f;
    float d_i = 0.0f;

    float O_tile[128];

    #pragma unroll 1
    for (int d = 0; d < head_dim && d < 128; d++) O_tile[d] = 0.0f;

    #pragma unroll 1
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        if (causal && kv_idx > q_idx) continue;

        float score = 0.0f;
        #pragma unroll 1
        for (int d = 0; d < head_dim; d++) {
            score += Q[base_offset + q_idx * head_dim + d] * K[base_offset + kv_idx * head_dim + d];
        }
        score *= scale;

        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);

        #pragma unroll 1
        for (int d = 0; d < head_dim && d < 128; d++) O_tile[d] *= rescale;

        float exp_score = expf(score - m_new);

        #pragma unroll 1
        for (int d = 0; d < head_dim && d < 128; d++) {
            O_tile[d] += exp_score * V[base_offset + kv_idx * head_dim + d];
        }
        m_i = m_new;
        d_i = d_i * rescale + exp_score;
    }

    float inv_d = 1.0f / (d_i + 1e-6f);
    #pragma unroll 1
    for (int d = 0; d < head_dim && d < 128; d++) {
        O[base_offset + q_idx * head_dim + d] = O_tile[d] * inv_d;
    }
}

// Alias para o kernel V1
extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    float m_i = -1e20f;
    float d_i = 0.0f;

    float O_tile[128];

    #pragma unroll 1
    for (int d = 0; d < head_dim && d < 128; d++) O_tile[d] = 0.0f;

    #pragma unroll 1
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        if (causal && kv_idx > q_idx) continue;

        float score = 0.0f;
        #pragma unroll 1
        for (int d = 0; d < head_dim; d++) {
            score += Q[base_offset + q_idx * head_dim + d] * K[base_offset + kv_idx * head_dim + d];
        }
        score *= scale;

        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);

        #pragma unroll 1
        for (int d = 0; d < head_dim && d < 128; d++) O_tile[d] *= rescale;

        float exp_score = expf(score - m_new);

        #pragma unroll 1
        for (int d = 0; d < head_dim && d < 128; d++) {
            O_tile[d] += exp_score * V[base_offset + kv_idx * head_dim + d];
        }
        m_i = m_new;
        d_i = d_i * rescale + exp_score;
    }

    float inv_d = 1.0f / (d_i + 1e-6f);
    #pragma unroll 1
    for (int d = 0; d < head_dim && d < 128; d++) {
        O[base_offset + q_idx * head_dim + d] = O_tile[d] * inv_d;
    }
}

// ============================================================================
// FUNCOES HOST COM EXPORTS EXPLICITOS PARA DLL
// ============================================================================

/**
 * Flash Attention V1 Forward - Assinatura completa (10 parâmetros)
 * Esperado pelo teste: flash_attention_v1_forward
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v1_forward(
    const float* Q, const float* K, const float* V, float* O,
    float* L,  // NULL ou log-sum-exp para backward
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal,
    int sliding_window_size,   // Ignorado na V1
    int sparsity_pattern,      // Ignorado na V1
    cudaStream_t stream
) {
    if (!Q || !K || !V || !O) return -1;
    if (batch_size <= 0 || num_heads <= 0 || seq_len <= 0 || head_dim <= 0) return -1;

    float scale = 1.0f / sqrtf((float)head_dim);
    dim3 block(512);
    dim3 grid((seq_len + 511) / 512, num_heads, batch_size);

    flash_attention_v1_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
    );

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -1;
}

// Alias para flash_attention_v1_pascal_forward (compatibilidade)
extern "C" __host__ __declspec(dllexport) int flash_attention_v1_pascal_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    return flash_attention_v1_forward(Q, K, V, O, NULL,
                                      batch_size, num_heads, seq_len, head_dim,
                                      causal, 0, 0, stream);
}

extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_pascal_backward_kernel(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ O, const float* __restrict__ dO,
    float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * seq_len * head_dim;
    if (idx >= total) return;

    int tmp = idx;
    int d = tmp % head_dim; tmp /= head_dim;
    int q_idx = tmp % seq_len; tmp /= seq_len;
    int h = tmp % num_heads; tmp /= num_heads;
    int b = tmp;

    if (b != batch_idx || h != head_idx) return;

    int base = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    float dq = 0.0f, dk = 0.0f, dv = 0.0f;

    #pragma unroll 1
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        if (causal && kv_idx > q_idx) continue;

        float score = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < head_dim; i++) {
            score += Q[base + q_idx * head_dim + i] * K[base + kv_idx * head_dim + i];
        }
        score *= scale;

        float grad = dO[base + q_idx * head_dim + d];
        dq += grad * V[base + kv_idx * head_dim + d];
        dk += grad * Q[base + q_idx * head_dim + d];
        dv += grad;
    }

    dQ[idx] = dq * scale;
    dK[idx] = dk * scale;
    dV[idx] = dv;
}

// Alias para flash_attention_v1_backward_kernel
extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_backward_kernel(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ O, const float* __restrict__ dO,
    float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * seq_len * head_dim;
    if (idx >= total) return;

    int tmp = idx;
    int d = tmp % head_dim; tmp /= head_dim;
    int q_idx = tmp % seq_len; tmp /= seq_len;
    int h = tmp % num_heads; tmp /= num_heads;
    int b = tmp;

    if (b != batch_idx || h != head_idx) return;

    int base = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    float dq = 0.0f, dk = 0.0f, dv = 0.0f;

    #pragma unroll 1
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        if (causal && kv_idx > q_idx) continue;

        float score = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < head_dim; i++) {
            score += Q[base + q_idx * head_dim + i] * K[base + kv_idx * head_dim + i];
        }
        score *= scale;

        float grad = dO[base + q_idx * head_dim + d];
        dq += grad * V[base + kv_idx * head_dim + d];
        dk += grad * Q[base + q_idx * head_dim + d];
        dv += grad;
    }

    dQ[idx] = dq * scale;
    dK[idx] = dk * scale;
    dV[idx] = dv;
}

extern "C" __host__ __declspec(dllexport) int flash_attention_v1_pascal_backward(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    if (!Q||!K||!V||!O||!dO||!dQ||!dK||!dV) return -1;
    float scale = 1.0f / sqrtf((float)head_dim);
    dim3 block(512);
    dim3 grid(((batch_size*num_heads*seq_len*head_dim)+511)/512, num_heads, batch_size);
    flash_attention_v1_pascal_backward_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, O, dO, dQ, dK, dV,
        batch_size, num_heads, seq_len, head_dim, scale, causal
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// Alias para flash_attention_v1_backward
extern "C" __host__ __declspec(dllexport) int flash_attention_v1_backward(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    return flash_attention_v1_pascal_backward(Q, K, V, O, dO, dQ, dK, dV,
                                              batch_size, num_heads, seq_len, head_dim,
                                              causal, stream);
}

#ifdef __cplusplus
}
#endif
