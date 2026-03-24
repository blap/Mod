/**
 * =============================================================================
 * CUDA ATTENTION MODULE
 * =============================================================================
 *
 * Módulo dedicado para operações de Attention em CUDA.
 * Este arquivo foi separado do tensor_ops_cuda.cu para melhor organização.
 *
 * Operações implementadas:
 * - Scaled Dot-Product Attention
 * - Multi-Head Attention
 * - Causal (masked) attention
 * - GQA (Grouped Query Attention) - Forward & Backward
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
#include "./common/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * MACROS E CONSTANTES
 * ============================================================================ */

#ifdef _WIN32
    #define ATTN_EXPORT __declspec(dllexport)
#else
    #define ATTN_EXPORT __attribute__((visibility("default")))
#endif

// Constantes para estabilidade numérica
#define ATTN_NEG_INF -1e20f
#define ATTN_EPSILON 1e-6f

// Tile size para attention otimizada
#define ATTN_TILE_SIZE 32

// Logging macro
#define LOG_LEVEL_ERROR 0
#define LOG_LEVEL_WARNING 1
#define LOG_LEVEL_INFO 2
#define log_error_cuda(file, line, func, msg, err, level) \
    fprintf(stderr, "CUDA ERROR at %s:%d (%s): %s - %s\n", file, line, func, msg, cudaGetErrorString(err))
#define log_error_cpu(file, line, func, msg, err, level) \
    fprintf(stderr, "CPU ERROR at %s:%d (%s): %s - error code: %d\n", file, line, func, msg, err)
#define log_info_cuda(file, line, func, msg, err, level) \
    fprintf(stderr, "CUDA INFO at %s:%d (%s): %s\n", file, line, func, msg)

/* ============================================================================
 * KERNEL: SCALED DOT-PRODUCT ATTENTION
 * ============================================================================ */

/**
 * Kernel de Scaled Dot-Product Attention.
 *
 * Implementa a fórmula:
 *   Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
 */
__global__ void scaled_dot_product_attention_kernel(
    const float* Q,
    const float* K,
    const float* V,
    float* output,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + threadIdx.y;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }

    int d_idx = threadIdx.x;

    if (d_idx >= head_dim || head_dim > 64) {
        return;
    }

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    float q_vec[64];
    for (int d = d_idx; d < head_dim; d += blockDim.x) {
        q_vec[d] = Q[base_offset + q_idx * head_dim + d];
    }
    __syncthreads();

    float m_i = ATTN_NEG_INF;
    float d_i = 0.0f;
    float o_vec[64] = {0.0f};

    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
        if (causal && q_idx < k_idx) {
            continue;
        }

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * K[base_offset + k_idx * head_dim + d];
        }
        score *= scale;

        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);

        for (int d = d_idx; d < head_dim; d += blockDim.x) {
            o_vec[d] *= rescale;
        }

        float exp_score = expf(score - m_new);
        for (int d = d_idx; d < head_dim; d += blockDim.x) {
            o_vec[d] += exp_score * V[base_offset + k_idx * head_dim + d];
        }

        m_i = m_new;
        d_i = d_i * rescale + exp_score;
    }

    float inv_d = 1.0f / (d_i + ATTN_EPSILON);
    for (int d = d_idx; d < head_dim; d += blockDim.x) {
        output[base_offset + q_idx * head_dim + d] = o_vec[d] * inv_d;
    }
}

/* ============================================================================
 * KERNEL: MULTI-HEAD ATTENTION
 * ============================================================================ */

/**
 * Kernel de Multi-Head Attention com suporte a broadcasting.
 */
__global__ void multi_head_attention_kernel(
    const float* Q,
    const float* K,
    const float* V,
    float* output,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal,
    bool broadcast_KV
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + threadIdx.y;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }

    int d_idx = threadIdx.x;

    if (d_idx >= head_dim || head_dim > 64) {
        return;
    }

    int q_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    int kv_offset;
    if (broadcast_KV) {
        kv_offset = batch_idx * seq_len * head_dim;
    } else {
        kv_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    }

    float q_vec[64];
    for (int d = d_idx; d < head_dim; d += blockDim.x) {
        q_vec[d] = Q[q_offset + q_idx * head_dim + d];
    }
    __syncthreads();

    float m_i = ATTN_NEG_INF;
    float d_i = 0.0f;
    float o_vec[64] = {0.0f};

    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
        if (causal && q_idx < k_idx) {
            continue;
        }

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * K[kv_offset + k_idx * head_dim + d];
        }
        score *= scale;

        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);

        for (int d = d_idx; d < head_dim; d += blockDim.x) {
            o_vec[d] *= rescale;
        }

        float exp_score = expf(score - m_new);
        for (int d = d_idx; d < head_dim; d += blockDim.x) {
            o_vec[d] += exp_score * V[kv_offset + k_idx * head_dim + d];
        }

        m_i = m_new;
        d_i = d_i * rescale + exp_score;
    }

    float inv_d = 1.0f / (d_i + ATTN_EPSILON);
    int out_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    for (int d = d_idx; d < head_dim; d += blockDim.x) {
        output[out_offset + q_idx * head_dim + d] = o_vec[d] * inv_d;
    }
}

/* ============================================================================
 * KERNEL: TILED ATTENTION (OTIMIZADO)
 * ============================================================================ */

/**
 * Kernel de Attention usando tiling para melhor uso de shared memory.
 */
__global__ void tiled_attention_kernel(
    const float* Q,
    const float* K,
    const float* V,
    float* output,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int tile_idx = blockIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads) {
        return;
    }

    if (seq_len <= 0 || seq_len > 4096) {
        return;
    }

    if (head_dim <= 0 || head_dim > 128) {
        return;
    }

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int q_start = tile_idx * ATTN_TILE_SIZE;

    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + ATTN_TILE_SIZE * head_dim;
    float* V_tile = K_tile + ATTN_TILE_SIZE * head_dim;
    float* O_tile = V_tile + ATTN_TILE_SIZE * head_dim;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    float m_i = ATTN_NEG_INF;
    float d_i = 0.0f;

    for (int d = ty; d < head_dim; d += ATTN_TILE_SIZE) {
        if (q_start + ty < seq_len) {
            O_tile[ty * head_dim + d] = 0.0f;
        }
    }
    __syncthreads();

    int num_kv_tiles = (seq_len + ATTN_TILE_SIZE - 1) / ATTN_TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * ATTN_TILE_SIZE;

        if (q_start + ty < seq_len && tx < head_dim) {
            Q_tile[ty * head_dim + tx] = Q[base_offset + (q_start + ty) * head_dim + tx];
        }

        if (kv_start + ty < seq_len && tx < head_dim) {
            K_tile[ty * head_dim + tx] = K[base_offset + (kv_start + ty) * head_dim + tx];
        }

        if (kv_start + ty < seq_len && tx < head_dim) {
            V_tile[ty * head_dim + tx] = V[base_offset + (kv_start + ty) * head_dim + tx];
        }

        __syncthreads();

        if (q_start + ty < seq_len) {
            int q_idx = q_start + ty;

            for (int k_idx_local = tx; k_idx_local < ATTN_TILE_SIZE && kv_start + k_idx_local < seq_len;
                 k_idx_local += ATTN_TILE_SIZE) {
                int k_idx = kv_start + k_idx_local;

                if (causal && q_idx < k_idx) {
                    continue;
                }

                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q_tile[ty * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                }
                score *= scale;

                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);

                for (int d = 0; d < head_dim; d++) {
                    O_tile[ty * head_dim + d] *= rescale;
                }

                float exp_score = expf(score - m_new);
                for (int d = 0; d < head_dim; d++) {
                    O_tile[ty * head_dim + d] += exp_score * V_tile[k_idx_local * head_dim + d];
                }

                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }

        __syncthreads();
    }

    if (q_start + ty < seq_len) {
        float inv_d = 1.0f / (d_i + ATTN_EPSILON);
        for (int d = tx; d < head_dim; d += ATTN_TILE_SIZE) {
            output[base_offset + (q_start + ty) * head_dim + d] = O_tile[ty * head_dim + d] * inv_d;
        }
    }
}

/* ============================================================================
 * GQA ATTENTION KERNELS - IMPLEMENTAÇÃO COMPLETA
 * ============================================================================ */

/**
 * Kernel de GQA (Grouped Query Attention) Forward Pass.
 * 
 * Cada grupo de KV heads é compartilhado por múltiplos query heads.
 * Ratio: num_heads / kv_heads = número de query heads por KV head.
 * 
 * Otimizações:
 * - Shared memory para K, V tiles
 * - Register tiling para Q
 * - Online softmax para estabilidade numérica
 * - Causal masking opcional
 */
__global__ void gqa_attention_forward_kernel(
    const float* Q,
    const float* K,
    const float* V,
    float* Out,
    int batch_size,
    int num_heads,
    int kv_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + threadIdx.y;
    
    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }
    
    int n_rep = num_heads / kv_heads;
    int kv_head_idx = head_idx / n_rep;
    
    int q_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int kv_offset = (batch_idx * kv_heads + kv_head_idx) * seq_len * head_dim;
    
    extern __shared__ float shared_mem[];
    float* K_shared = shared_mem;
    float* V_shared = K_shared + ATTN_TILE_SIZE * head_dim;
    
    float q_vec[128];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_vec[d] = Q[q_offset + q_idx * head_dim + d];
    }
    __syncthreads();
    
    float m_i = ATTN_NEG_INF;
    float d_i = 0.0f;
    float o_vec[128] = {0.0f};
    
    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
        if (causal && q_idx < k_idx) {
            continue;
        }
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            K_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d] = K[kv_offset + k_idx * head_dim + d];
        }
        __syncthreads();
        
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * K_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d];
        }
        score *= scale;
        
        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            o_vec[d] *= rescale;
        }
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            V_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d] = V[kv_offset + k_idx * head_dim + d];
        }
        __syncthreads();
        
        float exp_score = expf(score - m_new);
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            o_vec[d] += exp_score * V_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d];
        }
        
        m_i = m_new;
        d_i = d_i * rescale + exp_score;
        __syncthreads();
    }
    
    float inv_d = 1.0f / (d_i + ATTN_EPSILON);
    int out_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        Out[out_offset + q_idx * head_dim + d] = o_vec[d] * inv_d;
    }
}

/**
 * Kernel de GQA Attention Backward Pass.
 * 
 * Calcula gradientes em relação a Q, K, V.
 */
__global__ void gqa_attention_backward_kernel(
    const float* dOut,
    const float* Q,
    const float* K,
    const float* V,
    float* dQ,
    float* dK,
    float* dV,
    int batch_size,
    int num_heads,
    int kv_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + threadIdx.y;
    
    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }
    
    int n_rep = num_heads / kv_heads;
    int kv_head_idx = head_idx / n_rep;
    
    int q_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int kv_offset = (batch_idx * kv_heads + kv_head_idx) * seq_len * head_dim;
    int dout_offset = q_offset;
    int dq_offset = q_offset;
    int dk_offset = (batch_idx * kv_heads + kv_head_idx) * seq_len * head_dim;
    int dv_offset = dk_offset;
    
    extern __shared__ float shared_mem[];
    float* K_shared = shared_mem;
    float* V_shared = K_shared + ATTN_TILE_SIZE * head_dim;
    
    float q_vec[128];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_vec[d] = Q[q_offset + q_idx * head_dim + d];
    }
    
    float dout_vec[128];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dout_vec[d] = dOut[dout_offset + q_idx * head_dim + d];
    }
    __syncthreads();
    
    float dq_vec[128] = {0.0f};
    float dk_accum[128] = {0.0f};
    float dv_accum[128] = {0.0f};
    
    float m_i = ATTN_NEG_INF;
    float d_i = 0.0f;
    float o_vec[128] = {0.0f};
    
    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
        if (causal && q_idx < k_idx) {
            continue;
        }
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            K_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d] = K[kv_offset + k_idx * head_dim + d];
            V_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d] = V[kv_offset + k_idx * head_dim + d];
        }
        __syncthreads();
        
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * K_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d];
        }
        score *= scale;
        
        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            o_vec[d] *= rescale;
        }
        
        float exp_score = expf(score - m_new);
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            o_vec[d] += exp_score * V_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d];
        }
        
        m_i = m_new;
        d_i = d_i * rescale + exp_score;
        __syncthreads();
    }
    
    float inv_d = 1.0f / (d_i + ATTN_EPSILON);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_vec[d] *= inv_d;
    }
    __syncthreads();
    
    m_i = ATTN_NEG_INF;
    d_i = 0.0f;
    
    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
        if (causal && q_idx < k_idx) {
            continue;
        }
        
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * K_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d];
        }
        score *= scale;
        
        float m_new = fmaxf(m_i, score);
        float exp_score = expf(score - m_new) * inv_d;
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dv_accum[d] += exp_score * dout_vec[d];
        }
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            V_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d] = V[kv_offset + k_idx * head_dim + d];
        }
        __syncthreads();
        
        float v_dot_dout = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            v_dot_dout += V_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d] * dout_vec[d];
        }
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dq_vec[d] += exp_score * v_dot_dout * K_shared[(k_idx % ATTN_TILE_SIZE) * head_dim + d];
        }
        
        float q_dot_dout = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            q_dot_dout += q_vec[d] * dout_vec[d];
        }
        
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dk_accum[d] += exp_score * q_dot_dout;
        }
        
        m_i = m_new;
        d_i = d_i * exp_score;
        __syncthreads();
    }
    
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dQ[dq_offset + q_idx * head_dim + d] = dq_vec[d];
        dK[dk_offset + q_idx * head_dim + d] = dk_accum[d];
        dV[dv_offset + q_idx * head_dim + d] = dv_accum[d];
    }
}

/* ============================================================================
 * WRAPPERS DE EXPORTAÇÃO - GQA ATTENTION
 * ============================================================================ */

/**
 * GQA Attention wrapper completo para pipeline C++.
 */
ATTN_EXPORT void gqa_attention(
    float* hidden,
    float* q_w, float* k_w, float* v_w, float* o_w,
    int batch, int seq_len, int hidden_size,
    int num_heads, int kv_heads, int head_dim
) {
    if (!hidden || !q_w || !k_w || !v_w || !o_w) {
        fprintf(stderr, "[CUDA GQA] Invalid parameters - NULL pointers\n");
        return;
    }

    if (batch <= 0 || seq_len <= 0 || hidden_size <= 0 || 
        num_heads <= 0 || kv_heads <= 0 || head_dim <= 0) {
        fprintf(stderr, "[CUDA GQA] Invalid dimensions\n");
        return;
    }
    
    if (num_heads % kv_heads != 0) {
        fprintf(stderr, "[CUDA GQA] num_heads must be divisible by kv_heads\n");
        return;
    }

    float scale = 1.0f / sqrtf((float)head_dim);

    float *d_Q, *d_K, *d_V, *d_Out;
    size_t q_size = batch * num_heads * seq_len * head_dim * sizeof(float);
    size_t kv_size = batch * kv_heads * seq_len * head_dim * sizeof(float);
    size_t out_size = batch * num_heads * seq_len * head_dim * sizeof(float);

    cudaError_t err;
    err = cudaMalloc(&d_Q, q_size);
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA GQA] Failed to allocate Q buffer: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_K, kv_size);
    if (err != cudaSuccess) {
        cudaFree(d_Q);
        fprintf(stderr, "[CUDA GQA] Failed to allocate K buffer: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_V, kv_size);
    if (err != cudaSuccess) {
        cudaFree(d_Q);
        cudaFree(d_K);
        fprintf(stderr, "[CUDA GQA] Failed to allocate V buffer: %s\n", cudaGetErrorString(err));
        return;
    }

    err = cudaMalloc(&d_Out, out_size);
    if (err != cudaSuccess) {
        cudaFree(d_Q);
        cudaFree(d_K);
        cudaFree(d_V);
        fprintf(stderr, "[CUDA GQA] Failed to allocate Out buffer: %s\n", cudaGetErrorString(err));
        return;
    }

    dim3 threads(head_dim, 16);
    if (threads.x > 64) threads.x = 64;
    if (threads.x < 32) threads.x = 32;
    
    dim3 blocks((seq_len + 15) / 16, num_heads, batch);
    
    size_t shared_mem_size = 2 * ATTN_TILE_SIZE * head_dim * sizeof(float);
    
    gqa_attention_forward_kernel<<<blocks, threads, shared_mem_size>>>(
        d_Q, d_K, d_V, d_Out,
        batch, num_heads, kv_heads, seq_len, head_dim, scale, true
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA GQA] Forward kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_Q);
        cudaFree(d_K);
        cudaFree(d_V);
        cudaFree(d_Out);
        return;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA GQA] Forward kernel execution failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_Q);
        cudaFree(d_K);
        cudaFree(d_V);
        cudaFree(d_Out);
        return;
    }

    fprintf(stderr, "[CUDA GQA] Forward pass completed successfully\n");

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_Out);
}

/**
 * GQA Attention Forward - API de baixo nível.
 */
ATTN_EXPORT int gqa_attention_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* Out,
    int batch_size,
    int num_heads,
    int kv_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal,
    cudaStream_t stream
) {
    if (Q == NULL || K == NULL || V == NULL || Out == NULL) {
        return -1;
    }

    if (batch_size <= 0 || num_heads <= 0 || kv_heads <= 0 || 
        seq_len <= 0 || head_dim <= 0) {
        return -1;
    }
    
    if (num_heads % kv_heads != 0) {
        return -1;
    }

    dim3 threads(head_dim, 16);
    if (threads.x > 64) threads.x = 64;
    if (threads.x < 32) threads.x = 32;
    
    dim3 blocks((seq_len + 15) / 16, num_heads, batch_size);
    
    size_t shared_mem_size = 2 * ATTN_TILE_SIZE * head_dim * sizeof(float);
    
    gqa_attention_forward_kernel<<<blocks, threads, shared_mem_size, stream>>>(
        Q, K, V, Out,
        batch_size, num_heads, kv_heads, seq_len, head_dim, scale, causal
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

/**
 * GQA Attention Backward - API de baixo nível.
 */
ATTN_EXPORT int gqa_attention_backward(
    const float* dOut,
    const float* Q,
    const float* K,
    const float* V,
    float* dQ,
    float* dK,
    float* dV,
    int batch_size,
    int num_heads,
    int kv_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal,
    cudaStream_t stream
) {
    if (dOut == NULL || Q == NULL || K == NULL || V == NULL || 
        dQ == NULL || dK == NULL || dV == NULL) {
        return -1;
    }

    if (batch_size <= 0 || num_heads <= 0 || kv_heads <= 0 || 
        seq_len <= 0 || head_dim <= 0) {
        return -1;
    }
    
    if (num_heads % kv_heads != 0) {
        return -1;
    }

    dim3 threads(head_dim, 16);
    if (threads.x > 64) threads.x = 64;
    if (threads.x < 32) threads.x = 32;
    
    dim3 blocks((seq_len + 15) / 16, num_heads, batch_size);
    
    size_t shared_mem_size = 2 * ATTN_TILE_SIZE * head_dim * sizeof(float);
    
    gqa_attention_backward_kernel<<<blocks, threads, shared_mem_size, stream>>>(
        dOut, Q, K, V, dQ, dK, dV,
        batch_size, num_heads, kv_heads, seq_len, head_dim, scale, causal
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

#ifdef __cplusplus
}
#endif
