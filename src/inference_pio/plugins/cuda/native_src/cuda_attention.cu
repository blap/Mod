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
#include "../../common/tensor.h"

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

// Logging macro - replaced undefined log_error_cuda/log_error_cpu with fprintf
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

    // Offset base para este (batch, head)
    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Carregar query vector
    float q_vec[64];  // Max head_dim suportado
    for (int d = d_idx; d < head_dim; d += blockDim.x) {
        q_vec[d] = Q[base_offset + q_idx * head_dim + d];
    }
    __syncthreads();

    // Calculates attention scores e acumular output
    float m_i = ATTN_NEG_INF;  // Max score
    float d_i = 0.0f;          // Sum of exp scores
    float o_vec[64] = {0.0f};  // Output accumulator

    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
        // Máscara causal
        if (causal && q_idx < k_idx) {
            continue;
        }

        // Calculates dot product Q @ K
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * K[base_offset + k_idx * head_dim + d];
        }
        score *= scale;

        // Online softmax
        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);

        // Rescale output accumulator
        for (int d = d_idx; d < head_dim; d += blockDim.x) {
            o_vec[d] *= rescale;
        }

        // Addsr weighted value
        float exp_score = expf(score - m_new);
        for (int d = d_idx; d < head_dim; d += blockDim.x) {
            o_vec[d] += exp_score * V[base_offset + k_idx * head_dim + d];
        }

        m_i = m_new;
        d_i = d_i * rescale + exp_score;
    }

    // Normalizar e writesr output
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

    // Offset para Q (sempre por head)
    int q_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Offset para K, V (pode ser broadcast)
    int kv_offset;
    if (broadcast_KV) {
        // K, V têm shape [batch, 1, seq_len, head_dim]
        kv_offset = batch_idx * seq_len * head_dim;
    } else {
        // K, V têm shape [batch, num_heads, seq_len, head_dim]
        kv_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    }

    // Carregar query vector
    float q_vec[64];
    for (int d = d_idx; d < head_dim; d += blockDim.x) {
        q_vec[d] = Q[q_offset + q_idx * head_dim + d];
    }
    __syncthreads();

    // Calculates attention
    float m_i = ATTN_NEG_INF;
    float d_i = 0.0f;
    float o_vec[64] = {0.0f};

    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
        if (causal && q_idx < k_idx) {
            continue;
        }

        // Calculates dot product
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_vec[d] * K[kv_offset + k_idx * head_dim + d];
        }
        score *= scale;

        // Online softmax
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

    // Normalizar e writesr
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

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int q_start = tile_idx * ATTN_TILE_SIZE;

    // Shared memory para tiles
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + ATTN_TILE_SIZE * head_dim;
    float* V_tile = K_tile + ATTN_TILE_SIZE * head_dim;
    float* O_tile = V_tile + ATTN_TILE_SIZE * head_dim;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Initializesr estatísticas
    float m_i = ATTN_NEG_INF;
    float d_i = 0.0f;

    // Initializesr output tile
    for (int d = ty; d < head_dim; d += ATTN_TILE_SIZE) {
        if (q_start + ty < seq_len) {
            O_tile[ty * head_dim + d] = 0.0f;
        }
    }
    __syncthreads();

    int num_kv_tiles = (seq_len + ATTN_TILE_SIZE - 1) / ATTN_TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * ATTN_TILE_SIZE;

        // Carregar Q tile
        if (q_start + ty < seq_len && tx < head_dim) {
            Q_tile[ty * head_dim + tx] = Q[base_offset + (q_start + ty) * head_dim + tx];
        }

        // Carregar K tile
        if (kv_start + ty < seq_len && tx < head_dim) {
            K_tile[ty * head_dim + tx] = K[base_offset + (kv_start + ty) * head_dim + tx];
        }

        // Carregar V tile
        if (kv_start + ty < seq_len && tx < head_dim) {
            V_tile[ty * head_dim + tx] = V[base_offset + (kv_start + ty) * head_dim + tx];
        }

        __syncthreads();

        // Calculates attention
        if (q_start + ty < seq_len) {
            int q_idx = q_start + ty;

            for (int k_idx_local = tx; k_idx_local < ATTN_TILE_SIZE && kv_start + k_idx_local < seq_len;
                 k_idx_local += ATTN_TILE_SIZE) {
                int k_idx = kv_start + k_idx_local;

                // Máscara causal
                if (causal && q_idx < k_idx) {
                    continue;
                }

                // Calculates score
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q_tile[ty * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                }
                score *= scale;

                // Online softmax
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

    // Normalizar e writesr output
    if (q_start + ty < seq_len) {
        float inv_d = 1.0f / (d_i + ATTN_EPSILON);
        for (int d = tx; d < head_dim; d += ATTN_TILE_SIZE) {
            output[base_offset + (q_start + ty) * head_dim + d] = O_tile[ty * head_dim + d] * inv_d;
        }
    }
}

/* ============================================================================
 * WRAPPERS DE EXPORTAÇÃO
 * ============================================================================ */

/**
 * Scaled Dot-Product Attention wrapper.
 */
ATTN_EXPORT void tensor_scaled_dot_product_attention(
    Tensor* q,
    Tensor* k,
    Tensor* v,
    Tensor* out,
    float scale
) {
    if (out->device_id < 0) {
        log_error_cpu(__FILE__, __LINE__, __func__,
                     "Output tensor must be on CUDA device",
                     -1, LOG_LEVEL_ERROR);
        return;
    }

    // Validates ponteiros
    if (q == NULL || k == NULL || v == NULL || out == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_scaled_dot_product_attention: NULL tensor pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    if (q->data == NULL || k->data == NULL || v->data == NULL || out->data == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_scaled_dot_product_attention: NULL data pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    // Extrair dimensões
    // Assumindo shape [batch, num_heads, seq_len, head_dim]
    int head_dim = q->shape[q->ndim - 1];
    int seq_len = q->shape[q->ndim - 2];
    int num_heads = q->shape[q->ndim - 3];
    int batch_size = q->size / (num_heads * seq_len * head_dim);

    // Calculates scale se não fornecido
    if (scale <= 0.0f) {
        scale = 1.0f / sqrtf((float)head_dim);
    }

    // Configures kernel
    dim3 threads(head_dim, 16);
    if (threads.x > 64) threads.x = 64;
    if (threads.x < 32) threads.x = 32;

    dim3 blocks((seq_len + 15) / 16, num_heads, batch_size);

    // Lançar kernel
    scaled_dot_product_attention_kernel<<<blocks, threads>>>(
        q->data, k->data, v->data, out->data,
        batch_size, num_heads, seq_len, head_dim, scale, false
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_scaled_dot_product_attention kernel launch failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_scaled_dot_product_attention kernel execution failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }
}

/**
 * Multi-Head Attention wrapper com suporte a causal mask.
 */
ATTN_EXPORT void tensor_multi_head_attention(
    Tensor* q,
    Tensor* k,
    Tensor* v,
    Tensor* out,
    float scale,
    bool causal,
    bool broadcast_kv
) {
    if (out->device_id < 0) {
        log_error_cpu(__FILE__, __LINE__, __func__,
                     "Output tensor must be on CUDA device",
                     -1, LOG_LEVEL_ERROR);
        return;
    }

    // Validates ponteiros
    if (q == NULL || k == NULL || v == NULL || out == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_multi_head_attention: NULL tensor pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    if (q->data == NULL || k->data == NULL || v->data == NULL || out->data == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_multi_head_attention: NULL data pointer",
                      cudaErrorInvalidDevicePointer, LOG_LEVEL_ERROR);
        return;
    }

    // Extrair dimensões
    int head_dim = q->shape[q->ndim - 1];
    int seq_len = q->shape[q->ndim - 2];
    int num_heads = q->shape[q->ndim - 3];
    int batch_size = q->size / (num_heads * seq_len * head_dim);

    // Calculates scale se não fornecido
    if (scale <= 0.0f) {
        scale = 1.0f / sqrtf((float)head_dim);
    }

    // Configures kernel
    dim3 threads(head_dim, 16);
    if (threads.x > 64) threads.x = 64;
    if (threads.x < 32) threads.x = 32;

    dim3 blocks((seq_len + 15) / 16, num_heads, batch_size);

    // Lançar kernel
    multi_head_attention_kernel<<<blocks, threads>>>(
        q->data, k->data, v->data, out->data,
        batch_size, num_heads, seq_len, head_dim, scale, causal, broadcast_kv
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_multi_head_attention kernel launch failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "tensor_multi_head_attention kernel execution failed", err,
                      LOG_LEVEL_ERROR);
        return;
    }
}

/* ============================================================================
 * FUNÇÕES DE BAIXO NÍVEL (C API)
 * ============================================================================ */

/**
 * Attention C API de baixo nível.
 */
ATTN_EXPORT int cuda_attention_forward(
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
    cudaStream_t stream
) {
    if (Q == NULL || K == NULL || V == NULL || output == NULL) {
        return -1;
    }

    if (batch_size <= 0 || num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return -1;
    }

    // Calculates scale se não fornecido
    if (scale <= 0.0f) {
        scale = 1.0f / sqrtf((float)head_dim);
    }

    // Configures kernel
    dim3 threads(head_dim, 16);
    if (threads.x > 64) threads.x = 64;
    if (threads.x < 32) threads.x = 32;

    dim3 blocks((seq_len + 15) / 16, num_heads, batch_size);

    // Lançar kernel
    scaled_dot_product_attention_kernel<<<blocks, threads, 0, stream>>>(
        Q, K, V, output,
        batch_size, num_heads, seq_len, head_dim, scale, causal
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
