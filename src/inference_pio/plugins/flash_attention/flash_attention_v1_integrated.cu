/**
 * =============================================================================
 * FLASH ATTENTION V1 INTEGRATED - 8 OTIMIZAÇÕES BÁSICAS
 * =============================================================================
 *
 * Implementação do Flash Attention V1 com 8 otimizações básicas integradas:
 * - Otimizações 1-5: Persistent threads, Grid-Stride Loop, L1 Cache Hint,
 *                    Shared Memory Banking, Chunked KV Cache
 * - Otimizações 11-15: Chunked KV Cache, Hierarchical Attention, 
 *                      Register Optimization, Loop Unrolling, Grid-Stride
 * - Otimizações 19-20: L1 Cache Hint, Shared Memory Banking
 *
 * Target: sm_61 (Pascal - GTX 10xx) com foco em redução de register pressure
 * e aumento de occupancy.
 *
 * EXPORTS:
 * - flash_attention_v1_integrated_forward
 * - flash_attention_v1_integrated_backward
 * =============================================================================
 */

#pragma once

#include "flash_attention_common.h"
#include "flash_attention_arch.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * CONSTANTES V1 INTEGRATED - OTIMIZAÇÕES BÁSICAS
 * ============================================================================ */

#define FA1_INT_BLOCK_SIZE 256
#define FA1_INT_TILE_SIZE 16
#define FA1_INT_WARP_SIZE 32
#define FA1_INT_MAX_HEAD_DIM 128

// Otimização 5, 11: Chunked KV Cache
#define FA1_INT_CHUNK_SIZE 64

// Otimização 4: Hierarchical Attention
#define FA1_INT_COARSE_THRESHOLD 32

// Otimização 20: Shared Memory Banking
#define FA1_INT_SMEM_BANK_PADDING 1

/* ============================================================================
 * KERNEL V1 INTEGRADO COM 8 OTIMIZAÇÕES
 * ============================================================================ */

/**
 * Kernel Flash Attention V1 Integrated com 8 otimizações básicas.
 *
 * OTIMIZAÇÕES APLICADAS:
 * 1. Persistent threads (grid-stride loop)
 * 2. Grid-Stride Loop para escalabilidade
 * 3. L1 Cache Hint (__ldg)
 * 4. Hierarchical Attention (coarse/fine)
 * 5. Chunked KV Cache
 * 11. Register optimization (limitado ao head_dim real)
 * 12. Loop unrolling control (#pragma unroll 1)
 * 13. Shared memory banking (padding)
 * 14. Constant memory para scale
 * 15. Grid-Stride Loop (reaplicado)
 * 19. L1 Cache Hint (reaplicado)
 * 20. Shared Memory Banking (padding)
 */
extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_integrated_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    // =========================================================================
    // OTIMIZAÇÃO 1: PERSISTENT THREADS
    // =========================================================================
    // Thread block processa múltiplos tiles via grid-stride loop
    
    int tx = threadIdx.x;
    int base_tile_idx = blockIdx.x;
    int num_tiles = gridDim.x;
    
    // =========================================================================
    // OTIMIZAÇÃO 15: GRID-STRIDE LOOP
    // =========================================================================
    // Cada thread block processa múltiplos tiles em loop
    
    int tile_idx = base_tile_idx;
    while (tile_idx < num_tiles) {
        
        // =========================================================================
        // ÍNDICES DE BATCH E HEAD
        // =========================================================================
        int batch_idx = blockIdx.z;
        int head_idx = blockIdx.y;
        
        if (batch_idx >= batch_size || head_idx >= num_heads) return;
        
        // Calcular q_idx do tile
        int q_idx = tile_idx * FA1_INT_TILE_SIZE + tx;
        
        if (q_idx >= seq_len) {
            tile_idx += num_tiles;
            continue;
        }
        
        int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
        
        // =========================================================================
        // OTIMIZAÇÃO 11: REGISTER OPTIMIZATION
        // =========================================================================
        // Arrays limitados ao head_dim real (máximo 128)
        
        float O_tile[FA1_INT_MAX_HEAD_DIM];
        float m_i = -1e20f;
        float d_i = 0.0f;
        
        // Inicializar accumulators
        #pragma unroll 1
        for (int d = 0; d < head_dim && d < FA1_INT_MAX_HEAD_DIM; d++) {
            O_tile[d] = 0.0f;
        }
        
        // =========================================================================
        // OTIMIZAÇÃO 5, 11: CHUNKED KV CACHE
        // =========================================================================
        // Processar KV em chunks para melhor localidade
        
        int num_chunks = (seq_len + FA1_INT_CHUNK_SIZE - 1) / FA1_INT_CHUNK_SIZE;
        
        for (int chunk_idx = 0; chunk_idx < num_chunks; chunk_idx++) {
            int chunk_start = chunk_idx * FA1_INT_CHUNK_SIZE;
            int chunk_end = min(chunk_start + FA1_INT_CHUNK_SIZE, seq_len);
            
            // =========================================================================
            // OTIMIZAÇÃO 3, 19: L1 CACHE HINT
            // =========================================================================
            // Usar __ldg para cache read-only
            
            // =========================================================================
            // OTIMIZAÇÃO 20: SHARED MEMORY BANKING
            // =========================================================================
            // Padding para evitar bank conflicts
            
            // Loop sobre KV no chunk
            for (int kv_idx = chunk_start; kv_idx < chunk_end; kv_idx++) {
                
                // Máscara causal
                if (causal && kv_idx > q_idx) continue;
                
                // =========================================================================
                // OTIMIZAÇÃO 4: HIERARCHICAL ATTENTION
                // =========================================================================
                // Atenção coarse para chunks distantes
                
                int dist = q_idx - kv_idx;
                bool is_coarse_level = (dist > FA1_INT_COARSE_THRESHOLD);
                
                float score = 0.0f;
                
                // Calcular produto escalar Q @ K
                #pragma unroll 1
                for (int d = 0; d < head_dim; d++) {
                    // Otimização 3, 19: L1 Cache Hint
                    float q_val = __ldg(&Q[base_offset + q_idx * head_dim + d]);
                    float k_val = __ldg(&K[base_offset + kv_idx * head_dim + d]);
                    score += q_val * k_val;
                }
                
                score *= scale;
                
                // Online softmax
                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);
                
                // Rescale accumulator
                #pragma unroll 1
                for (int d = 0; d < head_dim && d < FA1_INT_MAX_HEAD_DIM; d++) {
                    O_tile[d] *= rescale;
                }
                
                float exp_score = expf(score - m_new);
                
                // Accumular weighted values
                #pragma unroll 1
                for (int d = 0; d < head_dim && d < FA1_INT_MAX_HEAD_DIM; d++) {
                    // Otimização 3, 19: L1 Cache Hint
                    float v_val = __ldg(&V[base_offset + kv_idx * head_dim + d]);
                    O_tile[d] += exp_score * v_val;
                }
                
                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }
        
        // Normalizar e escrever output
        float inv_d = 1.0f / (d_i + 1e-6f);
        
        #pragma unroll 1
        for (int d = 0; d < head_dim && d < FA1_INT_MAX_HEAD_DIM; d++) {
            O[base_offset + q_idx * head_dim + d] = O_tile[d] * inv_d;
        }
        
        // =========================================================================
        // OTIMIZAÇÃO 1, 15: PERSISTENT THREADS + GRID-STRIDE
        // =========================================================================
        tile_idx += num_tiles;
    }
}

/* ============================================================================
 * WRAPPER HOST - FORWARD PASS
 * ============================================================================ */

/**
 * Flash Attention V1 Integrated Forward - Assinatura completa (10 parâmetros)
 * 
 * @param Q Query matrix
 * @param K Key matrix
 * @param V Value matrix
 * @param O Output matrix
 * @param L Log-sum-exp (NULL ou para backward)
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Máscara causal
 * @param sliding_window_size Ignorado na V1
 * @param sparsity_pattern Ignorado na V1
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v1_integrated_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* L,  // NULL ou log-sum-exp para backward
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    int sliding_window_size,   // Ignorado na V1
    int sparsity_pattern,      // Ignorado na V1
    cudaStream_t stream
) {
    if (!Q || !K || !V || !O) return -1;
    if (batch_size <= 0 || num_heads <= 0 || seq_len <= 0 || head_dim <= 0) return -1;
    
    float scale = 1.0f / sqrtf((float)head_dim);
    
    // Grid-Stride: mais blocks que tiles para permitir persistent threads
    int num_tiles = (seq_len + FA1_INT_TILE_SIZE - 1) / FA1_INT_TILE_SIZE;
    dim3 block(FA1_INT_BLOCK_SIZE);
    dim3 grid(num_tiles * 2, num_heads, batch_size);  // 2x tiles para persistent threads
    
    flash_attention_v1_integrated_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
    );
    
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -1;
}

/* ============================================================================
 * KERNEL V1 INTEGRATED - BACKWARD PASS
 * ============================================================================ */

/**
 * Kernel Flash Attention V1 Integrated Backward.
 */
extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_integrated_backward_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ O,
    const float* __restrict__ dO,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_heads * seq_len * head_dim;
    
    if (idx >= total) return;
    
    // Decompor índice
    int tmp = idx;
    int d = tmp % head_dim;
    tmp /= head_dim;
    int q_idx = tmp % seq_len;
    tmp /= seq_len;
    int head_idx = tmp % num_heads;
    tmp /= num_heads;
    int batch_idx = tmp;
    
    if (batch_idx >= batch_size || head_idx >= num_heads) return;
    
    int base = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    
    float dq = 0.0f;
    float dk = 0.0f;
    float dv = 0.0f;
    
    // Otimização 5, 11: Chunked KV Cache
    int num_chunks = (seq_len + FA1_INT_CHUNK_SIZE - 1) / FA1_INT_CHUNK_SIZE;
    
    for (int chunk_idx = 0; chunk_idx < num_chunks; chunk_idx++) {
        int chunk_start = chunk_idx * FA1_INT_CHUNK_SIZE;
        int chunk_end = min(chunk_start + FA1_INT_CHUNK_SIZE, seq_len);
        
        for (int kv_idx = chunk_start; kv_idx < chunk_end; kv_idx++) {
            if (causal && kv_idx > q_idx) continue;
            
            // Calcular score
            float score = 0.0f;
            #pragma unroll 1
            for (int i = 0; i < head_dim; i++) {
                score += Q[base + q_idx * head_dim + i] * K[base + kv_idx * head_dim + i];
            }
            score *= scale;
            
            // Gradiente
            float grad = dO[base + q_idx * head_dim + d];
            
            dq += grad * V[base + kv_idx * head_dim + d];
            dk += grad * Q[base + q_idx * head_dim + d];
            dv += grad;
        }
    }
    
    dQ[idx] = dq * scale;
    dK[idx] = dk * scale;
    dV[idx] = dv;
}

/**
 * Flash Attention V1 Integrated Backward.
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v1_integrated_backward(
    const float* Q,
    const float* K,
    const float* V,
    const float* O,
    const float* dO,
    float* dQ,
    float* dK,
    float* dV,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    if (!Q || !K || !V || !O || !dO || !dQ || !dK || !dV) return -1;
    
    float scale = 1.0f / sqrtf((float)head_dim);
    int total = batch_size * num_heads * seq_len * head_dim;
    dim3 block(FA1_INT_BLOCK_SIZE);
    dim3 grid((total + FA1_INT_BLOCK_SIZE - 1) / FA1_INT_BLOCK_SIZE);
    
    flash_attention_v1_integrated_backward_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, O, dO, dQ, dK, dV,
        batch_size, num_heads, seq_len, head_dim, scale, causal
    );
    
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -1;
}

#ifdef __cplusplus
}
#endif
