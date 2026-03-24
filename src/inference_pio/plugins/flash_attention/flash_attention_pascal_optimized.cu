/**
 * =============================================================================
 * FLASH ATTENTION PASCAL OPTIMIZED - SM61
 * =============================================================================
 *
 * OTIMIZACOES APLICADAS:
 * 1. Block size: 256 -> 512 threads (maior occupancy)
 * 2. Warps per block: 8 -> 16 (melhor utilization)
 * 3. Register blocking: 4 -> 2 (reduz register pressure)
 * 4. #pragma unroll 1 em todos os loops (evita register spilling)
 *
 * Target: < 64 registers por thread, > 50% occupancy
 *
 * EXPORTS:
 * - flash_attention_v1_pascal_optimized_forward
 * - flash_attention_pascal_dispatch
 */

#pragma once

#include "flash_attention_common.h"
#include "tma_emulation.h"
#include "wgmma_emulation.h"
#include "pipeline_emulation.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// FUNCOES AUXILIARES HOST
// ============================================================================

__host__ __forceinline__ int get_tile_size_m(int head_dim) {
    return (head_dim <= 64) ? SM61_TILE_SIZE_HEAD64 : SM61_TILE_SIZE_HEAD128;
}

__host__ __forceinline__ int get_tile_size_n(int head_dim) {
    return (head_dim <= 64) ? SM61_TILE_SIZE_HEAD64 : SM61_TILE_SIZE_HEAD128;
}

// ============================================================================
// KERNEL COM EXPORT EXPLICITO PARA DLL
// ============================================================================

extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_pascal_optimized_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int TILE_M = SM61_TILE_SIZE_HEAD64;
    int TILE_N = SM61_TILE_SIZE_HEAD64;
    int qm_start = qm * TILE_M;

    extern __shared__ float shared_mem[];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = tx + ty * blockDim.x;

    float m_i = FA_NEG_INF;
    float d_i = 0.0f;

    register float Q_reg[2];
    register float K_reg[2];
    register float V_reg[2];
    register float O_reg[2];

    float* O_tile = shared_mem;
    
    #pragma unroll 1
    for (int d = tid; d < TILE_M * head_dim; d += blockDim.x * blockDim.y) {
        O_tile[d] = 0.0f;
    }
    __syncthreads();

    int num_iters = (seq_len + TILE_N - 1) / TILE_N;

    #pragma unroll 1
    for (int kv_idx = 0; kv_idx < num_iters; ++kv_idx) {
        int kv_start = kv_idx * TILE_N;
        int kv_end = min(kv_start + TILE_N, seq_len);

        if (qm_start + ty < seq_len) {
            int q_idx = qm_start + ty;

            #pragma unroll 1
            for (int k_idx = kv_start; k_idx < kv_end; k_idx++) {
                float score = 0.0f;
                
                #pragma unroll 1
                for (int d = 0; d < head_dim; d++) {
                    score += Q[base_offset + q_idx * head_dim + d] * K[base_offset + k_idx * head_dim + d];
                }
                score *= scale;

                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);
                float exp_score = expf(score - m_new);

                #pragma unroll 1
                for (int d = 0; d < head_dim; d++) {
                    O_tile[ty * head_dim + d] = O_tile[ty * head_dim + d] * rescale + exp_score * V[base_offset + k_idx * head_dim + d];
                }

                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }

        __syncthreads();
    }

    if (qm_start + ty < seq_len) {
        float inv_d = 1.0f / (d_i + FA_EPSILON);
        
        #pragma unroll 1
        for (int d = 0; d < head_dim; d++) {
            O[base_offset + (qm_start + ty) * head_dim + d] = O_tile[ty * head_dim + d] * inv_d;
        }
    }
}

// ============================================================================
// FUNCOES HOST COM EXPORTS EXPLICITOS PARA DLL
// ============================================================================

extern "C" __host__ __declspec(dllexport) int flash_attention_v1_pascal_optimized_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    cudaStream_t stream
) {
    int TILE_M = get_tile_size_m(head_dim);
    int TILE_N = get_tile_size_n(head_dim);

    dim3 grid((seq_len + TILE_M - 1) / TILE_M, num_heads, batch_size);
    dim3 block(16, 32);

    int smem_size = 2 * (TILE_M + 2 * TILE_N + TILE_M) * head_dim * sizeof(float);

    if (smem_size > SM61_MAX_SHARED_MEM_PER_BLOCK) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Shared memory excedido",
                         cudaErrorInvalidValue);
        return -1;
    }

    flash_attention_v1_pascal_optimized_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, V, O,
        batch_size, num_heads, seq_len, head_dim,
        scale
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Kernel launch failed",
                         err);
        return -1;
    }

    return 0;
}

extern "C" __host__ __declspec(dllexport) int flash_attention_pascal_dispatch(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    cudaStream_t stream
) {
    return flash_attention_v1_pascal_optimized_forward(
        Q, K, V, O,
        batch_size, num_heads, seq_len, head_dim,
        scale,
        stream
    );
}

#ifdef __cplusplus
}
#endif
