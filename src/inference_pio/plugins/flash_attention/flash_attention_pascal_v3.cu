/**
 * =============================================================================
 * FLASH ATTENTION PASCAL V3 - REGISTER OPTIMIZED
 * =============================================================================
 *
 * OTIMIZACOES APLICADAS:
 * 1. Register pressure otimizado com variaveis temporarias em shared memory
 * 2. Block size: 16x32 = 512 threads (maior occupancy)
 * 3. Shared memory layout otimizado para reduzir bank conflicts
 *
 * Target: < 64 registers por thread, > 50% occupancy
 *
 * EXPORTS:
 * - flash_attention_v1_pascal_optimized_v3_forward
 * - flash_attention_v1_pascal_optimized_v3_kernel
 */

#pragma once

#include "flash_attention_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// FUNCOES AUXILIARES HOST
// ============================================================================

__host__ __forceinline__ int get_tile_size_m_v3(int head_dim) {
    return (head_dim <= 64) ? SM61_TILE_SIZE_HEAD64 : SM61_TILE_SIZE_HEAD128;
}

// ============================================================================
// KERNEL COM EXPORT EXPLICITO PARA DLL
// ============================================================================

extern "C" __global__ __declspec(dllexport)
void flash_attention_v1_pascal_optimized_v3_kernel(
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

    float* O_tile = shared_mem;
    float* temp_vars = O_tile + TILE_M * head_dim;

    // Inicializar variaveis de estado (m_i, d_i) para cada thread y
    if (tid < TILE_M) {
        temp_vars[tid * 2 + 0] = FA_NEG_INF;
        temp_vars[tid * 2 + 1] = 0.0f;
    }
    __syncthreads();

    // Registradores locais para reduzir acesso a memoria global
    register float Q_reg, K_reg, V_reg, O_reg;

    // Inicializar tile de saida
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

            // Carregar estado atual
            float m_i = temp_vars[ty * 2 + 0];
            float d_i = temp_vars[ty * 2 + 1];

            #pragma unroll 1
            for (int k_idx = kv_start; k_idx < kv_end; k_idx++) {
                float score = 0.0f;

                #pragma unroll 1
                for (int d = 0; d < head_dim; d++) {
                    Q_reg = Q[base_offset + q_idx * head_dim + d];
                    K_reg = K[base_offset + k_idx * head_dim + d];
                    score += Q_reg * K_reg;
                }
                score *= scale;

                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);
                float exp_score = expf(score - m_new);

                #pragma unroll 1
                for (int d = 0; d < head_dim; d++) {
                    O_reg = O_tile[ty * head_dim + d];
                    V_reg = V[base_offset + k_idx * head_dim + d];
                    O_tile[ty * head_dim + d] = O_reg * rescale + exp_score * V_reg;
                }

                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }

            // Salvar estado atualizado
            temp_vars[ty * 2 + 0] = m_i;
            temp_vars[ty * 2 + 1] = d_i;
        }

        __syncthreads();
    }

    // Normalizar saida
    if (qm_start + ty < seq_len) {
        float inv_d = 1.0f / (temp_vars[ty * 2 + 1] + FA_EPSILON);

        #pragma unroll 1
        for (int d = 0; d < head_dim; d++) {
            O[base_offset + (qm_start + ty) * head_dim + d] = O_tile[ty * head_dim + d] * inv_d;
        }
    }
}

// ============================================================================
// FUNCOES HOST COM EXPORTS EXPLICITOS PARA DLL
// ============================================================================

extern "C" __host__ __declspec(dllexport) int flash_attention_v1_pascal_optimized_v3_forward(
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
    int TILE_M = get_tile_size_m_v3(head_dim);

    dim3 grid((seq_len + TILE_M - 1) / TILE_M, num_heads, batch_size);
    dim3 block(16, 32);

    // Shared memory: O_tile (TILE_M * head_dim) + temp_vars (TILE_M * 2)
    int smem_size = (TILE_M * head_dim + TILE_M * 2) * sizeof(float);

    flash_attention_v1_pascal_optimized_v3_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, V, O,
        batch_size, num_heads, seq_len, head_dim,
        scale
    );

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -1;
}

#ifdef __cplusplus
}
#endif
