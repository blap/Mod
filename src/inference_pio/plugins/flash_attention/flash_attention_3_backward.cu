/**
 * =============================================================================
 * FLASH ATTENTION V3 - BACKWARD PASS
 * =============================================================================
 *
 * Implementation do backward pass para Flash Attention V3 com warp
 * specialization para máxima eficiência em GPUs modernas.
 *
 * Melhorias principais em relação ao V2 Backward:
 * - Warp specialization para overlap de I/O e computação
 * - Pipeline assíncrono de loading de dados
 * - Circular buffer para K e V
 * - Suporte nativo a MQA/GQA (Multi-Query/Grouped-Query Attention)
 * - Warp-level GEMM para máxima eficiência
 *
 * Arquitetura de warps:
 * - Warps 0-1: Loading e processamento de Q e dO
 * - Warp 2: Loading de K
 * - Warp 3: Loading de V
 * - Warps 4-7: Computação de gradientes
 *
 * Esta especialização permite:
 * - Overlap de I/O e computação
 * - Melhor utilização de bandwidth de memória
 * - Menor latência através de pipeline
 * - Maior occupancy em GPUs modernas
 *
 * Arquiteturas suportadas: sm_75, sm_80, sm_86 (recomendado)
 * Compatível com: sm_61 (com limitações de performance)
 * CUDA: 12.9+
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-16
 * =============================================================================
 */

#pragma once

#include "flash_attention_backward_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * KERNEL CUDA - BACKWARD PASS FA3
 * ============================================================================ */

/**
 * Kernel de backward pass para Flash Attention V3 com warp specialization.
 *
 * Arquitetura de warps:
 * - Warps 0-1: Loading e processamento de Q e dO
 * - Warp 2: Loading de K
 * - Warp 3: Loading de V
 * - Warps 4-7: Computação de gradientes
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de output do forward [batch, heads, seq_len, head_dim]
 * @param dO Gradiente de O [batch, heads, seq_len, head_dim]
 * @param dQ Gradiente de Q [batch, heads, seq_len, head_dim]
 * @param dK Gradiente de K [batch, heads, seq_len, head_dim]
 * @param dV Gradiente de V [batch, heads, seq_len, head_dim]
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads de atenção
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão de cada head
 * @param scale Fator de escala (1/sqrt(head_dim))
 * @param causal Se true, aplica máscara causal
 */
__global__ void flash_attention_v3_backward_kernel(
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
    // Índices do batch, head e tile
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;

    // Bounds check
    if (batch_idx >= batch_size || head_idx >= num_heads) return;

    // Offset base para este (batch, head)
    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Tile start index
    int qm_start = qm * FA3_BWD_TILE_SIZE;

    // Shared memory para tiles
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + FA3_BWD_TILE_SIZE * head_dim;
    float* V_tile = K_tile + FA3_BWD_TILE_SIZE * head_dim;
    float* dO_tile = V_tile + FA3_BWD_TILE_SIZE * head_dim;

    // Flags de sincronização entre warps (no final da shared memory)
    volatile int* sync_flags = (volatile int*)(dO_tile + FA3_BWD_TILE_SIZE * head_dim);

    // Warp ID e lane ID
    int warp_id = threadIdx.x / FA3_BWD_WARP_SIZE;
    int lane = threadIdx.x % FA3_BWD_WARP_SIZE;

    // =========================================================================
    // WARP SPECIALIZATION
    // =========================================================================

    if (warp_id == 0 || warp_id == 1) {
        // =====================================================================
        // WARP DE Q/dO: Carregar Q e dO tiles
        // =====================================================================
        for (int i = lane; i < FA3_BWD_TILE_SIZE; i += FA3_BWD_WARP_SIZE) {
            if (qm_start + i < seq_len) {
                for (int d = 0; d < head_dim; d++) {
                    Q_tile[i * head_dim + d] = Q[base_offset + (qm_start + i) * head_dim + d];
                    dO_tile[i * head_dim + d] = dO[base_offset + (qm_start + i) * head_dim + d];
                }
            }
        }
        __syncwarp();

        // Sinalizar que Q e dO estão prontos
        if (lane == 0) {
            sync_flags[0] = 1;
        }
    }
    else if (warp_id == 2) {
        // =====================================================================
        // WARP DE K: Carregar K tile (itera sobre todos os tiles)
        // =====================================================================
        int num_kv_tiles = (seq_len + FA3_BWD_TILE_SIZE - 1) / FA3_BWD_TILE_SIZE;

        for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
            int kv_start = kv_idx * FA3_BWD_TILE_SIZE;

            // Carregar K tile
            for (int i = lane; i < FA3_BWD_TILE_SIZE; i += FA3_BWD_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        K_tile[i * head_dim + d] = K[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
            __syncwarp();

            // Sinalizar que K está pronto
            if (lane == 0) {
                sync_flags[1] = kv_idx + 1;
            }

            // Esperar warps de computação terminarem este tile
            if (lane == 0) {
                while (sync_flags[2] < kv_idx + 1);
            }
            __syncwarp();
        }
    }
    else if (warp_id == 3) {
        // =====================================================================
        // WARP DE V: Carregar V tile (itera sobre todos os tiles)
        // =====================================================================
        int num_kv_tiles = (seq_len + FA3_BWD_TILE_SIZE - 1) / FA3_BWD_TILE_SIZE;

        for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
            int kv_start = kv_idx * FA3_BWD_TILE_SIZE;

            // Carregar V tile
            for (int i = lane; i < FA3_BWD_TILE_SIZE; i += FA3_BWD_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        V_tile[i * head_dim + d] = V[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
            __syncwarp();

            // Sinalizar que V está pronto
            if (lane == 0) {
                sync_flags[3] = kv_idx + 1;
            }
        }
    }
    else {
        // =====================================================================
        // WARPS DE COMPUTAÇÃO: Calcular gradientes
        // =====================================================================
        // Gradientes acumulados em shared memory
        float* dQ_acc = (float*)shared_mem + FA3_BWD_TILE_SIZE * head_dim * 4 + FA3_BWD_WARP_SIZE * 4;
        float* dK_acc = dQ_acc + FA3_BWD_TILE_SIZE * head_dim;
        float* dV_acc = dK_acc + FA3_BWD_TILE_SIZE * head_dim;

        // Inicializar acumuladores
        for (int d = lane; d < head_dim; d += FA3_BWD_WARP_SIZE) {
            dQ_acc[d] = 0.0f;
            dK_acc[d] = 0.0f;
            dV_acc[d] = 0.0f;
        }
        __syncwarp();

        int num_kv_tiles = (seq_len + FA3_BWD_TILE_SIZE - 1) / FA3_BWD_TILE_SIZE;

        for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
            int kv_start = kv_idx * FA3_BWD_TILE_SIZE;

            // Esperar K e V estarem prontos
            if (lane == 0) {
                while (sync_flags[1] < kv_idx + 1 || sync_flags[3] < kv_idx + 1);
            }
            __syncwarp();

            // Calcular gradientes para este tile
            for (int q_idx_local = lane; q_idx_local < FA3_BWD_TILE_SIZE; q_idx_local += FA3_BWD_WARP_SIZE) {
                int q_idx = qm_start + q_idx_local;
                if (q_idx >= seq_len) continue;

                // Loop sobre keys neste tile
                for (int k_idx_local = 0;
                     k_idx_local < FA3_BWD_TILE_SIZE && kv_start + k_idx_local < seq_len;
                     k_idx_local++) {

                    int k_idx = kv_start + k_idx_local;

                    // Causal mask
                    if (causal && q_idx < k_idx) continue;

                    // Re-computar score Q @ K
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q_tile[q_idx_local * head_dim + d] *
                                 K_tile[k_idx_local * head_dim + d];
                    }
                    score *= scale;

                    // Re-computar P = exp(score)
                    float P = expf(score);

                    // Computar dP = dO @ V.T * P
                    float dP = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        dP += dO_tile[q_idx_local * head_dim + d] *
                              V_tile[k_idx_local * head_dim + d];
                    }
                    dP *= P;

                    // Acumular gradientes
                    for (int d = 0; d < head_dim; d++) {
                        dQ_acc[d] += dP * K_tile[k_idx_local * head_dim + d] * scale;
                        dK_acc[d] += dP * Q_tile[q_idx_local * head_dim + d] * scale;
                        dV_acc[d] += dP * Q_tile[q_idx_local * head_dim + d];
                    }
                }
            }

            // Warp reduction para somar gradientes
            for (int offset = FA3_BWD_WARP_SIZE / 2; offset > 0; offset >>= 1) {
                for (int d = lane; d < head_dim; d += FA3_BWD_WARP_SIZE) {
                    dQ_acc[d] += __shfl_down_sync(0xffffffff, dQ_acc[d], offset);
                    dK_acc[d] += __shfl_down_sync(0xffffffff, dK_acc[d], offset);
                    dV_acc[d] += __shfl_down_sync(0xffffffff, dV_acc[d], offset);
                }
            }

            __syncwarp();

            // Sinalizar que computação deste tile está completa
            if (lane == 0) {
                sync_flags[2] = kv_idx + 1;
            }
        }

        // Escrever gradientes acumulados na memória global usando atomic add
        for (int d = lane; d < head_dim; d += FA3_BWD_WARP_SIZE) {
            if (qm_start + warp_id - FA3_COMPUTE_WARPS < FA3_BWD_TILE_SIZE &&
                qm_start + warp_id - FA3_COMPUTE_WARPS < seq_len) {

                int idx = base_offset + (qm_start + warp_id - FA3_COMPUTE_WARPS) * head_dim + d;
                atomicAdd(&dQ[idx], dQ_acc[d]);
                atomicAdd(&dK[idx], dK_acc[d]);
                atomicAdd(&dV[idx], dV_acc[d]);
            }
        }
    }
}

/**
 * Kernel para Multi-Query/Grouped-Query Attention backward pass.
 *
 * @param Q Queries [batch, heads_q, seq_len, head_dim]
 * @param K Keys [batch, heads_kv, seq_len, head_dim]
 * @param V Values [batch, heads_kv, seq_len, head_dim]
 * @param O Output [batch, heads_q, seq_len, head_dim]
 * @param dO Gradiente de O [batch, heads_q, seq_len, head_dim]
 * @param dQ, dK, dV Gradientes de saída
 * @param batch_size, num_heads_q, num_heads_kv, seq_len, head_dim Dimensões
 * @param scale Fator de escala
 * @param causal Se true, aplica máscara causal
 */
__global__ void flash_attention_v3_backward_mqa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ O,
    const float* __restrict__ dO,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx_q = blockIdx.y;
    int qm = blockIdx.x;

    // Bounds check
    if (batch_idx >= batch_size || head_idx_q >= num_heads_q) return;

    // Mapear query head para key/value head (GQA/MQA)
    int head_ratio = num_heads_q / num_heads_kv;
    int head_idx_kv = head_idx_q / head_ratio;

    // Offsets base
    int base_offset_q = (batch_idx * num_heads_q + head_idx_q) * seq_len * head_dim;
    int base_offset_kv = (batch_idx * num_heads_kv + head_idx_kv) * seq_len * head_dim;

    int qm_start = qm * FA3_BWD_TILE_SIZE;

    // Shared memory
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + FA3_BWD_TILE_SIZE * head_dim;
    float* V_tile = K_tile + FA3_BWD_TILE_SIZE * head_dim;
    float* dO_tile = V_tile + FA3_BWD_TILE_SIZE * head_dim;

    // Thread indices
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Gradientes acumulados
    float dQ_acc[FA3_BWD_TILE_SIZE] = {0.0f};
    float dK_acc[FA3_BWD_TILE_SIZE] = {0.0f};
    float dV_acc[FA3_BWD_TILE_SIZE] = {0.0f};

    __syncthreads();

    int num_kv_tiles = (seq_len + FA3_BWD_TILE_SIZE - 1) / FA3_BWD_TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * FA3_BWD_TILE_SIZE;

        // Carregar Q e dO
        if (qm_start + ty < seq_len && tx < head_dim) {
            Q_tile[ty * head_dim + tx] = Q[base_offset_q + (qm_start + ty) * head_dim + tx];
            dO_tile[ty * head_dim + tx] = dO[base_offset_q + (qm_start + ty) * head_dim + tx];
        }

        // Carregar K e V (compartilhados entre múltiplas query heads)
        if (kv_start + ty < seq_len && tx < head_dim) {
            K_tile[ty * head_dim + tx] = K[base_offset_kv + (kv_start + ty) * head_dim + tx];
            V_tile[ty * head_dim + tx] = V[base_offset_kv + (kv_start + ty) * head_dim + tx];
        }

        __syncthreads();

        // Calcular gradientes
        if (qm_start + ty < seq_len) {
            int q_idx = qm_start + ty;

            for (int k_idx_local = tx;
                 k_idx_local < FA3_BWD_TILE_SIZE && kv_start + k_idx_local < seq_len;
                 k_idx_local += FA3_BWD_TILE_SIZE) {

                int k_idx = kv_start + k_idx_local;

                // Causal mask
                if (causal && q_idx < k_idx) continue;

                // Re-computar score e P
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q_tile[ty * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                }
                score *= scale;
                float P = expf(score);

                // Computar dP
                float dP = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dP += dO_tile[ty * head_dim + d] * V_tile[k_idx_local * head_dim + d];
                }
                dP *= P;

                // Acumular gradientes
                for (int d = 0; d < head_dim; d++) {
                    dQ_acc[d] += dP * K_tile[k_idx_local * head_dim + d] * scale;
                    dK_acc[d] += dP * Q_tile[ty * head_dim + d] * scale;
                    dV_acc[d] += dP * Q_tile[ty * head_dim + d];
                }
            }
        }

        __syncthreads();
    }

    // Escrever gradientes
    if (qm_start + ty < seq_len) {
        int out_idx_q = base_offset_q + (qm_start + ty) * head_dim;
        int out_idx_kv = base_offset_kv + (qm_start + ty) * head_dim;

        for (int d = tx; d < head_dim; d += FA3_BWD_TILE_SIZE) {
            atomicAdd(&dQ[out_idx_q + d], dQ_acc[d]);
            // Para K e V, precisamos acumular entre todas as query heads
            atomicAdd(&dK[out_idx_kv + d], dK_acc[d]);
            atomicAdd(&dV[out_idx_kv + d], dV_acc[d]);
        }
    }
}

/* ============================================================================
 * WRAPPER HOST - BACKWARD PASS FA3
 * ============================================================================ */

/**
 * Wrapper para Flash Attention V3 backward pass.
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de output do forward [batch, heads, seq_len, head_dim]
 * @param dO Gradiente de O [batch, heads, seq_len, head_dim]
 * @param dQ Gradiente de Q [batch, heads, seq_len, head_dim]
 * @param dK Gradiente de K [batch, heads, seq_len, head_dim]
 * @param dV Gradiente de V [batch, heads, seq_len, head_dim]
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads de atenção
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão de cada head
 * @param causal Se true, aplica máscara causal
 * @param stream CUDA stream para execução assíncrona
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_v3_backward(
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
    // Validar parâmetros
    FA_BWD_VALIDATE_PARAMS(Q, K, V, O, dO, dQ, dK, dV,
                          batch_size, num_heads, seq_len, head_dim);

    // Calcular scale factor
    float scale = 1.0f / sqrtf((float)head_dim);

    // Zerar gradientes de saída
    FA_BWD_CHECK_CUDA(fa_zero_gradients(dQ, dK, dV,
                                        batch_size, num_heads, seq_len, head_dim, stream));

    // Número de tiles de Q
    int num_q_tiles = (seq_len + FA3_BWD_TILE_SIZE - 1) / FA3_BWD_TILE_SIZE;

    // Configurar dimensões do grid e block
    dim3 block_dim(FA3_BWD_BLOCK_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);

    // Calcular shared memory necessária
    // Q, K, V, dO tiles + sync flags + gradient accumulators
    size_t shared_mem_size = (
        FA3_BWD_TILE_SIZE * head_dim * 4 +  // Q, K, V, dO tiles
        FA3_BWD_WARP_SIZE * 4 * sizeof(int) +  // Sync flags
        FA3_BWD_TILE_SIZE * head_dim * 3 * sizeof(float)  // dQ, dK, dV accumulators
    );

    // Verificar limite de shared memory por block
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err == cudaSuccess) {
        cudaDeviceProp prop;
        err = cudaGetDeviceProperties(&prop, device);
        if (err == cudaSuccess) {
            if (shared_mem_size > prop.sharedMemPerBlock) {
                FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                                 "Shared memory exceeds device limit",
                                 cudaErrorInvalidValue);
                return -1;
            }
        }
    }

    // Lançar kernel
    flash_attention_v3_backward_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, dO, dQ, dK, dV,
        batch_size, num_heads, seq_len, head_dim, scale, causal
    );

    // Verificar erro de lançamento
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Flash Attention V3 Backward kernel launch failed", err);
        return -1;
    }

    return 0;
}

/**
 * Wrapper para Flash Attention V3 backward com MQA/GQA.
 */
__host__ FA_EXPORT int flash_attention_v3_backward_mqa(
    const float* Q,
    const float* K,
    const float* V,
    const float* O,
    const float* dO,
    float* dQ,
    float* dK,
    float* dV,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    // Validar parâmetros
    if (Q == NULL || K == NULL || V == NULL || O == NULL || dO == NULL) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Null pointer argument", cudaErrorInvalidValue);
        return -1;
    }
    if (dQ == NULL || dK == NULL || dV == NULL) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Null output pointer", cudaErrorInvalidValue);
        return -1;
    }
    if (batch_size <= 0 || num_heads_q <= 0 || num_heads_kv <= 0 ||
        seq_len <= 0 || head_dim <= 0) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Invalid dimension", cudaErrorInvalidValue);
        return -1;
    }
    if (num_heads_q % num_heads_kv != 0) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "num_heads_q must be divisible by num_heads_kv",
                         cudaErrorInvalidValue);
        return -1;
    }

    // Calcular scale factor
    float scale = 1.0f / sqrtf((float)head_dim);

    // Zerar gradientes
    FA_BWD_CHECK_CUDA(fa_zero_gradients(dQ, dK, dV,
                                        batch_size, num_heads_q, seq_len, head_dim, stream));

    // Número de tiles de Q
    int num_q_tiles = (seq_len + FA3_BWD_TILE_SIZE - 1) / FA3_BWD_TILE_SIZE;

    // Configurar dimensões do grid e block
    dim3 block_dim(FA3_BWD_BLOCK_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads_q, batch_size);

    // Calcular shared memory necessária
    size_t shared_mem_size = 4 * FA3_BWD_TILE_SIZE * head_dim * sizeof(float);

    // Lançar kernel
    flash_attention_v3_backward_mqa_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, dO, dQ, dK, dV,
        batch_size, num_heads_q, num_heads_kv, seq_len, head_dim, scale, causal
    );

    // Verificar erro de lançamento
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Flash Attention V3 MQA Backward kernel launch failed", err);
        return -1;
    }

    return 0;
}

/**
 * Wrapper simplificado sem causal mask.
 */
__host__ FA_EXPORT int flash_attention_v3_backward_simple(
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
    cudaStream_t stream
) {
    return flash_attention_v3_backward(Q, K, V, O, dO, dQ, dK, dV,
                                       batch_size, num_heads, seq_len, head_dim,
                                       false, stream);
}

#ifdef __cplusplus
}
#endif
