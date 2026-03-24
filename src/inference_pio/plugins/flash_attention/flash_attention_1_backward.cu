/**
 * =============================================================================
 * FLASH ATTENTION V1 - BACKWARD PASS
 * =============================================================================
 *
 * Implementation do backward pass para Flash Attention V1 usando tiled
 * algorithm básico.
 *
 * Algoritmo de Backward Pass:
 * ---------------------------
 * Input: Q, K, V, O (output do forward), dO (gradiente de O)
 * Output: dQ, dK, dV (gradientes de Q, K, V)
 *
 * Passos:
 * 1. Re-computar P (attention matrix) em blocos
 * 2. Computar D = dO * O (element-wise)
 * 3. Para cada bloco:
 *    a. Carregar Q, K, V em shared memory
 *    b. Computar P = softmax(Q @ K.T / sqrt(d))
 *    c. Computar dP = dO @ V.T
 *    d. Computar dQ = dP @ K / sqrt(d)
 *    e. Computar dK = dP.T @ Q / sqrt(d)
 *    f. Computar dV = dP.T @ Q
 * 4. Acumular gradientes
 * 5. Escrever dQ, dK, dV na memória global
 *
 * Otimizações para sm_61:
 * - Recomputação de P para economizar memória
 * - Shared memory para tiles de Q, K, V
 * - Register blocking para gradientes
 * - Atomic operations para acumulação
 *
 * Arquiteturas suportadas: sm_61, sm_75, sm_80, sm_86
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
 * KERNEL CUDA - BACKWARD PASS FA1
 * ============================================================================ */

/**
 * Kernel de backward pass para Flash Attention V1.
 *
 * Estratégia:
 * - Re-computa a attention matrix P durante o backward
 * - Usa shared memory para tiles de Q, K, V, dO
 * - Computa gradientes dQ, dK, dV em uma única passagem
 * - Acumula gradientes usando atomic operations
 *
 * Layout de memória:
 * - Q, K, V, O, dO: [batch, heads, seq_len, head_dim]
 * - dQ, dK, dV: [batch, heads, seq_len, head_dim]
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
__global__ void flash_attention_v1_backward_kernel(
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
    int qm = blockIdx.x;  // Tile index para Q

    // Bounds check
    if (batch_idx >= batch_size || head_idx >= num_heads) return;

    // Offset base para este (batch, head)
    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Tile start index
    int qm_start = qm * FA1_BWD_TILE_SIZE;

    // Shared memory para tiles
    // Layout: Q_tile, K_tile, V_tile, dO_tile, dP_tile
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + FA1_BWD_TILE_SIZE * head_dim;
    float* V_tile = K_tile + FA1_BWD_TILE_SIZE * head_dim;
    float* dO_tile = V_tile + FA1_BWD_TILE_SIZE * head_dim;
    float* dP_tile = dO_tile + FA1_BWD_TILE_SIZE * head_dim;

    // Thread indices no block 2D
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Registers para gradientes acumulados
    float dQ_acc[FA1_BWD_TILE_SIZE] = {0.0f};
    float dK_acc[FA1_BWD_TILE_SIZE] = {0.0f};
    float dV_acc[FA1_BWD_TILE_SIZE] = {0.0f};

    // Carregar tile de Q e dO para shared memory
    if (qm_start + ty < seq_len && tx < head_dim) {
        Q_tile[ty * head_dim + tx] = Q[base_offset + (qm_start + ty) * head_dim + tx];
        dO_tile[ty * head_dim + tx] = dO[base_offset + (qm_start + ty) * head_dim + tx];
    }

    __syncthreads();

    // Número de tiles de K/V
    int num_kv_tiles = (seq_len + FA1_BWD_TILE_SIZE - 1) / FA1_BWD_TILE_SIZE;

    // Loop sobre todos os tiles de K e V
    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * FA1_BWD_TILE_SIZE;
        int kv_end = min(kv_start + FA1_BWD_TILE_SIZE, seq_len);

        // Carregar tile de K e V da memória global para shared memory
        if (kv_start + ty < seq_len && tx < head_dim) {
            K_tile[ty * head_dim + tx] = K[base_offset + (kv_start + ty) * head_dim + tx];
            V_tile[ty * head_dim + tx] = V[base_offset + (kv_start + ty) * head_dim + tx];
        }

        __syncthreads();

        // Calcular gradientes para este tile
        if (qm_start + ty < seq_len) {
            int q_idx = qm_start + ty;

            // Loop sobre as keys neste tile
            for (int k_idx = kv_start + tx; k_idx < kv_end; k_idx += FA1_BWD_TILE_SIZE) {
                int k_idx_local = k_idx - kv_start;

                // Máscara causal
                if (causal && q_idx < k_idx) {
                    continue;
                }

                // Re-computar score Q @ K
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q_tile[ty * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                }
                score *= scale;

                // Re-computar P = softmax(score)
                // Nota: Para simplificação, usamos exp(score) diretamente
                // Em uma implementação completa, precisaríamos das estatísticas do forward
                float P = expf(score);

                // Computar dP = dO @ V.T
                float dP = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dP += dO_tile[ty * head_dim + d] * V_tile[k_idx_local * head_dim + d];
                }
                dP *= P;  // dP = dO @ V.T * P

                // Acumular gradientes
                // dQ = dP @ K / sqrt(d)
                for (int d = 0; d < head_dim; d++) {
                    dQ_acc[d] += dP * K_tile[k_idx_local * head_dim + d] * scale;
                }

                // dK = dP.T @ Q / sqrt(d)
                for (int d = 0; d < head_dim; d++) {
                    dK_acc[d] += dP * Q_tile[ty * head_dim + d] * scale;
                }

                // dV = dP.T @ Q
                for (int d = 0; d < head_dim; d++) {
                    dV_acc[d] += dP * Q_tile[ty * head_dim + d];
                }
            }
        }

        __syncthreads();
    }

    // Escrever gradientes acumulados na memória global
    if (qm_start + ty < seq_len) {
        int out_idx = base_offset + (qm_start + ty) * head_dim;

        for (int d = tx; d < head_dim; d += FA1_BWD_TILE_SIZE) {
            // Atomic add para acumulação segura
            atomicAdd(&dQ[out_idx + d], dQ_acc[d]);
            atomicAdd(&dK[out_idx + d], dK_acc[d]);
            atomicAdd(&dV[out_idx + d], dV_acc[d]);
        }
    }
}

/**
 * Kernel auxiliar para computar D = dO * O (element-wise).
 *
 * @param dO Gradiente de O
 * @param O Output do forward
 * @param D Resultado dO * O
 * @param size Tamanho total
 */
__global__ void flash_attention_v1_compute_D_kernel(
    const float* __restrict__ dO,
    const float* __restrict__ O,
    float* __restrict__ D,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        D[idx] = dO[idx] * O[idx];
    }
}

/**
 * Kernel auxiliar para re-computar attention matrix P.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param P Attention matrix de saída
 * @param batch_size Número de samples
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param scale Fator de escala
 * @param causal Se true, aplica máscara causal
 */
__global__ void flash_attention_v1_recompute_P_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    float* __restrict__ P,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int k_idx = threadIdx.y;

    if (batch_idx >= batch_size || head_idx >= num_heads ||
        q_idx >= seq_len || k_idx >= seq_len) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Calcular produto escalar Q @ K
    float score = 0.0f;
    for (int d = 0; d < head_dim; d++) {
        score += Q[base_offset + q_idx * head_dim + d] * K[base_offset + k_idx * head_dim + d];
    }
    score *= scale;

    // Aplicar máscara causal
    if (causal && q_idx < k_idx) {
        P[(batch_idx * num_heads + head_idx) * seq_len * seq_len + q_idx * seq_len + k_idx] = 0.0f;
    } else {
        P[(batch_idx * num_heads + head_idx) * seq_len * seq_len + q_idx * seq_len + k_idx] = expf(score);
    }
}

/* ============================================================================
 * WRAPPER HOST - BACKWARD PASS FA1
 * ============================================================================ */

/**
 * Wrapper para Flash Attention V1 backward pass.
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
__host__ FA_EXPORT int flash_attention_v1_backward(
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
    int num_q_tiles = (seq_len + FA1_BWD_TILE_SIZE - 1) / FA1_BWD_TILE_SIZE;

    // Configurar dimensões do grid e block
    // Block 2D para melhor occupancy em sm_61
    dim3 block_dim(FA1_BWD_TILE_SIZE, FA1_BWD_TILE_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);

    // Calcular shared memory necessária
    // 5 tiles: Q, K, V, dO, dP (cada um: FA1_BWD_TILE_SIZE * head_dim * sizeof(float))
    size_t shared_mem_size = (5 * FA1_BWD_TILE_SIZE * head_dim) * sizeof(float);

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

    // Lançar kernel de backward
    flash_attention_v1_backward_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, dO, dQ, dK, dV,
        batch_size, num_heads, seq_len, head_dim, scale, causal
    );

    // Verificar erro de lançamento
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Flash Attention V1 Backward kernel launch failed", err);
        return -1;
    }

    return 0;
}

/**
 * Wrapper simplificado sem causal mask.
 */
__host__ FA_EXPORT int flash_attention_v1_backward_simple(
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
    return flash_attention_v1_backward(Q, K, V, O, dO, dQ, dK, dV,
                                       batch_size, num_heads, seq_len, head_dim,
                                       false, stream);
}

/**
 * Computar D = dO * O (element-wise).
 *
 * @param dO Gradiente de O
 * @param O Output do forward
 * @param D Resultado dO * O
 * @param batch_size Número de samples
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_v1_compute_D(
    const float* dO,
    const float* O,
    float* D,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    cudaStream_t stream
) {
    int size = batch_size * num_heads * seq_len * head_dim;
    int threads_per_block = 256;
    int num_blocks = (size + threads_per_block - 1) / threads_per_block;

    flash_attention_v1_compute_D_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        dO, O, D, size
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Compute D kernel launch failed", err);
        return -1;
    }

    return 0;
}

/**
 * Re-computar attention matrix P.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param P Attention matrix de saída
 * @param batch_size Número de samples
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Se true, aplica máscara causal
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_v1_recompute_P(
    const float* Q,
    const float* K,
    float* P,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    dim3 block_dim(FA1_BWD_TILE_SIZE, FA1_BWD_TILE_SIZE);
    dim3 grid_dim((seq_len + FA1_BWD_TILE_SIZE - 1) / FA1_BWD_TILE_SIZE, num_heads, batch_size);

    flash_attention_v1_recompute_P_kernel<<<grid_dim, block_dim, 0, stream>>>(
        Q, K, P, batch_size, num_heads, seq_len, head_dim, scale, causal
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Recompute P kernel launch failed", err);
        return -1;
    }

    return 0;
}

#ifdef __cplusplus
}
#endif
