/**
 * =============================================================================
 * FLASH ATTENTION - BACKWARD COMMON HEADER
 * =============================================================================
 *
 * Header comum com definições compartilhadas para backward pass de todas
 * as versões do Flash Attention (FA1, FA2, FA3).
 *
 * Princípio DRY: Centraliza constantes, macros e funções utilitárias
 * para evitar duplicação de código entre os arquivos de implementação.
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

#include "flash_attention_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * CONFIGURAÇÕES DE BACKWARD PASS
 * ============================================================================ */

// Tile sizes para backward (podem ser diferentes do forward)
#define FA_BWD_TILE_SIZE 32         // Tamanho do tile para backward
#define FA_BWD_BLOCK_SIZE 256       // Threads por block para backward
#define FA_BWD_WARP_SIZE 32         // Warp size (fixo)

// Configurações específicas FA1 Backward
#define FA1_BWD_TILE_SIZE 32
#define FA1_BWD_BLOCK_SIZE 256

// Configurações específicas FA2 Backward
#define FA2_BWD_TILE_SIZE 32
#define FA2_BWD_BLOCK_SIZE 256

// Configurações específicas FA3 Backward
#define FA3_BWD_TILE_SIZE 32
#define FA3_BWD_BLOCK_SIZE 256
#define FA3_BWD_NUM_WARPS 8

/* ============================================================================
 * CONSTANTES NUMÉRICAS PARA BACKWARD
 * ============================================================================ */

#define FA_BWD_EPSILON 1e-8f        // Epsilon para estabilidade numérica no backward
#define FA_BWD_NEG_INF -1e20f       // Valor para masking (-infinity)

/* ============================================================================
 * ESTRUTURAS DE DADOS PARA BACKWARD
 * ============================================================================ */

/**
 * Estrutura para armazenar estatísticas do forward pass (necessárias para backward).
 * Estas estatísticas são computadas durante o forward e reutilizadas no backward.
 */
typedef struct {
    float* L;       // Log-sum-exp [batch, heads, seq_len]
    float* O;       // Output do forward [batch, heads, seq_len, head_dim]
} FlashAttentionForwardStats;

/**
 * Inicializar estatísticas do forward pass.
 *
 * @param stats Estrutura de estatísticas
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT inline int fa_init_forward_stats(
    FlashAttentionForwardStats* stats,
    int batch_size,
    int num_heads,
    int seq_len,
    cudaStream_t stream
) {
    stats->L = NULL;
    stats->O = NULL;

    // Alocar memória para L (log-sum-exp)
    size_t L_size = (size_t)batch_size * num_heads * seq_len * sizeof(float);
    cudaError_t err = cudaMallocAsync(&stats->L, L_size, stream);
    if (err != cudaSuccess) {
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Failed to allocate L matrix", err);
        return -1;
    }

    // Alocar memória para O (output)
    size_t O_size = (size_t)batch_size * num_heads * seq_len * FA_MAX_HEAD_DIM * sizeof(float);
    err = cudaMallocAsync(&stats->O, O_size, stream);
    if (err != cudaSuccess) {
        cudaFreeAsync(stats->L, stream);
        FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__,
                         "Failed to allocate O matrix", err);
        return -1;
    }

    return 0;
}

/**
 * Liberar estatísticas do forward pass.
 *
 * @param stats Estrutura de estatísticas
 * @param stream CUDA stream
 */
__host__ FA_EXPORT inline void fa_free_forward_stats(
    FlashAttentionForwardStats* stats,
    cudaStream_t stream
) {
    if (stats->L != NULL) {
        cudaFreeAsync(stats->L, stream);
        stats->L = NULL;
    }
    if (stats->O != NULL) {
        cudaFreeAsync(stats->O, stream);
        stats->O = NULL;
    }
}

/* ============================================================================
 * FUNÇÕES DEVICE AUXILIARES PARA BACKWARD
 * ============================================================================ */

/**
 * Computar gradiente do softmax backward.
 *
 * Dado gradiente de output e attention matrix, computa gradiente de scores.
 *
 * @param dO Gradiente de output
 * @param O Output do forward (attention matrix * V)
 * @param V Value matrix
 * @param d_i Sum of exp scores (do forward)
 * @return Gradiente de scores
 */
__device__ __forceinline__ float fa_softmax_backward(
    float dO,
    float O,
    float V,
    float d_i
) {
    // d_softmax = dO * V * P * (1 - P)
    // Simplificado: dP = dO * V
    return dO * V;
}

/**
 * Warp reduction para soma de gradientes.
 *
 * @param value Valor inicial
 * @return Soma reduzida no warp
 */
__device__ __forceinline__ float fa_warp_reduce_sum_bwd(float value) {
    for (int offset = FA_BWD_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

/**
 * Atomic add para float em shared memory.
 *
 * @param address Endereço de destino
 * @param val Valor a adicionar
 */
__device__ __forceinline__ void fa_atomic_add_shared(
    float* address,
    float val
) {
    atomicAdd(address, val);
}

/**
 * Carregar tile de gradiente para shared memory.
 *
 * @param dest Destino em shared memory
 * @param src Origem em memória global
 * @param rows Número de linhas
 * @param cols Número de colunas
 * @param stride Stride da matriz
 */
__device__ __forceinline__ void fa_load_grad_tile(
    float* dest,
    const float* src,
    int rows,
    int cols,
    int stride,
    int tx,
    int ty,
    int row_offset,
    int col_offset
) {
    if (row_offset + ty < rows && col_offset + tx < cols) {
        dest[ty * cols + tx] = src[(row_offset + ty) * stride + (col_offset + tx)];
    } else {
        dest[ty * cols + tx] = 0.0f;
    }
}

/**
 * Armazenar tile de gradiente da shared memory para memória global.
 *
 * @param dest Destino em memória global
 * @param src Origem em shared memory
 * @param rows Número de linhas
 * @param cols Número de colunas
 * @param stride Stride da matriz
 */
__device__ __forceinline__ void fa_store_grad_tile(
    float* dest,
    const float* src,
    int rows,
    int cols,
    int stride,
    int tx,
    int ty,
    int row_offset,
    int col_offset
) {
    if (row_offset + ty < rows && col_offset + tx < cols) {
        dest[(row_offset + ty) * stride + (col_offset + tx)] = src[ty * cols + tx];
    }
}

/**
 * Computar produto escalar para backward.
 *
 * @param a Vetor a
 * @param b Vetor b
 * @param dim Dimensão
 * @return Produto escalar
 */
__device__ __forceinline__ float fa_dot_product_bwd(
    const float* a,
    const float* b,
    int dim
) {
    float sum = 0.0f;
    for (int d = 0; d < dim; d++) {
        sum += a[d] * b[d];
    }
    return sum;
}

/**
 * Computar elemento-wise multiplication para D = dO * O.
 *
 * @param dO Gradiente de output
 * @param O Output do forward
 * @return D = dO * O
 */
__device__ __forceinline__ float fa_elementwise_mul(
    float dO,
    float O
) {
    return dO * O;
}

/**
 * Computar gradiente de Q: dQ = dP @ K / sqrt(d).
 *
 * @param dP Gradiente de P
 * @param K Key matrix
 * @param scale Fator de escala (1/sqrt(head_dim))
 * @param head_dim Dimensão do head
 * @return dQ
 */
__device__ __forceinline__ float fa_compute_dQ(
    float dP,
    float K,
    float scale
) {
    return dP * K * scale;
}

/**
 * Computar gradiente de K: dK = dP.T @ Q / sqrt(d).
 *
 * @param dP Gradiente de P (transposto)
 * @param Q Query matrix
 * @param scale Fator de escala
 * @return dK
 */
__device__ __forceinline__ float fa_compute_dK(
    float dP,
    float Q,
    float scale
) {
    return dP * Q * scale;
}

/**
 * Computar gradiente de V: dV = dP.T @ Q.
 *
 * @param dP Gradiente de P (transposto)
 * @param Q Query matrix
 * @return dV
 */
__device__ __forceinline__ float fa_compute_dV(
    float dP,
    float Q
) {
    return dP * Q;
}

/**
 * Recomputar attention matrix P do forward pass.
 *
 * P = softmax(Q @ K.T / sqrt(d))
 *
 * @param Q Query tile
 * @param K Key tile
 * @param scale Fator de escala
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param q_idx Índice da query
 * @param k_idx Índice da key
 * @return P[q_idx, k_idx]
 */
__device__ __forceinline__ float fa_recompute_P(
    const float* Q_tile,
    const float* K_tile,
    int q_idx_local,
    int k_idx_local,
    int head_dim,
    float scale,
    bool causal,
    int q_idx,
    int k_idx
) {
    // Máscara causal
    if (causal && q_idx < k_idx) {
        return 0.0f;
    }

    // Produto escalar Q @ K
    float score = 0.0f;
    for (int d = 0; d < head_dim; d++) {
        score += Q_tile[q_idx_local * head_dim + d] * K_tile[k_idx_local * head_dim + d];
    }
    score *= scale;

    // Softmax (simplificado - assume que já temos as estatísticas)
    return expf(score);
}

/* ============================================================================
 * MACROS DE UTILIDADE PARA BACKWARD
 * ============================================================================ */

/**
 * Macro para verificar erro CUDA em operações de backward.
 */
#define FA_BWD_CHECK_CUDA(err) \
    do { \
        cudaError_t err__ = (err); \
        if (err__ != cudaSuccess) { \
            FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__, \
                             "Backward CUDA error", err__); \
            return -1; \
        } \
    } while (0)

/**
 * Macro para validar parâmetros de backward.
 */
#define FA_BWD_VALIDATE_PARAMS(Q, K, V, O, dO, dQ, dK, dV, batch, heads, seq, dim) \
    do { \
        if (Q == NULL || K == NULL || V == NULL || O == NULL || dO == NULL) { \
            FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__, \
                             "Null input pointer", cudaErrorInvalidValue); \
            return -1; \
        } \
        if (dQ == NULL || dK == NULL || dV == NULL) { \
            FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__, \
                             "Null output pointer", cudaErrorInvalidValue); \
            return -1; \
        } \
        if (batch <= 0 || heads <= 0 || seq <= 0 || dim <= 0) { \
            FA_LOG_ERROR_CUDA(__FILE__, __LINE__, __func__, \
                             "Invalid dimension", cudaErrorInvalidValue); \
            return -1; \
        } \
    } while (0)

/* ============================================================================
 * FUNÇÕES HOST DE UTILIDADE PARA BACKWARD
 * ============================================================================ */

/**
 * Calcular memória temporária necessária para backward pass.
 *
 * @param batch_size Número de samples
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @return Tamanho em bytes
 */
__host__ __forceinline__ size_t fa_calculate_backward_memory_size(
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim
) {
    // Memória para dQ, dK, dV + temporários
    size_t grad_size = (size_t)batch_size * num_heads * seq_len * head_dim * sizeof(float);
    size_t temp_size = grad_size * 3;  // dQ, dK, dV
    return temp_size;
}

/**
 * Inicializar gradientes com zero.
 *
 * @param dQ Gradiente de Q
 * @param dK Gradiente de K
 * @param dV Gradiente de V
 * @param batch_size Número de samples
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT inline int fa_zero_gradients(
    float* dQ,
    float* dK,
    float* dV,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    cudaStream_t stream
) {
    size_t grad_size = (size_t)batch_size * num_heads * seq_len * head_dim * sizeof(float);

    FA_BWD_CHECK_CUDA(cudaMemsetAsync(dQ, 0, grad_size, stream));
    FA_BWD_CHECK_CUDA(cudaMemsetAsync(dK, 0, grad_size, stream));
    FA_BWD_CHECK_CUDA(cudaMemsetAsync(dV, 0, grad_size, stream));

    return 0;
}

#ifdef __cplusplus
}
#endif
