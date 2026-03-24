/**
 * =============================================================================
 * FLASH ATTENTION INTEGRATED - HEADER COMUM
 * =============================================================================
 *
 * Header comum para todas as versões integradas do Flash Attention
 * (V1 Integrated, V2 Integrated, V3 Integrated).
 *
 * Declarações de funções exportadas para as DLLs das 3 versões integradas.
 *
 * Arquiteturas suportadas: sm_61, sm_75, sm_80, sm_86
 * CUDA: 12.9+
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-20
 * =============================================================================
 */

#pragma once

#include <cuda_runtime.h>
#include "flash_attention_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * FLASH ATTENTION V1 INTEGRATED - 8 OTIMIZAÇÕES BÁSICAS
 * ============================================================================ */

/**
 * V1 Integrated Forward - 8 otimizações básicas
 * Otimizações: 1-5, 11-15, 19-20
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v1_integrated_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* L,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    int sliding_window_size,
    int sparsity_pattern,
    cudaStream_t stream
);

/**
 * V1 Integrated Backward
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
);

/* ============================================================================
 * FLASH ATTENTION V2 INTEGRATED - 15 OTIMIZAÇÕES INTERMEDIÁRIAS
 * ============================================================================ */

/**
 * V2 Integrated Forward - 15 otimizações intermediárias
 * Otimizações: 1-10, 11-15, 19-20
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v2_integrated_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* L,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    int sliding_window_size,
    int sparsity_pattern,
    cudaStream_t stream
);

/**
 * V2 Integrated Forward com GQA/MQA
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v2_integrated_forward_gqa(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* L,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    bool causal,
    int sliding_window_size,
    int sparsity_pattern,
    const int* selected_indices,
    int num_selected,
    bool use_sparse,
    cudaStream_t stream
);

/**
 * V2 Integrated Backward
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v2_integrated_backward(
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
);

/* ============================================================================
 * FLASH ATTENTION V3 INTEGRATED - 20 OTIMIZAÇÕES AVANÇADAS
 * ============================================================================ */

/**
 * V3 Integrated Forward - 20 otimizações avançadas
 * Otimizações: 1-20 (todas)
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v3_integrated_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* L,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    int sliding_window_size,
    int sparsity_pattern,
    cudaStream_t stream
);

/**
 * V3 Integrated Forward com GQA/MQA
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v3_integrated_forward_gqa(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* L,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    bool causal,
    int sliding_window_size,
    int sparsity_pattern,
    const int* selected_indices,
    int num_selected,
    bool use_sparse,
    bool enable_child_launch,
    cudaStream_t stream
);

/**
 * V3 Integrated Forward com textura
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v3_integrated_forward_texture(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
);

/**
 * V3 Integrated Backward
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v3_integrated_backward(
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
);

/**
 * V3 Bind Textures (para otimização 13, 18)
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v3_bind_textures(
    const float* K,
    const float* V,
    int seq_len,
    int head_dim
);

/**
 * V3 Unbind Textures
 */
extern "C" __host__ __declspec(dllexport) int flash_attention_v3_unbind_textures();

/* ============================================================================
 * TABELA RESUMO DE OTIMIZAÇÕES POR VERSÃO
 * ============================================================================
 *
 * | #  | Otimização                  | V1 | V2 | V3 |
 * |----|-----------------------------|----|----|----|
 * | 1  | Persistent threads          | ✓  | ✓  | ✓  |
 * | 2  | Grid-Stride Loop            | ✓  | ✓  | ✓  |
 * | 3  | L1 Cache Hint (__ldg)       | ✓  | ✓  | ✓  |
 * | 4  | Hierarchical Attention      | ✓  | ✓  | ✓  |
 * | 5  | Chunked KV Cache            | ✓  | ✓  | ✓  |
 * | 6  | Learned Sparse Attention    |    | ✓  | ✓  |
 * | 7  | Recurrent Attention         |    | ✓  | ✓  |
 * | 8  | Linear Attention            |    | ✓  | ✓  |
 * | 9  | FA-2 2-Pass                 |    | ✓  | ✓  |
 * | 10 | MQA/GQA                     |    | ✓  | ✓  |
 * | 11 | Register optimization       | ✓  | ✓  | ✓  |
 * | 12 | Loop unrolling + FP16 TC    | ✓  | ✓  | ✓  |
 * | 13 | Shared memory banking       | ✓  | ✓  | ✓  |
 * | 14 | Constant memory             | ✓  | ✓  | ✓  |
 * | 15 | Grid-Stride Loop            | ✓  | ✓  | ✓  |
 * | 16 | Cooperative Groups          |    |    | ✓  |
 * | 17 | Device-Side Launch          |    |    | ✓  |
 * | 18 | Texture Memory (K/V)        |    |    | ✓  |
 * | 19 | L1 Cache Hint               | ✓  | ✓  | ✓  |
 * | 20 | Shared Memory Banking       | ✓  | ✓  | ✓  |
 * |----|-----------------------------|----|----|----|
 * | Total                            | 8  | 15 | 20 |
 *
 * ============================================================================
 */

#ifdef __cplusplus
}
#endif
