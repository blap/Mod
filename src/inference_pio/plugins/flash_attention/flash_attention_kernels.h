/**
 * =============================================================================
 * FLASH ATTENTION - KERNEL DECLARATIONS
 * =============================================================================
 *
 * Header com declarações de todas as funções e kernels exportados
 * pelo módulo Flash Attention.
 *
 * Este arquivo fornece a interface pública para:
 * - Kernels CUDA (FA1, FA2, FA3, FA4)
 * - Wrappers host (Forward + Backward)
 * - Funções de utilidade
 * - Auto-dispatch baseado em arquitetura
 *
 * Uso:
 *   #include "flash_attention_kernels.h"
 *
 *   // Usar auto-dispatch
 *   flash_attention_forward(Q, K, V, O, batch, heads, seq_len, head_dim, causal, stream);
 *   flash_attention_backward(Q, K, V, O, dO, dQ, dK, dV, batch, heads, seq_len, head_dim, causal, stream);
 *
 *   // Ou usar versão específica
 *   flash_attention_v1_forward(...);
 *   flash_attention_v1_backward(...);
 *   flash_attention_v2_forward(...);
 *   flash_attention_v2_backward(...);
 *   flash_attention_v3_forward(...);
 *   flash_attention_v3_backward(...);
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-16
 * =============================================================================
 */

#pragma once

#include "flash_attention_common.h"
#include "flash_attention_backward_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * FLASH ATTENTION V1 - DECLARAÇÕES
 * ============================================================================ */

/**
 * Kernel CUDA Flash Attention V1.
 */
__global__ void flash_attention_v1_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ L,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale
);

/**
 * Wrapper host para Flash Attention V1 forward pass.
 * 
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param L Matriz log-sum-exp [batch, heads, seq_len] (opcional)
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_v1_forward(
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
 * Wrapper simplificado V1 sem log-sum-exp.
 */
__host__ FA_EXPORT int flash_attention_v1_forward_simple(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    cudaStream_t stream
);  // Wrapper sem L, causal=False, sliding_window=0, sparsity=0

/* ============================================================================
 * FLASH ATTENTION V2 - DECLARAÇÕES
 * ============================================================================ */

/**
 * Kernel CUDA Flash Attention V2.
 */
__global__ void flash_attention_v2_kernel(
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
);

/**
 * Kernel CUDA Flash Attention V2 com causal mask otimizado.
 */
__global__ void flash_attention_v2_kernel_causal_optimized(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale
);

/**
 * Wrapper host para Flash Attention V2 forward pass.
 */
__host__ FA_EXPORT int flash_attention_v2_forward(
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

/* ============================================================================
 * FLASH ATTENTION V3 - DECLARAÇÕES
 * ============================================================================ */

/**
 * Kernel CUDA Flash Attention V3 com warp specialization.
 */
__global__ void flash_attention_v3_kernel(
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
);

/**
 * Kernel CUDA Flash Attention V3 para MQA/GQA.
 */
__global__ void flash_attention_v3_mqa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
);

/**
 * Wrapper host para Flash Attention V3 forward pass.
 */
__host__ FA_EXPORT int flash_attention_v3_forward(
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
 * Wrapper host para Flash Attention V3 com MQA/GQA.
 */
__host__ FA_EXPORT int flash_attention_v3_mqa_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
);

/* ============================================================================
 * FLASH ATTENTION V1 - BACKWARD DECLARATIONS
 * ============================================================================ */

/**
 * Kernel CUDA Flash Attention V1 Backward.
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
);

/**
 * Wrapper host para Flash Attention V1 backward pass.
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
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param stream CUDA stream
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
);

/**
 * Wrapper simplificado V1 backward sem causal mask.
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
);

/**
 * Computar D = dO * O (element-wise) para V1 backward.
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
);

/**
 * Re-computar attention matrix P para V1 backward.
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
);

/* ============================================================================
 * FLASH ATTENTION V2 - BACKWARD DECLARATIONS
 * ============================================================================ */

/**
 * Kernel CUDA Flash Attention V2 Backward.
 */
__global__ void flash_attention_v2_backward_kernel(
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
);

/**
 * Kernel CUDA Flash Attention V2 Backward com causal mask otimizado.
 */
__global__ void flash_attention_v2_backward_causal_optimized_kernel(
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
    float scale
);

/**
 * Wrapper host para Flash Attention V2 backward pass.
 */
__host__ FA_EXPORT int flash_attention_v2_backward(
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
 * Wrapper simplificado V2 backward sem causal mask.
 */
__host__ FA_EXPORT int flash_attention_v2_backward_simple(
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
);

/* ============================================================================
 * FLASH ATTENTION V3 - BACKWARD DECLARATIONS
 * ============================================================================ */

/**
 * Kernel CUDA Flash Attention V3 Backward com warp specialization.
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
);

/**
 * Kernel CUDA Flash Attention V3 Backward para MQA/GQA.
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
);

/**
 * Wrapper host para Flash Attention V3 backward pass.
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
);

/**
 * Wrapper host para Flash Attention V3 backward com MQA/GQA.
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
);

/**
 * Wrapper simplificado V3 backward sem causal mask.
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
);

/* ============================================================================
 * FLASH ATTENTION V4 - DECLARAÇÕES (PLACEHOLDER)
 * ============================================================================ */

/**
 * Kernel CUDA Flash Attention V4 (placeholder).
 */
__global__ void flash_attention_v4_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal,
    const FA4Config* config
);

/**
 * Wrapper host para Flash Attention V4 forward pass (placeholder).
 */
__host__ FA_EXPORT int flash_attention_v4_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    const FA4Config* config,
    cudaStream_t stream
);

/**
 * Verificar suporte a V4.
 */
__host__ FA_EXPORT bool fa4_is_supported(void);

/**
 * Obter status do V4.
 */
__host__ FA_EXPORT const char* fa4_get_status(void);

/* ============================================================================
 * AUTO-DISPATCH - SELEÇÃO AUTOMÁTICA DE VERSÃO
 * ============================================================================ */

/**
 * Contexto para auto-dispatch.
 */
typedef struct {
    FlashAttentionVersion selected_version;
    int compute_capability;
    bool initialized;
} FlashAttentionContext;

/**
 * Inicializar contexto de auto-dispatch.
 * 
 * Detecta automaticamente a melhor versão baseada na arquitetura GPU.
 * 
 * @param ctx Contexto para inicializar
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_init(FlashAttentionContext* ctx);

/**
 * Finalizar contexto.
 */
__host__ FA_EXPORT void flash_attention_shutdown(FlashAttentionContext* ctx);

/**
 * Wrapper unificado com auto-dispatch.
 * 
 * Seleciona automaticamente a melhor versão baseada na arquitetura GPU
 * e nos parâmetros fornecidos.
 * 
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_forward(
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
 * Wrapper unificado com MQA/GQA e auto-dispatch.
 */
__host__ FA_EXPORT int flash_attention_mqa_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
);

/* ============================================================================
 * AUTO-DISPATCH - BACKWARD PASS
 * ============================================================================ */

/**
 * Wrapper unificado de backward pass com auto-dispatch.
 *
 * Seleciona automaticamente a melhor versão baseada na arquitetura GPU
 * e nos parâmetros fornecidos.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída do forward
 * @param dO Gradiente de O
 * @param dQ Gradiente de Q (output)
 * @param dK Gradiente de K (output)
 * @param dV Gradiente de V (output)
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_backward(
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
 * Wrapper unificado de backward pass com MQA/GQA e auto-dispatch.
 */
__host__ FA_EXPORT int flash_attention_mqa_backward(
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
);

/**
 * Obter versão selecionada pelo auto-dispatch.
 */
__host__ FA_EXPORT FlashAttentionVersion flash_attention_get_version(
    const FlashAttentionContext* ctx
);

/**
 * Obter string descritiva da versão.
 */
__host__ FA_EXPORT const char* flash_attention_get_version_string(
    FlashAttentionVersion version
);

/**
 * Obter informações do módulo.
 */
__host__ FA_EXPORT int flash_attention_get_info(
    char* buffer,
    int buffer_size
);

/* ============================================================================
 * FUNÇÕES DE UTILIDADE
 * ============================================================================ */

/**
 * Calcular memória necessária para forward pass.
 * 
 * @param batch_size Número de samples
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @return Tamanho em bytes
 */
__host__ __forceinline__ size_t flash_attention_calculate_memory_size(
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim
) {
    return (size_t)batch_size * num_heads * seq_len * head_dim * sizeof(float);
}

/**
 * Calcular scale factor.
 */
__host__ __forceinline__ float flash_attention_calculate_scale(int head_dim) {
    return 1.0f / sqrtf((float)head_dim);
}

/**
 * Validar parâmetros de entrada.
 */
__host__ __forceinline__ int flash_attention_validate_params(
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim
) {
    if (batch_size <= 0 || num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return -1;
    }
    if (head_dim > FA_MAX_HEAD_DIM) {
        return -1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif
