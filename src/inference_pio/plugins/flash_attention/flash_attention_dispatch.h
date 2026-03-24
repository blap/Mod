/**
 * Flash Attention Auto-Dispatch
 * Selecao automatica de kernels baseada na arquitetura GPU
 */

#pragma once
#include "flash_attention_arch.h"
#include "flash_attention_pascal.cu"
#include "flash_attention_hopper.cu"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    GPUArchitecture arch;
    int compute_capability;
    bool initialized;
} FlashAttentionDispatcher;

__host__ inline int flash_attention_dispatcher_init(FlashAttentionDispatcher* ctx) {
    if (!ctx) return -1;
    ctx->compute_capability = get_compute_capability();
    ctx->arch = detect_architecture();
    ctx->initialized = true;
    return 0;
}

__host__ inline int flash_attention_forward_dispatch(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    GPUArchitecture arch = detect_architecture();
    
    switch (arch) {
        case HOPPER:
        case BLACKWELL:
            return flash_attention_hopper_forward(Q, K, V, O,
                batch_size, num_heads, seq_len, head_dim, causal, stream);
        case PASCAL:
        case VOLTA:
        case AMPERE:
        default:
            return flash_attention_pascal_forward(Q, K, V, O,
                batch_size, num_heads, seq_len, head_dim, causal, stream);
    }
}

