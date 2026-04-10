#ifndef VISION_BLOCK_H
#define VISION_BLOCK_H

#include "../core/tensor.h"
#include "../nn/linear.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Vision Transformer Block (CogViT).
 *
 * Architecture: Pre-norm -> Attention -> Residual -> Pre-norm -> MLP(SwiGLU) -> Residual
 *
 * Attention uses multi-head self-attention with per-head Q/K RMSNorm.
 * MLP uses SwiGLU activation: SiLU(gate) * up, then down projection.
 */
typedef struct {
    /* Attention */
    LinearLayer* qkv_fused;   /* hidden_size -> hidden_size * 3 (Q, K, V fused) */
    LinearLayer* attn_proj;   /* hidden_size -> hidden_size */
    /* Per-head Q/K RMSNorm weights */
    bf16* q_rmsnorm_weight;   /* [num_heads * head_dim] */
    bf16* k_rmsnorm_weight;   /* [num_heads * head_dim] */
    /* MLP (SwiGLU) */
    LinearLayer* mlp_gate;    /* hidden_size -> intermediate_size */
    LinearLayer* mlp_up;      /* hidden_size -> intermediate_size */
    LinearLayer* mlp_down;    /* intermediate_size -> hidden_size */
    /* LayerNorms */
    bf16* norm1_weight;       /* before attention */
    bf16* norm2_weight;       /* before MLP */
    /* Config */
    int hidden_size;          /* 1024 */
    int num_heads;            /* 16 */
    int head_dim;             /* 64 */
    int intermediate_size;    /* 4096 */
    float rms_norm_eps;       /* 1e-05 */
    int attention_bias;       /* 1 for vision encoder */
} VisionBlock;

/**
 * Create a Vision Transformer Block.
 *
 * @param hidden_size Hidden dimension (typically 1024)
 * @param num_heads Number of attention heads (typically 16)
 * @param intermediate_size MLP intermediate dimension (typically 4096)
 * @param attention_bias Whether attention layers use bias
 * @param rms_norm_eps Epsilon for RMSNorm
 * @return Newly allocated VisionBlock, or NULL on failure
 */
VisionBlock* vision_block_create(int hidden_size, int num_heads, int intermediate_size,
                                  int attention_bias, float rms_norm_eps);

/**
 * Forward pass through a single Vision Block.
 *
 * @param block VisionBlock module
 * @param x Input tensor [seq_len, hidden_size]
 * @param pos_ids Position IDs for RoPE (may be NULL if not applied)
 * @param seq_len Sequence length
 * @param out Output tensor [seq_len, hidden_size] (pre-allocated)
 */
void vision_block_forward(const VisionBlock* block, const Tensor* x,
                          const float* pos_ids, int seq_len, Tensor* out);

/**
 * Load weights into the vision block from raw bf16 arrays.
 */
void vision_block_load_weights(VisionBlock* block,
                                const bf16* qkv_w, const bf16* qkv_b,
                                const bf16* proj_w, const bf16* proj_b,
                                const bf16* q_rms, const bf16* k_rms,
                                const bf16* norm1, const bf16* norm2,
                                const bf16* mlp_gate_w, const bf16* mlp_gate_b,
                                const bf16* mlp_up_w, const bf16* mlp_up_b,
                                const bf16* mlp_down_w, const bf16* mlp_down_b);

/**
 * Free VisionBlock and its resources.
 */
void vision_block_free(VisionBlock* block);

#ifdef __cplusplus
}
#endif

#endif // VISION_BLOCK_H
