#ifndef DECODER_LAYER_H
#define DECODER_LAYER_H

#include "../core/tensor.h"
#include "../nn/linear.h"
#include "../generation/kv_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Text Decoder Layer with Grouped Query Attention (GQA).
 *
 * Architecture (GLM-0.5B style):
 *   1. RMSNorm (input_layernorm)
 *   2. GQA: Q, K, V projections with different head counts
 *   3. Attention output projection
 *   4. RMSNorm (post_self_attn_layernorm)
 *   5. Residual connection
 *   6. RMSNorm (post_attention_layernorm)
 *   7. SwiGLU MLP (fused gate_up)
 *   8. Down projection
 *   9. RMSNorm (post_mlp_layernorm)
 *  10. Residual connection
 *
 * GQA config: 16 Q heads, 8 KV heads (repeat = 2), head_dim = 128.
 */
typedef struct {
    /* GQA Attention */
    LinearLayer* q_proj;  /* hidden_size -> hidden_size (16 heads) */
    LinearLayer* k_proj;  /* hidden_size -> hidden_size/2 (8 heads) */
    LinearLayer* v_proj;  /* hidden_size -> hidden_size/2 (8 heads) */
    LinearLayer* o_proj;  /* hidden_size -> hidden_size */
    /* 4 RMSNorms */
    bf16* input_layernorm_weight;
    bf16* post_self_attn_layernorm_weight;
    bf16* post_attention_layernorm_weight;
    bf16* post_mlp_layernorm_weight;
    /* SwiGLU MLP (fused gate_up) */
    LinearLayer* gate_up_proj;  /* hidden_size -> intermediate_size * 2 */
    LinearLayer* down_proj;     /* intermediate_size -> hidden_size */
    /* Config */
    int hidden_size;         /* 1536 */
    int num_heads;           /* 16 */
    int num_kv_heads;        /* 8 */
    int head_dim;            /* 128 */
    int intermediate_size;   /* 4608 */
    float rms_norm_eps;      /* 1e-05 */
} TextDecoderLayer;

/**
 * Create a Text Decoder Layer.
 */
TextDecoderLayer* decoder_layer_create(int hidden_size, int num_heads, int num_kv_heads,
                                        int head_dim, int intermediate_size, float rms_norm_eps);

/**
 * Forward pass through a single decoder layer.
 *
 * @param layer Decoder layer
 * @param hidden_states Input [seq_len, hidden_size]
 * @param attention_mask Optional mask [seq_len, seq_len] (NULL = no mask)
 * @param position_ids Optional position IDs for RoPE
 * @param seq_len Sequence length
 * @param out Output [seq_len, hidden_size] (pre-allocated)
 * @param kv_cache Optional KV cache (NULL = prefill mode, non-NULL = incremental)
 * @param layer_idx Layer index for KV cache lookup
 * @param is_incremental If 1, use KV cache for incremental generation; if 0, prefill mode
 */
void decoder_layer_forward(const TextDecoderLayer* layer, const Tensor* hidden_states,
                           const Tensor* attention_mask, const int* position_ids,
                           int seq_len, Tensor* out, KVCache* kv_cache, int layer_idx, int is_incremental);

/**
 * Free decoder layer.
 */
void decoder_layer_free(TextDecoderLayer* layer);

#ifdef __cplusplus
}
#endif

#endif // DECODER_LAYER_H
