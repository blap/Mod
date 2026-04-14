#ifndef TEXT_MODEL_H
#define TEXT_MODEL_H

#include "../core/tensor.h"
#include "decoder_layer.h"
#include "lm_head.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Text Decoder completo (GLM-0.5B style).
 *
 * Pipeline:
 * 1. Token Embedding: [input_ids] -> [seq_len, hidden_size]
 * 2. 16x Decoder Layers with GQA
 * 3. Final LayerNorm
 * 4. LM Head: [seq_len, hidden_size] -> [seq_len, vocab_size]
 */
typedef struct {
    Tensor* embed_tokens;  /* [vocab_size, hidden_size] */
    TextDecoderLayer* layers[16];
    bf16* final_layernorm_weight;
    LMHead* lm_head;
    /* Config */
    int vocab_size;          /* 59392 */
    int hidden_size;         /* 1536 */
    int num_layers;          /* 16 */
    int num_heads;           /* 16 */
    int num_kv_heads;        /* 8 */
    int head_dim;            /* 128 */
    int intermediate_size;   /* 4608 */
    int mrope_section[3];    /* [16, 24, 24] */
    float rope_theta;        /* 10000 */
    float rms_norm_eps;      /* 1e-05 */
} TextModel;

/**
 * Create the full Text Model.
 */
TextModel* text_model_create(int vocab_size, int hidden_size, int num_layers,
                              int num_heads, int num_kv_heads, int intermediate_size,
                              const int* mrope_section, float rope_theta, float rms_norm_eps);

/**
 * Forward pass: token IDs -> logits.
 *
 * @param model TextModel
 * @param input_ids Input token IDs [seq_len]
 * @param seq_len Sequence length
 * @param logits Output logits [seq_len, vocab_size] (pre-allocated)
 * @param position_ids_3d Optional 3D position IDs for M-RoPE
 * @param kv_cache Optional KV cache (NULL = prefill mode, non-NULL = incremental)
 * @param is_incremental If 1, use KV cache for incremental generation; if 0, prefill mode
 */
void text_model_forward(const TextModel* model, const int* input_ids, int seq_len,
                        Tensor* logits, const int* position_ids_3d,
                        KVCache* kv_cache, int is_incremental);

/* Forward with pre-computed embeddings (for vision-language models) */
void text_model_forward_with_embeds(const TextModel* model, const bf16* inputs_embeds, int seq_len,
                        Tensor* logits, const int* position_ids_3d,
                        KVCache* kv_cache, int is_incremental);

/**
 * Free TextModel.
 */
void text_model_free(TextModel* model);

#ifdef __cplusplus
}
#endif

#endif // TEXT_MODEL_H
