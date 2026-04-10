#include "text_model.h"
#include "../math/layernorm.h"
#include <stdlib.h>
#include <string.h>

TextModel* text_model_create(int vocab_size, int hidden_size, int num_layers,
                              int num_heads, int num_kv_heads, int intermediate_size,
                              const int* mrope_section, float rope_theta, float rms_norm_eps) {
    if (num_layers > 16) return NULL;

    TextModel* model = (TextModel*)calloc(1, sizeof(TextModel));
    if (!model) return NULL;

    model->vocab_size = vocab_size;
    model->hidden_size = hidden_size;
    model->num_layers = num_layers;
    model->num_heads = num_heads;
    model->num_kv_heads = num_kv_heads;
    model->head_dim = hidden_size / num_heads;
    model->intermediate_size = intermediate_size;
    model->rope_theta = rope_theta;
    model->rms_norm_eps = rms_norm_eps;

    if (mrope_section) {
        memcpy(model->mrope_section, mrope_section, 3 * sizeof(int));
    }

    /* Token embedding table */
    int embed_shape[] = {vocab_size, hidden_size};
    model->embed_tokens = tensor_create(2, embed_shape);
    if (!model->embed_tokens) {
        text_model_free(model);
        return NULL;
    }

    /* Decoder layers */
    for (int i = 0; i < num_layers; i++) {
        model->layers[i] = decoder_layer_create(hidden_size, num_heads, num_kv_heads,
                                                 intermediate_size, rms_norm_eps);
        if (!model->layers[i]) {
            text_model_free(model);
            return NULL;
        }
    }

    /* Final LayerNorm */
    model->final_layernorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    if (!model->final_layernorm_weight) {
        text_model_free(model);
        return NULL;
    }
    for (int i = 0; i < hidden_size; i++) {
        model->final_layernorm_weight[i] = bf16_from_fp32(1.0f);
    }

    /* LM Head */
    model->lm_head = lm_head_create(hidden_size, vocab_size);
    if (!model->lm_head) {
        text_model_free(model);
        return NULL;
    }

    return model;
}

void text_model_forward(const TextModel* model, const int* input_ids, int seq_len,
                        Tensor* logits, const int* position_ids_3d) {
    if (!model || !input_ids || !logits) return;

    int hs = model->hidden_size;
    (void)position_ids_3d;  /* RoPE aplicado internamente nas camadas */

    /* 1. Token Embedding: lookup each token_id in embed_tokens */
    bf16* hidden = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
    if (!hidden) return;

    for (int i = 0; i < seq_len; i++) {
        int token_id = input_ids[i];
        if (token_id >= 0 && token_id < model->vocab_size) {
            memcpy(&hidden[i * hs], &model->embed_tokens->data[token_id * hs],
                   hs * sizeof(bf16));
        }
    }

    /* 2. Decoder layers */
    bf16* prev_hidden = hidden;
    for (int i = 0; i < model->num_layers; i++) {
        bf16* next_hidden = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
        if (!next_hidden) { free(prev_hidden != hidden ? prev_hidden : NULL); free(hidden); return; }

        Tensor input_t;
        input_t.data = prev_hidden;
        input_t.shape = (int[]){seq_len, hs};
        input_t.ndim = 2;
        input_t.size = (size_t)seq_len * hs;
        input_t.owns_data = 0;
        input_t.strides = NULL;

        Tensor output_t;
        output_t.data = next_hidden;
        output_t.shape = (int[]){seq_len, hs};
        output_t.ndim = 2;
        output_t.size = (size_t)seq_len * hs;
        output_t.owns_data = 0;
        output_t.strides = NULL;

        decoder_layer_forward(model->layers[i], &input_t, NULL, NULL, seq_len, &output_t);

        if (prev_hidden != hidden) free(prev_hidden);
        prev_hidden = next_hidden;
    }

    /* 3. Final LayerNorm */
    bf16* normed = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
    if (!normed) { if (prev_hidden != hidden) free(prev_hidden); free(hidden); return; }
    rmsnorm_batch(normed, prev_hidden, model->final_layernorm_weight, seq_len, hs, model->rms_norm_eps);

    /* 4. LM Head: [seq_len, hs] -> [seq_len, vocab_size] */
    Tensor normed_t;
    normed_t.data = normed;
    normed_t.shape = (int[]){seq_len, hs};
    normed_t.ndim = 2;
    normed_t.size = (size_t)seq_len * hs;
    normed_t.owns_data = 0;
    normed_t.strides = NULL;

    lm_head_forward(model->lm_head, &normed_t, logits);

    /* Cleanup */
    if (prev_hidden != hidden) free(prev_hidden);
    free(hidden);
    free(normed);
}

void text_model_free(TextModel* model) {
    if (!model) return;
    tensor_free(model->embed_tokens);
    for (int i = 0; i < model->num_layers; i++) {
        decoder_layer_free(model->layers[i]);
    }
    free(model->final_layernorm_weight);
    lm_head_free(model->lm_head);
    free(model);
}
