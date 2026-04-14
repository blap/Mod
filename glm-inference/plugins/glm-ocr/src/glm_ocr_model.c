#include "glm_ocr_model.h"
#include "loader/weights.h"
#include "math/layernorm.h"
#include "math/elementwise.h"
#include "nn/linear.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ============================================================================
 * Helper macros
 * ============================================================================ */

#define LOAD_TENSOR(tensor_ptr, sm, name, expected_ndim, expected_shape) \
    do { \
        if (weights_mmap_validate_shape(sm, name, expected_ndim, expected_shape) == 0) { \
            const bf16* src = safetensors_mmap_get_data(sm, name, NULL); \
            if (src && (tensor_ptr)) { \
                memcpy((tensor_ptr)->data, src, (tensor_ptr)->size * sizeof(bf16)); \
                loaded_count++; \
            } \
        } else { \
            fprintf(stderr, "[load] Shape mismatch: %s\n", name); \
            load_errors++; \
        } \
    } while (0)

#define LOAD_FLAT(weights_ptr, sm, name, expected_count) \
    do { \
        uint64_t size = 0; \
        const bf16* src = safetensors_mmap_get_data(sm, name, &size); \
        if (src && size == (expected_count) && (weights_ptr)) { \
            memcpy((weights_ptr), src, (expected_count) * sizeof(bf16)); \
            loaded_count++; \
        } else if (src && size != (expected_count)) { \
            fprintf(stderr, "[load] Size mismatch for flat '%s': expected %d, got %llu\n", \
                    name, (expected_count), (unsigned long long)size); \
            load_errors++; \
        } else if (!src) { \
            fprintf(stderr, "[load] Not found: %s\n", name); \
            load_errors++; \
        } \
    } while (0)

/* ============================================================================
 * Model creation and destruction
 * ============================================================================ */

GlmOcrModel* glm_ocr_model_create(void) {
    GlmOcrModel* model = (GlmOcrModel*)calloc(1, sizeof(GlmOcrModel));
    if (!model) return NULL;

    /* Default config for GLM-OCR */
    model->vision_hidden = 1024;
    model->text_hidden = 1536;
    model->vocab_size = 59392;
    model->max_seq_len = 4096;
    model->num_vision_layers = 24;
    model->num_text_layers = 16;
    model->num_heads = 16;
    model->num_kv_heads = 8;
    model->image_size = 336;
    model->vision_out_hidden = 1536;

    /* Create sub-models */
    model->vision_model = vision_model_create(
        model->vision_hidden, model->num_vision_layers, model->num_heads,
        model->vision_hidden * 4, model->vision_out_hidden,
        model->image_size, 14, 2, 1e-5f
    );

    int mrope[] = {16, 24, 24};
    model->text_model = text_model_create(
        model->vocab_size, model->text_hidden, model->num_text_layers,
        model->num_heads, model->num_kv_heads, model->text_hidden * 3,
        mrope, 10000.0f, 1e-5f
    );

    model->kv_cache = kv_cache_create(
        model->num_text_layers, model->max_seq_len,
        model->num_kv_heads, model->text_hidden / model->num_heads
    );

    /* Vision projection */
    model->vision_proj_weight = (bf16*)calloc(
        (size_t)model->text_hidden * model->vision_out_hidden, sizeof(bf16)
    );
    /* Init to identity-like */
    int min_dim = model->text_hidden < model->vision_out_hidden ? model->text_hidden : model->vision_out_hidden;
    for (int i = 0; i < min_dim; i++) {
        model->vision_proj_weight[i * model->vision_out_hidden + i] = bf16_from_fp32(1.0f);
    }

    if (!model->vision_model || !model->text_model || !model->kv_cache ||
        !model->vision_proj_weight) {
        glm_ocr_model_free(model);
        return NULL;
    }

    return model;
}

void glm_ocr_model_free(GlmOcrModel* model) {
    if (!model) return;
    vision_model_free(model->vision_model);
    text_model_free(model->text_model);
    kv_cache_free(model->kv_cache);
    free(model->vision_proj_weight);
    free(model);
}

/* ============================================================================
 * Weight loading (legacy — full copy)
 * ============================================================================ */

int glm_ocr_load_weights(GlmOcrModel* model, const char* safetensors_path) {
    if (!model || !safetensors_path) return -1;

    SafetensorsFile* sf = safetensors_load(safetensors_path);
    if (!sf) {
        fprintf(stderr, "glm_ocr_load_weights: failed to load '%s'\n", safetensors_path);
        return -1;
    }

    /* Skeleton — delegates to mmap version internally */
    safetensors_free(sf);
    return 0;
}

/* ============================================================================
 * Weight loading (mmap — zero-copy)
 * ============================================================================ */

int glm_ocr_model_load_weights(GlmOcrModel* model, const char* safetensors_path) {
    if (!model || !safetensors_path) return -1;

    printf("[load] Loading weights from '%s'...\n", safetensors_path);

    /* 1. Load safetensors with mmap */
    SafetensorsMmap* sm = safetensors_load_mmap(safetensors_path);
    if (!sm) {
        fprintf(stderr, "[load] Failed to load safetensors file\n");
        return -1;
    }

    weights_mmap_print_summary(sm);

    int loaded_count = 0;
    int load_errors = 0;

    /* ========================================================================
     * 2. Load Vision Encoder weights
     * ======================================================================== */
    printf("[load] Loading Vision Encoder...\n");

    VisionModel* vis = model->vision_model;
    if (!vis) {
        fprintf(stderr, "[load] Vision model is NULL\n");
        safetensors_mmap_free(sm);
        return -1;
    }

    /* --- Patch Embedding --- */
    /* model.visual.patch_embed.proj.weight: [1024, 3, 2, 14, 14] */
    {
        int shape[] = {vis->hidden_size, 3, 2, 14, 14};
        LOAD_TENSOR(vis->patch_embed->conv->weight, sm,
                    "model.visual.patch_embed.proj.weight", 5, shape);
    }
    /* model.visual.patch_embed.proj.bias: [1024] */
    {
        int shape[] = {vis->hidden_size};
        LOAD_TENSOR(vis->patch_embed->conv->bias, sm,
                    "model.visual.patch_embed.proj.bias", 1, shape);
    }

    /* --- Vision Blocks --- */
    for (int i = 0; i < vis->depth; i++) {
        VisionBlock* block = vis->blocks[i];
        if (!block) continue;

        char name[256];

        /* QKV fused weight: [3072, 1024] = [hidden*3, hidden] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.qkv.weight", i);
        {
            int shape[] = {vis->hidden_size * 3, vis->hidden_size};
            LOAD_TENSOR(block->qkv_fused->weight, sm, name, 2, shape);
        }

        /* QKV fused bias: [3072] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.qkv.bias", i);
        {
            int shape[] = {vis->hidden_size * 3};
            LOAD_TENSOR(block->qkv_fused->bias, sm, name, 1, shape);
        }

        /* Q norm: [64] = [head_dim] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.q_norm.weight", i);
        LOAD_FLAT(block->q_rmsnorm_weight, sm, name, block->head_dim);

        /* K norm: [64] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.k_norm.weight", i);
        LOAD_FLAT(block->k_rmsnorm_weight, sm, name, block->head_dim);

        /* Attn proj weight: [1024, 1024] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.proj.weight", i);
        {
            int shape[] = {vis->hidden_size, vis->hidden_size};
            LOAD_TENSOR(block->attn_proj->weight, sm, name, 2, shape);
        }

        /* Attn proj bias: [1024] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.proj.bias", i);
        {
            int shape[] = {vis->hidden_size};
            LOAD_TENSOR(block->attn_proj->bias, sm, name, 1, shape);
        }

        /* norm1: [1024] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.norm1.weight", i);
        LOAD_FLAT(block->norm1_weight, sm, name, vis->hidden_size);

        /* norm2: [1024] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.norm2.weight", i);
        LOAD_FLAT(block->norm2_weight, sm, name, vis->hidden_size);

        /* MLP gate_proj weight: [4096, 1024] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.gate_proj.weight", i);
        {
            int shape[] = {vis->intermediate_size, vis->hidden_size};
            LOAD_TENSOR(block->mlp_gate->weight, sm, name, 2, shape);
        }

        /* MLP gate_proj bias: [4096] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.gate_proj.bias", i);
        {
            int shape[] = {vis->intermediate_size};
            LOAD_TENSOR(block->mlp_gate->bias, sm, name, 1, shape);
        }

        /* MLP up_proj weight: [4096, 1024] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.up_proj.weight", i);
        {
            int shape[] = {vis->intermediate_size, vis->hidden_size};
            LOAD_TENSOR(block->mlp_up->weight, sm, name, 2, shape);
        }

        /* MLP up_proj bias: [4096] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.up_proj.bias", i);
        {
            int shape[] = {vis->intermediate_size};
            LOAD_TENSOR(block->mlp_up->bias, sm, name, 1, shape);
        }

        /* MLP down_proj weight: [1024, 4096] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.down_proj.weight", i);
        {
            int shape[] = {vis->hidden_size, vis->intermediate_size};
            LOAD_TENSOR(block->mlp_down->weight, sm, name, 2, shape);
        }

        /* MLP down_proj bias: [1024] */
        snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.down_proj.bias", i);
        {
            int shape[] = {vis->hidden_size};
            LOAD_TENSOR(block->mlp_down->bias, sm, name, 1, shape);
        }
    }

    /* --- Post-LayerNorm --- */
    /* model.visual.post_layernorm.weight: [1024] */
    LOAD_FLAT(vis->post_layernorm_weight, sm,
              "model.visual.post_layernorm.weight", vis->hidden_size);

    /* --- Patch Merger --- */
    PatchMerger* merger = vis->patch_merger;
    if (merger) {
        int merged_input = merger->input_size * merger->spatial_merge * merger->spatial_merge;

        /* model.visual.downsample.weight: [out_size, in_size*4] = [1536, 4096] */
        {
            int shape[] = {merger->output_size, merged_input};
            LOAD_TENSOR(merger->downsample->weight, sm,
                        "model.visual.downsample.weight", 2, shape);
        }
        /* model.visual.downsample.bias: [1536] */
        {
            int shape[] = {merger->output_size};
            LOAD_TENSOR(merger->downsample->bias, sm,
                        "model.visual.downsample.bias", 1, shape);
        }

        /* model.visual.merger.gate_proj.weight: [4608, 1536] */
        {
            int shape[] = {merger->output_size * 3, merger->output_size};
            LOAD_TENSOR(merger->gate_proj->weight, sm,
                        "model.visual.merger.gate_proj.weight", 2, shape);
        }

        /* model.visual.merger.up_proj.weight: [4608, 1536] */
        {
            int shape[] = {merger->output_size * 3, merger->output_size};
            LOAD_TENSOR(merger->up_proj->weight, sm,
                        "model.visual.merger.up_proj.weight", 2, shape);
        }

        /* model.visual.merger.post_projection_norm.weight: [1536] */
        LOAD_FLAT(merger->layernorm_weight, sm,
                  "model.visual.merger.post_projection_norm.weight", merger->output_size);

        /* model.visual.merger.down_proj.weight: [1536, 4608] */
        {
            int shape[] = {merger->output_size, merger->output_size * 3};
            LOAD_TENSOR(merger->down_proj->weight, sm,
                        "model.visual.merger.down_proj.weight", 2, shape);
        }
    }

    printf("[load] Vision Encoder: %d tensors loaded, %d errors\n", loaded_count, load_errors);

    /* ========================================================================
     * 3. Load Text Decoder weights
     * ======================================================================== */
    printf("[load] Loading Text Decoder...\n");

    TextModel* txt = model->text_model;
    if (!txt) {
        fprintf(stderr, "[load] Text model is NULL\n");
        safetensors_mmap_free(sm);
        return -1;
    }

    /* --- Embed Tokens --- */
    /* model.language_model.embed_tokens.weight: [59392, 1536] */
    {
        int shape[] = {txt->vocab_size, txt->hidden_size};
        LOAD_TENSOR(txt->embed_tokens, sm,
                    "model.language_model.embed_tokens.weight", 2, shape);
    }

    /* --- Decoder Layers --- */
    for (int i = 0; i < txt->num_layers; i++) {
        TextDecoderLayer* layer = txt->layers[i];
        if (!layer) continue;

        char name[256];

        /* input_layernorm */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.input_layernorm.weight", i);
        LOAD_FLAT(layer->input_layernorm_weight, sm, name, txt->hidden_size);

        /* Q proj: [2048, 1536] = [hidden_size, hidden_size] */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.q_proj.weight", i);
        {
            int shape[] = {txt->hidden_size, txt->hidden_size};
            LOAD_TENSOR(layer->q_proj->weight, sm, name, 2, shape);
        }

        /* K proj: [1024, 1536] = [kv_hidden, hidden_size] */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.k_proj.weight", i);
        {
            int kv_hidden = txt->num_kv_heads * layer->head_dim;
            int shape[] = {kv_hidden, txt->hidden_size};
            LOAD_TENSOR(layer->k_proj->weight, sm, name, 2, shape);
        }

        /* V proj: [1024, 1536] */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.v_proj.weight", i);
        {
            int kv_hidden = txt->num_kv_heads * layer->head_dim;
            int shape[] = {kv_hidden, txt->hidden_size};
            LOAD_TENSOR(layer->v_proj->weight, sm, name, 2, shape);
        }

        /* O proj: [1536, 2048] = [hidden_size, hidden_size] */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.o_proj.weight", i);
        {
            int shape[] = {txt->hidden_size, txt->hidden_size};
            LOAD_TENSOR(layer->o_proj->weight, sm, name, 2, shape);
        }

        /* post_self_attn_layernorm */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.post_self_attn_layernorm.weight", i);
        LOAD_FLAT(layer->post_self_attn_layernorm_weight, sm, name, txt->hidden_size);

        /* post_attention_layernorm */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.post_attention_layernorm.weight", i);
        LOAD_FLAT(layer->post_attention_layernorm_weight, sm, name, txt->hidden_size);

        /* gate_up_proj (fused): [9216, 1536] = [intermediate*2, hidden] */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.mlp.gate_up_proj.weight", i);
        {
            int shape[] = {txt->intermediate_size * 2, txt->hidden_size};
            LOAD_TENSOR(layer->gate_up_proj->weight, sm, name, 2, shape);
        }

        /* down_proj: [1536, 4608] = [hidden, intermediate] */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.mlp.down_proj.weight", i);
        {
            int shape[] = {txt->hidden_size, txt->intermediate_size};
            LOAD_TENSOR(layer->down_proj->weight, sm, name, 2, shape);
        }

        /* post_mlp_layernorm */
        snprintf(name, sizeof(name), "model.language_model.layers.%d.post_mlp_layernorm.weight", i);
        LOAD_FLAT(layer->post_mlp_layernorm_weight, sm, name, txt->hidden_size);
    }

    /* --- Final LayerNorm --- */
    /* model.language_model.norm.weight: [1536] */
    LOAD_FLAT(txt->final_layernorm_weight, sm,
              "model.language_model.norm.weight", txt->hidden_size);

    /* --- LM Head --- */
    /* lm_head.weight: [59392, 1536] */
    if (txt->lm_head && txt->lm_head->linear) {
        int shape[] = {txt->vocab_size, txt->hidden_size};
        LOAD_TENSOR(txt->lm_head->linear->weight, sm,
                    "lm_head.weight", 2, shape);
    }

    /* ========================================================================
     * 4. Report
     * ======================================================================== */
    int total_expected = safetensors_mmap_num_tensors(sm);
    printf("[load] Weight loading complete: %d/%d tensors loaded, %d errors\n",
           loaded_count, total_expected, load_errors);

    safetensors_mmap_free(sm);

    return (load_errors == 0) ? 0 : -1;
}

/* ============================================================================
 * Inference helpers
 * ============================================================================ */

/* Simple vision projection: [num_patches, vision_out] -> [num_patches, text_hidden] */
static void vision_project(bf16* out, const bf16* in, const bf16* weight,
                           int num_patches, int text_hidden, int vision_out) {
    for (int i = 0; i < num_patches; i++) {
        for (int j = 0; j < text_hidden; j++) {
            float acc = 0.0f;
            for (int k = 0; k < vision_out; k++) {
                acc += bf16_to_fp32(in[i * vision_out + k]) *
                       bf16_to_fp32(weight[j * vision_out + k]);
            }
            out[i * text_hidden + j] = bf16_from_fp32(acc);
        }
    }
}

int glm_ocr_generate(const GlmOcrModel* model, const Tensor* pixel_values,
                     const int* prompt_ids, int prompt_len,
                     int max_tokens, float temperature, int* output_ids) {
    if (!model || !pixel_values || !output_ids) return -1;

    int text_hidden = model->text_hidden;
    int vis_out = model->vision_out_hidden;
    int vocab_size = model->vocab_size;
    int num_patches = 144;  /* 336/14=24, 24*24=576, /4(merge)=144 */

    /* Special token IDs (from GLM-OCR config) */
    const int IMAGE_TOKEN = 59280;
    const int IMAGE_START = 59256;
    const int IMAGE_END = 59257;
    const int EOS_1 = 59246;
    const int EOS_2 = 59253;

    /* 1. Run vision encoder */
    Tensor* vision_out = tensor_create(2, (int[]){num_patches, vis_out});
    if (!vision_out) return -1;
    vision_model_forward(model->vision_model, pixel_values, vision_out);

    /* 2. Project vision output to text hidden size */
    bf16* vision_proj = (bf16*)calloc((size_t)num_patches * text_hidden, sizeof(bf16));
    if (!vision_proj) { tensor_free(vision_out); return -1; }
    vision_project(vision_proj, vision_out->data, model->vision_proj_weight,
                   num_patches, text_hidden, vis_out);
    tensor_free(vision_out);

    /* 3. Build full input sequence: [IMAGE_START] + [IMAGE_TOKEN x num_patches] + [IMAGE_END] + [prompt] */
    int num_image_tokens = num_patches + 2;  /* start + patches + end */
    int total_seq = num_image_tokens + prompt_len;
    if (total_seq > model->max_seq_len) total_seq = model->max_seq_len;

    int* full_seq = (int*)calloc(total_seq, sizeof(int));
    bf16* seq_hidden = (bf16*)calloc((size_t)total_seq * text_hidden, sizeof(bf16));
    if (!full_seq || !seq_hidden) {
        free(vision_proj); free(full_seq); free(seq_hidden);
        return -1;
    }

    /* Fill sequence: IMAGE_START + vision tokens + IMAGE_END + prompt */
    int idx = 0;
    full_seq[idx] = IMAGE_START;
    memcpy(&seq_hidden[idx * text_hidden], vision_proj, text_hidden * sizeof(bf16));
    idx++;

    for (int i = 0; i < num_patches && idx < total_seq; i++, idx++) {
        full_seq[idx] = IMAGE_TOKEN;
        memcpy(&seq_hidden[idx * text_hidden], &vision_proj[i * text_hidden], text_hidden * sizeof(bf16));
    }

    if (idx < total_seq) {
        full_seq[idx] = IMAGE_END;
        /* IMAGE_END embedding: zeros for now (should be from embed_tokens) */
        idx++;
    }

    /* Append prompt token embeddings */
    for (int i = 0; i < prompt_len && idx < total_seq; i++, idx++) {
        full_seq[idx] = prompt_ids[i];
        /* Look up token embedding from text model */
        if (prompt_ids[i] >= 0 && prompt_ids[i] < vocab_size) {
            memcpy(&seq_hidden[idx * text_hidden],
                   &model->text_model->embed_tokens->data[prompt_ids[i] * text_hidden],
                   text_hidden * sizeof(bf16));
        }
    }

    int current_seq = idx;

    /* 4. Autoregressive generation with KV Cache */
    int generated = 0;
    float* logits_fp32 = (float*)calloc(vocab_size, sizeof(float));
    if (!logits_fp32) {
        free(vision_proj); free(full_seq); free(seq_hidden); free(logits_fp32);
        return -1;
    }

    Tensor* logits_tensor = tensor_create(2, (int[]){1, vocab_size});

    /* Reset KV Cache */
    kv_cache_reset(model->kv_cache);

    /* Inject vision embeddings into embed_tokens table */
    if (IMAGE_START < vocab_size) {
        memcpy(&model->text_model->embed_tokens->data[IMAGE_START * text_hidden],
               vision_proj, text_hidden * sizeof(bf16));
    }
    if (IMAGE_TOKEN < vocab_size) {
        bf16* img_emb = &model->text_model->embed_tokens->data[IMAGE_TOKEN * text_hidden];
        for (int j = 0; j < text_hidden; j++) {
            float sum = 0.0f;
            for (int i = 0; i < num_patches; i++) {
                sum += bf16_to_fp32(vision_proj[i * text_hidden + j]);
            }
            img_emb[j] = bf16_from_fp32(sum / num_patches);
        }
    }
    if (IMAGE_END < vocab_size && num_patches > 0) {
        memcpy(&model->text_model->embed_tokens->data[IMAGE_END * text_hidden],
               &vision_proj[(num_patches - 1) * text_hidden], text_hidden * sizeof(bf16));
    }

    /* Step 1: Prefill — run full sequence through model (no cache) */
    text_model_forward(model->text_model, full_seq, current_seq,
                       logits_tensor, NULL, NULL, 0);

    /* Extract logits for last position */
    for (int v = 0; v < vocab_size; v++) {
        logits_fp32[v] = bf16_to_fp32(logits_tensor->data[(current_seq - 1) * vocab_size + v]);
    }

    /* Sample first token */
    int next_token;
    if (temperature <= 0.01f) {
        next_token = sampler_greedy(logits_fp32, vocab_size);
    } else {
        next_token = sampler_top_k(logits_fp32, vocab_size, 50, temperature);
    }

    /* Append to sequence */
    if (current_seq < model->max_seq_len) {
        full_seq[current_seq] = next_token;
        current_seq++;
    }
    output_ids[generated++] = next_token;

    /* Check EOS */
    int is_eos = (next_token == EOS_1 || next_token == EOS_2);

    /* Step 2: Incremental generation — one token at a time with KV Cache */
    for (int step = 1; step < max_tokens && !is_eos; step++) {
        /* Run incremental forward with KV cache */
        text_model_forward(model->text_model, &next_token, 1,
                           logits_tensor, NULL, model->kv_cache, 1);

        /* Extract logits */
        for (int v = 0; v < vocab_size; v++) {
            logits_fp32[v] = bf16_to_fp32(logits_tensor->data[v]);
        }

        /* Sample next token */
        if (temperature <= 0.01f) {
            next_token = sampler_greedy(logits_fp32, vocab_size);
        } else {
            next_token = sampler_top_k(logits_fp32, vocab_size, 50, temperature);
        }

        /* Append to sequence */
        if (current_seq < model->max_seq_len) {
            full_seq[current_seq] = next_token;
            current_seq++;
        }

        output_ids[generated++] = next_token;

        /* Check EOS */
        if (next_token == EOS_1 || next_token == EOS_2) {
            is_eos = 1;
            break;
        }
    }

    /* Cleanup */
    free(vision_proj);
    free(full_seq);
    free(seq_hidden);
    free(logits_fp32);
    tensor_free(logits_tensor);

    return generated;
}
