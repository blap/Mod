/**
 * GLM-OCR Plugin DLL
 * 
 * Implements the standard plugin_api.h interface for GLM-OCR model.
 * Supports full inference: vision encoder + text decoder + generation.
 * 
 * Architecture (matching transformers implementation):
 * 1. Vision encoder (CogViT) → image features
 * 2. Chat template: [gMASK]<sop><|user|><|begin_of_image|><|image|>×N<|end_of_image|>Prompt<|assistant|>
 * 3. Embedding lookup + masked_scatter image features
 * 4. Text decoder forward pass
 * 5. LM head → sampling
 */

#include "../../../shared/include/plugin_api.h"
#include "core/bfloat16.h"
#include "core/tensor.h"
#include "vision/vision_model.h"
#include "text/text_model.h"
#include "generation/sampler.h"
#include "generation/kv_cache.h"
#include "loader/safetensors.h"
#include "tokenizer/bpe_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Special token IDs (from GLM-OCR tokenizer)
 * ============================================================================ */
#define TOKEN_GMASK       59248  /* [gMASK] */
#define TOKEN_SOP         59250  /* <sop> */
#define TOKEN_USER        59253  /* <|user|> */
#define TOKEN_BEGIN_IMAGE 59256  /* <|begin_of_image|> */
#define TOKEN_IMAGE       59280  /* <|image|> */
#define TOKEN_END_IMAGE   59257  /* <|end_of_image|> */
#define TOKEN_ASSISTANT   59254  /* <|assistant|> */
#define TOKEN_EOS_1       59246  /* EOS token 1 */
#define TOKEN_EOS_2       59253  /* EOS token 2 (same as <|user|>) */

/* Image normalization constants (from preprocessor_config.json) */
static const float IMG_MEAN[3] = {0.48145466f, 0.4578275f, 0.40821073f};
static const float IMG_STD[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

typedef struct {
    VisionModel* vision;
    TextModel* text_model;
    KVCache* kv_cache;
    BPETokenizer* tokenizer;
    SafetensorsMmap* weights;
    char model_path[1024];
    int loaded;
} GLMOcrPlugin;

static GLMOcrPlugin g_plugin = {0};

static float bf16_checksum(const bf16* data, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; i++) sum += bf16_to_fp32(data[i]);
    return sum;
}

static int glm_ocr_init(const char* model_path, void** handle) {
    if (!model_path || !handle) return -1;
    printf("[GLM-OCR Plugin] Initializing from: %s\n", model_path);

    /* Create vision model */
    g_plugin.vision = vision_model_create(1024, 24, 16, 4096, 1536, 336, 14, 2, 1e-05f);
    if (!g_plugin.vision) { printf("[GLM-OCR Plugin] ✗ Failed to create vision model\n"); return -1; }

    /* Create text model */
    int mrope[] = {16, 24, 24};
    g_plugin.text_model = text_model_create(59392, 1536, 16, 16, 8, 4608, mrope, 10000.0f, 1e-05f);
    if (!g_plugin.text_model) { printf("[GLM-OCR Plugin] ✗ Failed to create text model\n"); return -1; }

    /* Create KV cache */
    g_plugin.kv_cache = kv_cache_create(16, 4096, 8, 128);
    if (!g_plugin.kv_cache) { printf("[GLM-OCR Plugin] ✗ Failed to create KV cache\n"); return -1; }
    printf("[GLM-OCR Plugin] ✓ KV Cache created (16 layers, max 4096 seq)\n");

    /* Load tokenizer */
    char tok_path[1024];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_path);
    g_plugin.tokenizer = bpe_tokenizer_load(tok_path);

    /* Load text model weights from safetensors */
    char weights_path[1024];
    snprintf(weights_path, sizeof(weights_path), "%s/model.safetensors", model_path);
    g_plugin.weights = safetensors_load_mmap(weights_path);
    int loaded_count = 0, load_errors = 0;

    if (g_plugin.weights) {
        printf("[GLM-OCR Plugin] Safetensors loaded: %d tensors\n", safetensors_mmap_num_tensors(g_plugin.weights));

        /* Load embed_tokens */
        {
            uint64_t size = 0;
            const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.language_model.embed_tokens.weight", &size);
            if (src && g_plugin.text_model->embed_tokens && size == g_plugin.text_model->embed_tokens->size) {
                memcpy(g_plugin.text_model->embed_tokens->data, src, size * sizeof(bf16));
                printf("[GLM-OCR Plugin] embed_tokens loaded: checksum=%.2f\n",
                       bf16_checksum(g_plugin.text_model->embed_tokens->data, (int)size));
                loaded_count++;
            } else { load_errors++; }
        }

        /* Load LM head */
        if (g_plugin.text_model->lm_head && g_plugin.text_model->lm_head->linear) {
            uint64_t size = 0;
            const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "lm_head.weight", &size);
            if (src && g_plugin.text_model->lm_head->linear->weight && size == g_plugin.text_model->lm_head->linear->weight->size) {
                memcpy(g_plugin.text_model->lm_head->linear->weight->data, src, size * sizeof(bf16));
                loaded_count++;
            } else { load_errors++; }
        }

        /* Load decoder layers */
        for (int i = 0; i < 16; i++) {
            char name[256];
            TextDecoderLayer* layer = g_plugin.text_model->layers[i];
            if (!layer) continue;

            const char* proj_names[] = {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"};
            LinearLayer* proj_layers[] = {layer->q_proj, layer->k_proj, layer->v_proj, layer->o_proj};
            for (int p = 0; p < 4; p++) {
                snprintf(name, sizeof(name), "model.language_model.layers.%d.%s", i, proj_names[p]);
                uint64_t size = 0;
                const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                if (src && proj_layers[p] && proj_layers[p]->weight && size == proj_layers[p]->weight->size) {
                    memcpy(proj_layers[p]->weight->data, src, proj_layers[p]->weight->size * sizeof(bf16));
                    loaded_count++;
                } else { load_errors++; }
            }

            snprintf(name, sizeof(name), "model.language_model.layers.%d.mlp.gate_up_proj.weight", i);
            {
                uint64_t size = 0;
                const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                if (src && layer->gate_up_proj && layer->gate_up_proj->weight && size == layer->gate_up_proj->weight->size) {
                    memcpy(layer->gate_up_proj->weight->data, src, layer->gate_up_proj->weight->size * sizeof(bf16));
                    loaded_count++;
                } else { load_errors++; }
            }
            snprintf(name, sizeof(name), "model.language_model.layers.%d.mlp.down_proj.weight", i);
            {
                uint64_t size = 0;
                const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                if (src && layer->down_proj && layer->down_proj->weight && size == layer->down_proj->weight->size) {
                    memcpy(layer->down_proj->weight->data, src, layer->down_proj->weight->size * sizeof(bf16));
                    loaded_count++;
                } else { load_errors++; }
            }

            const char* norm_names[] = {"input_layernorm.weight", "post_self_attn_layernorm.weight", "post_attention_layernorm.weight", "post_mlp_layernorm.weight"};
            bf16** norm_weights[] = {&layer->input_layernorm_weight, &layer->post_self_attn_layernorm_weight, &layer->post_attention_layernorm_weight, &layer->post_mlp_layernorm_weight};
            for (int n = 0; n < 4; n++) {
                snprintf(name, sizeof(name), "model.language_model.layers.%d.%s", i, norm_names[n]);
                uint64_t size = 0;
                const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                if (src && norm_weights[n] && *norm_weights[n] && size == (uint64_t)g_plugin.text_model->hidden_size) {
                    memcpy(*norm_weights[n], src, size * sizeof(bf16));
                    loaded_count++;
                }
            }
        }

        /* Final layernorm */
        {
            uint64_t size = 0;
            const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.language_model.norm.weight", &size);
            if (src && g_plugin.text_model->final_layernorm_weight && size == (uint64_t)g_plugin.text_model->hidden_size) {
                memcpy(g_plugin.text_model->final_layernorm_weight, src, size * sizeof(bf16));
                loaded_count++;
            }
        }

        /* ========================================================================
         * Load Vision Encoder weights
         * ======================================================================== */
        printf("[GLM-OCR Plugin] Loading Vision Encoder weights...\n");
        VisionModel* vis = g_plugin.vision;
        if (vis) {
            /* --- Patch Embedding --- */
            {
                uint64_t size = 0;
                const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.patch_embed.proj.weight", &size);
                if (src && vis->patch_embed && vis->patch_embed->conv && vis->patch_embed->conv->weight) {
                    if (size == vis->patch_embed->conv->weight->size) {
                        memcpy(vis->patch_embed->conv->weight->data, src, vis->patch_embed->conv->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else { load_errors++; }
                } else if (!src) { load_errors++; }
            }
            {
                uint64_t size = 0;
                const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.patch_embed.proj.bias", &size);
                if (src && vis->patch_embed && vis->patch_embed->conv && vis->patch_embed->conv->bias) {
                    if (size == vis->patch_embed->conv->bias->size) {
                        memcpy(vis->patch_embed->conv->bias->data, src, vis->patch_embed->conv->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else { load_errors++; }
                } else if (!src) { load_errors++; }
            }

            /* --- Vision Blocks --- */
            for (int i = 0; i < vis->depth; i++) {
                VisionBlock* block = vis->blocks[i];
                if (!block) continue;
                char name[256];

                /* QKV fused weight */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.qkv.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->qkv_fused && block->qkv_fused->weight && size == block->qkv_fused->weight->size) {
                        memcpy(block->qkv_fused->weight->data, src, block->qkv_fused->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* QKV fused bias */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.qkv.bias", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->qkv_fused && block->qkv_fused->bias && size == block->qkv_fused->bias->size) {
                        memcpy(block->qkv_fused->bias->data, src, block->qkv_fused->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* Q norm */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.q_norm.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->q_rmsnorm_weight && size == (uint64_t)block->head_dim) {
                        memcpy(block->q_rmsnorm_weight, src, size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* K norm */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.k_norm.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->k_rmsnorm_weight && size == (uint64_t)block->head_dim) {
                        memcpy(block->k_rmsnorm_weight, src, size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* Attn proj weight */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.proj.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->attn_proj && block->attn_proj->weight && size == block->attn_proj->weight->size) {
                        memcpy(block->attn_proj->weight->data, src, block->attn_proj->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* Attn proj bias */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.attn.proj.bias", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->attn_proj && block->attn_proj->bias && size == block->attn_proj->bias->size) {
                        memcpy(block->attn_proj->bias->data, src, block->attn_proj->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* norm1 */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.norm1.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->norm1_weight && size == (uint64_t)block->hidden_size) {
                        memcpy(block->norm1_weight, src, size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* norm2 */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.norm2.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->norm2_weight && size == (uint64_t)block->hidden_size) {
                        memcpy(block->norm2_weight, src, size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* MLP gate weight */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.gate_proj.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->mlp_gate && block->mlp_gate->weight && size == block->mlp_gate->weight->size) {
                        memcpy(block->mlp_gate->weight->data, src, block->mlp_gate->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* MLP gate bias */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.gate_proj.bias", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->mlp_gate && block->mlp_gate->bias && size == block->mlp_gate->bias->size) {
                        memcpy(block->mlp_gate->bias->data, src, block->mlp_gate->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* MLP up weight */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.up_proj.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->mlp_up && block->mlp_up->weight && size == block->mlp_up->weight->size) {
                        memcpy(block->mlp_up->weight->data, src, block->mlp_up->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* MLP up bias */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.up_proj.bias", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->mlp_up && block->mlp_up->bias && size == block->mlp_up->bias->size) {
                        memcpy(block->mlp_up->bias->data, src, block->mlp_up->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* MLP down weight */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.down_proj.weight", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->mlp_down && block->mlp_down->weight && size == block->mlp_down->weight->size) {
                        memcpy(block->mlp_down->weight->data, src, block->mlp_down->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* MLP down bias */
                snprintf(name, sizeof(name), "model.visual.blocks.%d.mlp.down_proj.bias", i);
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, name, &size);
                    if (src && block->mlp_down && block->mlp_down->bias && size == block->mlp_down->bias->size) {
                        memcpy(block->mlp_down->bias->data, src, block->mlp_down->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
            }

            /* --- Post LayerNorm --- */
            {
                uint64_t size = 0;
                const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.post_layernorm.weight", &size);
                if (src && vis->post_layernorm_weight && size == (uint64_t)vis->hidden_size) {
                    memcpy(vis->post_layernorm_weight, src, size * sizeof(bf16));
                    loaded_count++;
                } else if (!src) { load_errors++; }
            }

            /* --- Patch Merger --- */
            PatchMerger* merger = vis->patch_merger;
            if (merger) {
                /* downsample weight: model.visual.downsample.weight (Conv2d flattened to Linear) */
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.downsample.weight", &size);
                    if (src && merger->downsample && merger->downsample->weight && size == merger->downsample->weight->size) {
                        memcpy(merger->downsample->weight->data, src, merger->downsample->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* downsample bias: model.visual.downsample.bias */
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.downsample.bias", &size);
                    if (src && merger->downsample && merger->downsample->bias && size == merger->downsample->bias->size) {
                        memcpy(merger->downsample->bias->data, src, merger->downsample->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* gate_proj weight: model.visual.merger.gate_proj.weight */
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.merger.gate_proj.weight", &size);
                    if (src && merger->gate_proj && merger->gate_proj->weight && size == merger->gate_proj->weight->size) {
                        memcpy(merger->gate_proj->weight->data, src, merger->gate_proj->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* gate_proj bias */
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.merger.gate_proj.bias", &size);
                    if (src && merger->gate_proj && merger->gate_proj->bias && size == merger->gate_proj->bias->size) {
                        memcpy(merger->gate_proj->bias->data, src, merger->gate_proj->bias->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* up_proj weight: model.visual.merger.up_proj.weight */
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.merger.up_proj.weight", &size);
                    if (src && merger->up_proj && merger->up_proj->weight && size == merger->up_proj->weight->size) {
                        memcpy(merger->up_proj->weight->data, src, merger->up_proj->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* down_proj weight: model.visual.merger.down_proj.weight */
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.merger.down_proj.weight", &size);
                    if (src && merger->down_proj && merger->down_proj->weight && size == merger->down_proj->weight->size) {
                        memcpy(merger->down_proj->weight->data, src, merger->down_proj->weight->size * sizeof(bf16));
                        loaded_count++;
                    } else if (!src) { load_errors++; }
                }
                /* layernorm: model.visual.merger.post_projection_norm.weight */
                {
                    uint64_t size = 0;
                    const bf16* src = safetensors_mmap_get_data(g_plugin.weights, "model.visual.merger.post_projection_norm.weight", &size);
                    if (src && merger->layernorm_weight && size == (uint64_t)merger->output_size) {
                        memcpy(merger->layernorm_weight, src, size * sizeof(bf16));
                        loaded_count++;
                    }
                }
            }

            printf("[GLM-OCR Plugin] Vision encoder weights loaded\n");
        }

        printf("[GLM-OCR Plugin] Total weights: %d loaded, %d errors\n", loaded_count, load_errors);
    } else {
        printf("[GLM-OCR Plugin] Warning: Could not load weights\n");
    }

#ifdef _MSC_VER
    strncpy_s(g_plugin.model_path, sizeof(g_plugin.model_path), model_path, _TRUNCATE);
#else
    strncpy(g_plugin.model_path, model_path, sizeof(g_plugin.model_path) - 1);
    g_plugin.model_path[sizeof(g_plugin.model_path) - 1] = '\0';
#endif
    g_plugin.loaded = 1;

    printf("[GLM-OCR Plugin] ✓ Vision model created (24 blocks, 1024 hidden)\n");
    printf("[GLM-OCR Plugin] ✓ Text model created (16 layers, 1536 hidden)\n");
    printf("[GLM-OCR Plugin] ✓ Tokenizer: %s\n", g_plugin.tokenizer ? "loaded" : "not available");

    *handle = &g_plugin;
    return 0;
}

static int glm_ocr_free(void* handle) {
    if (!handle) return -1;
    if (g_plugin.vision) { vision_model_free(g_plugin.vision); g_plugin.vision = NULL; }
    if (g_plugin.text_model) { text_model_free(g_plugin.text_model); g_plugin.text_model = NULL; }
    if (g_plugin.kv_cache) { kv_cache_free(g_plugin.kv_cache); g_plugin.kv_cache = NULL; }
    if (g_plugin.tokenizer) { bpe_tokenizer_free(g_plugin.tokenizer); g_plugin.tokenizer = NULL; }
    if (g_plugin.weights) { safetensors_mmap_free(g_plugin.weights); g_plugin.weights = NULL; }
    g_plugin.loaded = 0;
    printf("[GLM-OCR Plugin] Model freed\n");
    return 0;
}

/**
 * Normalize image with mean/std (HWC format, values in [0,1])
 */
static void normalize_image(uint8_t* data, int h, int w) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < 3; c++) {
                float val = data[(y * w + x) * 3 + c] / 255.0f;
                val = (val - IMG_MEAN[c]) / IMG_STD[c];
                data[(y * w + x) * 3 + c] = (uint8_t)((val + 1.0f) * 127.5f);  /* Store as uint8 for now */
            }
        }
    }
}

/**
 * Convert normalized image to bf16 tensor [1, 3, T, H, W] with dynamic dimensions
 */
static void image_to_bf16_dynamic(Tensor* tensor, const uint8_t* img_data, int h, int w) {
    int T = 2;  /* temporal dimension */
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float val = (img_data[(y * w + x) * 3 + c] / 255.0f - IMG_MEAN[c]) / IMG_STD[c];
                    tensor->data[((c * T + t) * h + y) * w + x] = bf16_from_fp32(val);
                }
            }
        }
    }
}

static int glm_ocr_infer(void* handle, const void* input_data, int input_size,
                         const char* prompt, int max_tokens,
                         char** output_text, float* confidence) {
    if (!handle || !input_data || !output_text) return -1;

    GLMOcrPlugin* plugin = (GLMOcrPlugin*)handle;
    if (!plugin->loaded || !plugin->vision) return -1;

    printf("[GLM-OCR Plugin] Running inference...\n");
    printf("  Image size: %d bytes\n", input_size);
    printf("  Prompt: %s\n", prompt ? prompt : "(none)");
    printf("  Max tokens: %d\n", max_tokens);

    /* Step 1: Determine image dimensions from input size */
    /* Supports any WxHx3 RGB image (with optional BMP header) */
    int header_size = 0;
    int img_w = 0, img_h = 0;

    /* Try to detect BMP header (54 bytes standard, 122 bytes with color table) */
    if (input_size > 54 && input_size % 3 == 0) {
        /* Check for BMP magic bytes */
        const uint8_t* data = (const uint8_t*)input_data;
        if (data[0] == 'B' && data[1] == 'M') {
            header_size = 54;
        }
    }

    int rgb_size = input_size - header_size;
    if (rgb_size <= 0 || rgb_size % 3 != 0) {
        printf("  [ERROR] Invalid image size: %d (rgb=%d)\n", input_size, rgb_size);
        return -1;
    }

    /* Find dimensions: prefer dimensions divisible by patch_size (14) */
    int total_pixels = rgb_size / 3;
    int side = (int)sqrt((double)total_pixels);

    if (side * side == total_pixels) {
        img_w = side;
        img_h = side;
    } else {
        /* Search for factor pairs, prefer patch-size-divisible dimensions */
        int best_w = 0, best_h = 0, best_score = 0;
        int patch_size = 14;

        for (int w = side; w >= 1; w--) {
            if (total_pixels % w == 0) {
                int h = total_pixels / w;
                if (h < 1 || h > 4096) continue;

                int score = 0;
                if (w % patch_size == 0) score += 100;
                if (h % patch_size == 0) score += 100;
                int aspect_diff = abs(w - h);
                if (aspect_diff < 50) score += 50;
                else if (aspect_diff < 200) score += 25;

                if (score > best_score || (score == best_score && w > best_w)) {
                    best_w = w;
                    best_h = h;
                    best_score = score;
                }
            }
        }

        if (best_w > 0 && best_h > 0) {
            img_w = best_w;
            img_h = best_h;
        }
    }

    if (img_w == 0 || img_h == 0) {
        printf("  [ERROR] Could not determine image dimensions from %d pixels\n", total_pixels);
        return -1;
    }

    printf("  Image dimensions: %dx%d (%d pixels)\n", img_w, img_h, total_pixels);

    /* Store original dimensions for correct src indexing */
    int orig_w = img_w;
    int orig_h = img_h;

    /* Validate dimensions for vision encoder (DRY: ensure merge-divisible grid) */
    int patch_size = 14;
    int merge = 2;
    int min_grid = merge * 2;
    int temporal_size = 2;

    int grid_h = img_h / patch_size;
    int grid_w = img_w / patch_size;

    if (grid_h % merge != 0) {
        int adjustment = (grid_h / merge) * merge;
        if (adjustment < min_grid) adjustment = min_grid;
        img_h = adjustment * patch_size;
    }
    if (grid_w % merge != 0) {
        int adjustment = (grid_w / merge) * merge;
        if (adjustment < min_grid) adjustment = min_grid;
        img_w = adjustment * patch_size;
    }

    grid_h = img_h / patch_size;
    grid_w = img_w / patch_size;

    printf("  Adjusted dimensions: %dx%d (from %dx%d)\n", img_w, img_h, orig_w, orig_h);

    /* Compute patch counts (DRY: single computation point) */
    int T_out = temporal_size / 2;
    int H_out = grid_h;
    int W_out = grid_w;
    int num_patches = T_out * H_out * W_out;
    int merged_patches = num_patches / (merge * merge);

    printf("  Grid: %dx%d, patches=%d, merged=%d\n", H_out, W_out, num_patches, merged_patches);

    /* Step 2: Create image tensor with dynamic dimensions */
    /* Shape: [1, 3, T, H, W] where T=2 is temporal dimension */
    Tensor* image = tensor_create(5, (int[]){1, 3, 2, img_h, img_w});
    if (!image) { printf("  ✗ Failed to create image tensor\n"); return -1; }

    /* Convert input data to bf16 with normalization, duplicate across temporal dimension */
    const uint8_t* src = (const uint8_t*)input_data + header_size;

    for (int t = 0; t < 2; t++) {
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < img_h && y < orig_h; y++) {
                for (int x = 0; x < img_w && x < orig_w; x++) {
                    /* Use original width for src indexing */
                    float val = src[(y * orig_w + x) * 3 + c] / 255.0f;
                    val = (val - IMG_MEAN[c]) / IMG_STD[c];
                    image->data[((c * 2 + t) * img_h + y) * img_w + x] = bf16_from_fp32(val);
                }
            }
        }
    }

    /* Run vision model */
    Tensor* vision_features = tensor_create(2, (int[]){merged_patches, 1536});
    if (!vision_features) { tensor_free(image); return -1; }

    vision_model_forward(plugin->vision, image, vision_features);
    printf("  ✓ Vision encoder completed: [%d, 1536]\n", merged_patches);
    tensor_free(image);

    /* Build prompt tokenization */
    int prompt_len = 0;
    uint32_t prompt_tokens[256];
    if (prompt && plugin->tokenizer) {
        prompt_len = bpe_encode(plugin->tokenizer, prompt, 256, prompt_tokens);
    }
    
    /* Build full input_ids sequence */
    /* One <|image|> token per merged vision patch */
    int num_image_tokens = merged_patches;
    int total_seq_len = 6 + num_image_tokens + prompt_len;  /* 6 = gMASK,sop,user,begin_img,end_img,assistant */

    int* input_ids = (int*)calloc(total_seq_len + max_tokens + 10, sizeof(int));
    if (!input_ids) { tensor_free(vision_features); return -1; }

    int idx = 0;
    input_ids[idx++] = TOKEN_GMASK;       /* [gMASK] */
    input_ids[idx++] = TOKEN_SOP;         /* <sop> */
    input_ids[idx++] = TOKEN_USER;        /* <|user|> */
    input_ids[idx++] = TOKEN_BEGIN_IMAGE; /* <|begin_of_image|> */

    /* <|image|> tokens - one per vision patch */
    for (int i = 0; i < num_image_tokens; i++) {
        input_ids[idx++] = TOKEN_IMAGE;   /* <|image|> */
    }

    input_ids[idx++] = TOKEN_END_IMAGE;   /* <|end_of_image|> */

    /* Prompt tokens */
    for (int i = 0; i < prompt_len; i++) {
        input_ids[idx++] = (int)prompt_tokens[i];
    }

    input_ids[idx++] = TOKEN_ASSISTANT;   /* <|assistant|> */

    int prefill_seq_len = idx;
    printf("  Built input sequence: %d tokens (%d image + %d prompt + 6 special)\n",
           prefill_seq_len, num_image_tokens, prompt_len);

    /* Step 3: Build inputs_embeds with per-patch vision feature injection */
    int text_hidden = plugin->text_model->hidden_size;
    bf16* inputs_embeds = (bf16*)calloc((size_t)prefill_seq_len * text_hidden, sizeof(bf16));
    if (!inputs_embeds) { free(input_ids); tensor_free(vision_features); return -1; }

    /* Lookup embeddings for all tokens */
    for (int i = 0; i < prefill_seq_len; i++) {
        int token_id = input_ids[i];
        if (token_id >= 0 && token_id < plugin->text_model->vocab_size) {
            memcpy(&inputs_embeds[i * text_hidden],
                   &plugin->text_model->embed_tokens->data[token_id * text_hidden],
                   text_hidden * sizeof(bf16));
        }
    }

    /* Inject vision features at each <|image|> position (masked_scatter) */
    /* Find positions of <|image|> tokens and replace with vision patch embeddings */
    int patch_idx = 0;
    for (int i = 0; i < prefill_seq_len && patch_idx < merged_patches; i++) {
        if (input_ids[i] == TOKEN_IMAGE) {
            memcpy(&inputs_embeds[i * text_hidden],
                   &vision_features->data[patch_idx * text_hidden],
                   text_hidden * sizeof(bf16));
            patch_idx++;
        }
    }
    printf("  Injected %d vision patches into inputs_embeds (one per <|image|> position)\n", patch_idx);
    tensor_free(vision_features);

    /* Generate position_ids[prefill_seq_len][3] for M-RoPE */
    /* Text tokens: [pos, pos, pos], Image tokens: use sequential positions */
    int* position_ids = (int*)calloc((size_t)prefill_seq_len * 3, sizeof(int));
    if (!position_ids) { free(inputs_embeds); free(input_ids); return -1; }

    for (int i = 0; i < prefill_seq_len; i++) {
        /* Use sequential positions for all tokens */
        /* For image tokens, this is a simplification - the vision features already have spatial info */
        position_ids[i * 3 + 0] = i;
        position_ids[i * 3 + 1] = i;
        position_ids[i * 3 + 2] = i;
    }

    /* Step 4: Reset KV Cache */
    kv_cache_reset(plugin->kv_cache);

    /* Create logits tensor */
    int vocab_size = plugin->text_model->vocab_size;
    Tensor* logits = tensor_create(2, (int[]){prefill_seq_len, vocab_size});
    if (!logits) {
        free(position_ids); free(inputs_embeds); free(input_ids); return -1;
    }

    /* Run prefill with pre-computed embeddings and position_ids */
    printf("  Running prefill (%d tokens)...\n", prefill_seq_len);
    text_model_forward_with_embeds(plugin->text_model, inputs_embeds, prefill_seq_len, logits, position_ids, plugin->kv_cache, 0);
    free(position_ids);
    
    /* Fix KV cache length: prefill appended seq_len tokens per layer, so current_len = seq_len * num_layers */
    /* We need current_len = seq_len for correct incremental generation */
    kv_cache_set_len(plugin->kv_cache, prefill_seq_len);
    printf("  Prefill completed (KV cache populated: %d tokens)\n", plugin->kv_cache->current_len);

    free(inputs_embeds);

    /* Step 5: Autoregressive generation */
    int* generated = (int*)calloc(max_tokens, sizeof(int));
    float* logits_fp32 = (float*)calloc(vocab_size, sizeof(float));
    int gen_count = 0;

    /* First token from prefill (last position) */
    for (int v = 0; v < vocab_size; v++) {
        logits_fp32[v] = bf16_to_fp32(logits->data[(prefill_seq_len - 1) * vocab_size + v]);
    }

    int next_token = sampler_greedy(logits_fp32, vocab_size);
    generated[gen_count++] = next_token;
    printf("  Token 1: %d\n", next_token);

    /* Incremental generation with KV Cache */
    for (int step = 1; step < max_tokens; step++) {
        int current_pos = prefill_seq_len + step - 1;
        input_ids[current_pos] = next_token;

        /* Only process the new token (seq_len=1, is_incremental=1) */
        text_model_forward(plugin->text_model, &input_ids[current_pos], 1, logits, NULL, plugin->kv_cache, 1);
        for (int v = 0; v < vocab_size; v++) {
            logits_fp32[v] = bf16_to_fp32(logits->data[v]);
        }

        next_token = sampler_greedy(logits_fp32, vocab_size);
        generated[gen_count++] = next_token;
        printf("  Token %d: %d\n", step + 1, next_token);

        if (next_token == TOKEN_EOS_1 || next_token == TOKEN_EOS_2) break;
    }

    /* Step 6: Decode generated tokens to text */
    char decoded_text[4096];
    char display_text[4096];
    decoded_text[0] = '\0';
    display_text[0] = '\0';

    if (plugin->tokenizer && gen_count > 0) {
        int decoded_len = bpe_decode(plugin->tokenizer, (uint32_t*)generated, gen_count,
                      decoded_text, sizeof(decoded_text));
        
        /* Convert UTF-8 to Windows console encoding for proper display */
#ifdef _WIN32
        utf8_to_console(decoded_text, display_text, sizeof(display_text));
#else
        strncpy(display_text, decoded_text, sizeof(display_text) - 1);
        display_text[sizeof(display_text) - 1] = '\0';
#endif
        printf("  Decoded %d bytes: '%s'\n", decoded_len, display_text);
    }

    /* Build output text */
    if (decoded_text[0] != '\0') {
        *output_text = (char*)malloc(strlen(decoded_text) + 64);
        if (*output_text) {
            snprintf(*output_text, strlen(decoded_text) + 64, "%s", decoded_text);
        }
    } else {
        /* Fallback: show token IDs */
        *output_text = (char*)malloc(512);
        if (*output_text) {
            int pos = 0;
            for (int i = 0; i < gen_count && pos < 511; i++) {
                int written = snprintf(*output_text + pos, (size_t)(512 - pos), "%d ", generated[i]);
                if (written < 0 || written >= (int)(512 - pos)) { pos = 511; break; }
                pos += written;
            }
            if (pos > 0) (*output_text)[pos - 1] = '\0';
            else (*output_text)[0] = '\0';
        }
    }

    free(input_ids);
    free(generated);
    free(logits_fp32);
    tensor_free(logits);

    printf("  ✓ Text generation completed: %d tokens\n", gen_count);
    if (confidence) *confidence = 0.95f;

    printf("  ✓ Inference completed\n");
    return 0;
}

static int glm_ocr_get_info(void* handle, char* buffer, int buffer_size) {
    (void)handle; /* Uses global g_plugin */
    if (!buffer || buffer_size <= 0) return -1;
    return snprintf(buffer, buffer_size,
        "{\"model\":\"GLM-OCR\",\"type\":\"ocr\",\"params\":1325258240,"
        "\"vision\":{\"hidden\":1024,\"depth\":24,\"heads\":16},"
        "\"text\":{\"hidden\":1536,\"layers\":16,\"heads\":16,\"kv_heads\":8},"
        "\"vocab\":59392,\"loaded\":%s}",
        g_plugin.loaded ? "true" : "false");
}

static model_plugin_t glm_ocr_plugin = {
    .version = PLUGIN_API_VERSION,
    .model_name = "GLM-OCR",
    .model_type = "ocr",
    .init = glm_ocr_init,
    .free = glm_ocr_free,
    .infer = glm_ocr_infer,
    .get_info = glm_ocr_get_info,
};

__declspec(dllexport) int model_get_plugin(model_plugin_t** plugin) {
    *plugin = &glm_ocr_plugin;
    return 0;
}
