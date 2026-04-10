#ifndef GLM_OCR_MODEL_H
#define GLM_OCR_MODEL_H

#include "../core/tensor.h"
#include "../vision/vision_model.h"
#include "../text/text_model.h"
#include "../generation/kv_cache.h"
#include "../generation/sampler.h"
#include "loader/safetensors.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * GLM-OCR Model: Vision Encoder + Text Decoder + Generation.
 *
 * Architecture:
 * 1. Vision Encoder (CogViT): image -> vision embeddings
 * 2. Text Decoder (GLM-0.5B): vision_embeddings + text_tokens -> logits
 * 3. Generation loop: autoregressive token sampling
 */
typedef struct {
    VisionModel* vision_model;
    TextModel* text_model;
    KVCache* kv_cache;
    /* Config */
    int vision_hidden;      /* 1024 */
    int text_hidden;        /* 1536 */
    int vocab_size;         /* 59392 */
    int max_seq_len;        /* 4096 */
    int num_vision_layers;  /* 24 */
    int num_text_layers;    /* 16 */
    int num_heads;          /* 16 */
    int num_kv_heads;       /* 8 */
    int image_size;         /* 336 */
    /* Projection: vision_out (1536) -> text_hidden (1536) */
    bf16* vision_proj_weight;  /* [text_hidden, vision_out_hidden] */
    int vision_out_hidden;     /* 1536 */
} GlmOcrModel;

/**
 * Create GLM-OCR model with default config.
 */
GlmOcrModel* glm_ocr_model_create(void);

/**
 * Free GLM-OCR model.
 */
void glm_ocr_model_free(GlmOcrModel* model);

/**
 * Load weights from a safetensors file (legacy — full copy).
 */
int glm_ocr_load_weights(GlmOcrModel* model, const char* safetensors_path);

/**
 * Load weights from a safetensors file using mmap (zero-copy where possible).
 *
 * This is the preferred method for loading weights. It uses memory-mapped I/O
 * for efficient loading and copies weights into model structures.
 *
 * @param model GLM-OCR model (must be created with glm_ocr_model_create)
 * @param safetensors_path Path to model.safetensors file
 * @return 0 on success, -1 on failure
 */
int glm_ocr_model_load_weights(GlmOcrModel* model, const char* safetensors_path);

/**
 * Run inference: image + prompt -> generated text.
 *
 * @param model GLM-OCR model
 * @param pixel_values Input image [1, 3, 2, image_size, image_size]
 * @param prompt_ids Input token IDs (may be NULL for empty prompt)
 * @param prompt_len Length of prompt
 * @param max_tokens Maximum tokens to generate
 * @param temperature Sampling temperature
 * @param output_ids Output buffer for generated tokens (caller-allocated, size=max_tokens)
 * @return Number of tokens generated, or -1 on error
 */
int glm_ocr_generate(const GlmOcrModel* model, const Tensor* pixel_values,
                     const int* prompt_ids, int prompt_len,
                     int max_tokens, float temperature, int* output_ids);

#ifdef __cplusplus
}
#endif

#endif // GLM_OCR_MODEL_H
