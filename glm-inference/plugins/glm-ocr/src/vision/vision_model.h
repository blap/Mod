#ifndef VISION_MODEL_H
#define VISION_MODEL_H

#include "../core/tensor.h"
#include "patch_embed.h"
#include "vision_block.h"
#include "patch_merger.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Vision Encoder completo (CogViT para GLM-OCR).
 *
 * Pipeline:
 * 1. Patch Embedding: [batch, 3, 336, 336] -> [batch, 576, 1024]
 * 2. 24x Vision Transformer Blocks
 * 3. Post-LayerNorm
 * 4. Patch Merger: [batch, 576, 1024] -> [batch, 144, 1536]
 *
 * Output é usado como prefixo visual para o Text Decoder.
 */
typedef struct {
    PatchEmbed* patch_embed;
    VisionBlock* blocks[24];   /* até 24 blocos */
    bf16* post_layernorm_weight;
    PatchMerger* patch_merger;
    /* Config */
    int hidden_size;         /* 1024 */
    int depth;               /* 24 */
    int num_heads;           /* 16 */
    int intermediate_size;   /* 4096 */
    int out_hidden_size;     /* 1536 */
    int image_size;          /* 336 */
    int patch_size;          /* 14 */
    int spatial_merge_size;  /* 2 */
    float rms_norm_eps;      /* 1e-05 */
} VisionModel;

/**
 * Create the full Vision Encoder model.
 */
VisionModel* vision_model_create(
    int hidden_size, int depth, int num_heads, int intermediate_size,
    int out_hidden_size, int image_size, int patch_size, int spatial_merge, float rms_norm_eps
);

/**
 * Forward pass: pixel values -> vision embeddings.
 *
 * @param model VisionModel
 * @param pixel_values Input tensor [batch, 3, image_size, image_size]
 * @param out Output tensor [batch, num_merged_patches, out_hidden_size] (pre-allocated)
 */
void vision_model_forward(const VisionModel* model, const Tensor* pixel_values, Tensor* out);

/**
 * Free VisionModel and all its sub-modules.
 */
void vision_model_free(VisionModel* model);

#ifdef __cplusplus
}
#endif

#endif // VISION_MODEL_H
