#ifndef PATCH_MERGER_H
#define PATCH_MERGER_H

#include "../core/tensor.h"
#include "../nn/linear.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Patch Merger: downsamples and projects vision encoder output.
 *
 * Pipeline:
 * 1. Reshape: [batch, num_patches, input_size] -> [batch, H, W, input_size]
 * 2. Linear projection: input_size -> output_size (acts as spatial merge)
 * 3. GELU activation
 * 4. LayerNorm
 * 5. SwiGLU gate-up-down MLP
 *
 * For GLM-OCR:
 *   Input:  [batch, 576, 1024]
 *   Output: [batch, 144, 1536]  (spatial_merge=2 => 576/4=144)
 */
typedef struct {
    LinearLayer* proj_linear;    /* input_size -> output_size */
    LinearLayer* gate_linear;    /* output_size -> output_size * 3 */
    LinearLayer* up_linear;      /* output_size -> output_size * 3 */
    LinearLayer* down_linear;    /* output_size * 3 -> output_size */
    bf16* layernorm_weight;      /* [output_size] */
    int input_size;              /* 1024 */
    int output_size;             /* 1536 */
    int spatial_merge;           /* 2 (merge 2x2 patches) */
} PatchMerger;

/**
 * Create a PatchMerger module.
 *
 * @param input_size Input hidden dimension (typically 1024)
 * @param output_size Output hidden dimension (typically 1536)
 * @param spatial_merge Spatial merge factor (typically 2)
 * @return Newly allocated PatchMerger, or NULL on failure
 */
PatchMerger* patch_merger_create(int input_size, int output_size, int spatial_merge);

/**
 * Forward pass: downsample + project patch embeddings.
 *
 * @param merger PatchMerger module
 * @param x Input tensor [batch * num_patches, input_size]
 * @param out Output tensor [batch * num_patches / spatial_merge^2, output_size] (pre-allocated)
 */
void patch_merger_forward(const PatchMerger* merger, const Tensor* x, Tensor* out);

/**
 * Free PatchMerger and its resources.
 */
void patch_merger_free(PatchMerger* merger);

#ifdef __cplusplus
}
#endif

#endif // PATCH_MERGER_H
