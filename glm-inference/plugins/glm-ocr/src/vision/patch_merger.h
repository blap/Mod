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
 * Pipeline (matching transformers):
 * 1. Reshape input: [N*4, in_size] → [N, in_size*4] (flatten 2x2 spatial merge)
 * 2. Downsample Linear: [N, in_size*4] → [N, out_size] (replaces Conv2d downsample)
 * 3. GELU activation
 * 4. LayerNorm
 * 5. SwiGLU MLP: gate_proj + up_proj → SiLU*up → down_proj
 *
 * For GLM-OCR:
 *   Input:  [576, 1024] → [144, 4096] → [144, 1536]
 *   Output: [144, 1536]
 */
typedef struct {
    LinearLayer* downsample;     /* [in_size*merge², out_size] replaces Conv2d(kernel=merge,stride=merge) */
    LinearLayer* gate_proj;      /* [output_size, output_size * 3] */
    LinearLayer* up_proj;        /* [output_size, output_size * 3] */
    LinearLayer* down_proj;      /* [output_size * 3, output_size] */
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
 * @param x Input tensor [total_patches, input_size]
 * @param out Output tensor [merged_patches, output_size] (pre-allocated)
 * @param grid_h Height of the patch grid (H_out)
 * @param grid_w Width of the patch grid (W_out)
 */
void patch_merger_forward(const PatchMerger* merger, const Tensor* x, Tensor* out, int grid_h, int grid_w);

/**
 * Free PatchMerger and its resources.
 */
void patch_merger_free(PatchMerger* merger);

#ifdef __cplusplus
}
#endif

#endif // PATCH_MERGER_H
