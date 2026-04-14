#include "patch_merger.h"
#include "../core/bfloat16.h"
#include "../math/elementwise.h"
#include "../math/layernorm.h"
#include "../nn/linear.h"
#include <stdlib.h>
#include <string.h>

/* DRY: Helper to wrap raw buffers as tensors for linear_forward */
typedef struct {
    Tensor t;
    int shape_storage[2];
} TensorWrapper;

static TensorWrapper make_wrapper(bf16* data, int rows, int cols) {
    TensorWrapper w;
    memset(&w, 0, sizeof(w));
    w.shape_storage[0] = rows;
    w.shape_storage[1] = cols;
    w.t.data = data;
    w.t.shape = w.shape_storage;
    w.t.ndim = 2;
    w.t.size = (size_t)rows * cols;
    w.t.owns_data = 0;
    w.t.strides = NULL;
    return w;
}

#define WRAP(buf, r, c) make_wrapper(buf, r, c)

PatchMerger* patch_merger_create(int input_size, int output_size, int spatial_merge) {
    PatchMerger* merger = (PatchMerger*)calloc(1, sizeof(PatchMerger));
    if (!merger) return NULL;

    merger->input_size = input_size;
    merger->output_size = output_size;
    merger->spatial_merge = spatial_merge;

    int merged_input = input_size * spatial_merge * spatial_merge;  /* 1024 * 4 = 4096 */

    /* Downsample: replaces Conv2d(kernel=merge,stride=merge) with Linear(merge²*in → out) */
    merger->downsample = linear_create(merged_input, output_size, 1);

    /* Merger MLP: SwiGLU with gate/up projections */
    merger->gate_proj = linear_create(output_size, output_size * 3, 1);
    merger->up_proj = linear_create(output_size, output_size * 3, 1);
    merger->down_proj = linear_create(output_size * 3, output_size, 1);

    merger->layernorm_weight = (bf16*)calloc(output_size, sizeof(bf16));
    if (!merger->layernorm_weight) {
        patch_merger_free(merger);
        return NULL;
    }
    for (int i = 0; i < output_size; i++) {
        merger->layernorm_weight[i] = bf16_from_fp32(1.0f);
    }

    if (!merger->downsample || !merger->gate_proj ||
        !merger->up_proj || !merger->down_proj) {
        patch_merger_free(merger);
        return NULL;
    }

    return merger;
}

void patch_merger_forward(const PatchMerger* merger, const Tensor* x, Tensor* out, int grid_h, int grid_w) {
    if (!merger || !x || !out) return;

    /* DRY: centralize merge parameters */
    int in_size = merger->input_size;
    int out_size = merger->output_size;
    int merge = merger->spatial_merge;
    int merge_sq = merge * merge;

    int total_in = x->shape[0];
    int out_patches = total_in / merge_sq;
    int merged_input = in_size * merge_sq;

    /* Validate grid dimensions are merge-divisible (DRY: single validation point) */
    if (grid_h % merge != 0 || grid_w % merge != 0) {
        return;  /* Invalid grid, skip processing */
    }

    int out_grid_h = grid_h / merge;
    int out_grid_w = grid_w / merge;

    /* Allocate merged buffer: [out_patches, merged_input] */
    bf16* merged = (bf16*)calloc((size_t)out_patches * merged_input, sizeof(bf16));
    if (!merged) return;

    /* Flatten 2x2 blocks using actual grid dimensions (DRY: single loop structure) */
    for (int gh = 0; gh < out_grid_h; gh++) {
        for (int gw = 0; gw < out_grid_w; gw++) {
            int out_idx = gh * out_grid_w + gw;
            int dst_offset = out_idx * merged_input;

            /* Collect 4 patches in the 2x2 block */
            for (int mh = 0; mh < merge; mh++) {
                for (int mw = 0; mw < merge; mw++) {
                    int patch_h = gh * merge + mh;
                    int patch_w = gw * merge + mw;
                    int patch_idx = patch_h * grid_w + patch_w;
                    int src_offset = patch_idx * in_size;
                    int dst_block_offset = (mh * merge + mw) * in_size;

                    memcpy(&merged[dst_offset + dst_block_offset],
                           &x->data[src_offset],
                           in_size * sizeof(bf16));
                }
            }
        }
    }

    /* 2. Downsample via Linear: [N, merged_input] → [N, out_size] */
    bf16* projected = (bf16*)calloc((size_t)out_patches * out_size, sizeof(bf16));
    if (!projected) { free(merged); return; }

    TensorWrapper merged_w = WRAP(merged, out_patches, merged_input);
    TensorWrapper proj_w = WRAP(projected, out_patches, out_size);
    linear_forward(merger->downsample, &merged_w.t, &proj_w.t);

    /* 3. GELU activation */
    bf16_gelu_batch(projected, projected, (size_t)out_patches * out_size);

    /* 4. LayerNorm */
    bf16* normed = (bf16*)calloc((size_t)out_patches * out_size, sizeof(bf16));
    if (!normed) { free(merged); free(projected); return; }
    rmsnorm_batch(normed, projected, merger->layernorm_weight, out_patches, out_size, 1e-5f);

    /* 5. SwiGLU MLP using linear_forward (DRY: 3 linear calls instead of manual loops) */
    bf16* gate = (bf16*)calloc((size_t)out_patches * out_size * 3, sizeof(bf16));
    bf16* up = (bf16*)calloc((size_t)out_patches * out_size * 3, sizeof(bf16));
    if (!gate || !up) {
        free(merged); free(projected); free(normed);
        free(gate); free(up); return;
    }

    TensorWrapper normed_w = WRAP(normed, out_patches, out_size);
    TensorWrapper gate_w = WRAP(gate, out_patches, out_size * 3);
    TensorWrapper up_w = WRAP(up, out_patches, out_size * 3);

    linear_forward(merger->gate_proj, &normed_w.t, &gate_w.t);
    linear_forward(merger->up_proj, &normed_w.t, &up_w.t);

    /* SiLU(gate) * up */
    bf16_silu_batch(gate, gate, (size_t)out_patches * out_size * 3);
    bf16_mul_binary(up, gate, up, (size_t)out_patches * out_size * 3);

    /* 6. Down projection using linear_forward (DRY) */
    TensorWrapper out_w = WRAP(out->data, out_patches, out_size);
    TensorWrapper up_swiglu_w = WRAP(up, out_patches, out_size * 3);
    linear_forward(merger->down_proj, &up_swiglu_w.t, &out_w.t);

    /* Cleanup */
    free(merged);
    free(projected);
    free(normed);
    free(gate);
    free(up);
}

void patch_merger_free(PatchMerger* merger) {
    if (!merger) return;
    linear_free(merger->downsample);
    linear_free(merger->gate_proj);
    linear_free(merger->up_proj);
    linear_free(merger->down_proj);
    free(merger->layernorm_weight);
    free(merger);
}
