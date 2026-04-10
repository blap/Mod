#include "patch_merger.h"
#include "../core/bfloat16.h"
#include "../math/elementwise.h"
#include "../math/layernorm.h"
#include <stdlib.h>
#include <string.h>

PatchMerger* patch_merger_create(int input_size, int output_size, int spatial_merge) {
    PatchMerger* merger = (PatchMerger*)calloc(1, sizeof(PatchMerger));
    if (!merger) return NULL;

    merger->input_size = input_size;
    merger->output_size = output_size;
    merger->spatial_merge = spatial_merge;

    /* Linear projection: input_size -> output_size */
    merger->proj_linear = linear_create(input_size, output_size, 1);
    /* SwiGLU MLP */
    merger->gate_linear = linear_create(output_size, output_size * 3, 1);
    merger->up_linear = linear_create(output_size, output_size * 3, 1);
    merger->down_linear = linear_create(output_size * 3, output_size, 1);

    /* LayerNorm weight */
    merger->layernorm_weight = (bf16*)calloc(output_size, sizeof(bf16));
    if (!merger->layernorm_weight) {
        patch_merger_free(merger);
        return NULL;
    }
    for (int i = 0; i < output_size; i++) {
        merger->layernorm_weight[i] = bf16_from_fp32(1.0f);
    }

    if (!merger->proj_linear || !merger->gate_linear ||
        !merger->up_linear || !merger->down_linear) {
        patch_merger_free(merger);
        return NULL;
    }

    return merger;
}

void patch_merger_forward(const PatchMerger* merger, const Tensor* x, Tensor* out) {
    if (!merger || !x || !out) return;

    int in_size = merger->input_size;
    int out_size = merger->output_size;
    int merge = merger->spatial_merge;
    int merge_sq = merge * merge;

    int total_patches = x->shape[0];
    int out_patches = total_patches / merge_sq;

    /* 1. Spatial merge: average pooling over 2x2 patches
     * Input:  [total_patches, in_size]
     * Output: [out_patches, in_size]
     */
    bf16* merged = (bf16*)calloc((size_t)out_patches * in_size, sizeof(bf16));
    if (!merged) return;

    for (int i = 0; i < out_patches; i++) {
        for (int d = 0; d < in_size; d++) {
            float sum = 0.0f;
            for (int j = 0; j < merge_sq; j++) {
                int src_idx = (i * merge_sq + j) * in_size + d;
                if (src_idx < (int)x->size) {
                    sum += bf16_to_fp32(x->data[src_idx]);
                }
            }
            merged[i * in_size + d] = bf16_from_fp32(sum / (float)merge_sq);
        }
    }

    /* 2. Project: [out_patches, in_size] -> [out_patches, out_size] */
    Tensor merged_tensor;
    merged_tensor.data = merged;
    merged_tensor.shape = (int[]){out_patches, in_size};
    merged_tensor.ndim = 2;
    merged_tensor.size = (size_t)out_patches * in_size;
    merged_tensor.owns_data = 0;
    merged_tensor.strides = NULL;

    bf16* projected = (bf16*)calloc((size_t)out_patches * out_size, sizeof(bf16));
    if (!projected) { free(merged); return; }

    Tensor proj_tensor;
    proj_tensor.data = projected;
    proj_tensor.shape = (int[]){out_patches, out_size};
    proj_tensor.ndim = 2;
    proj_tensor.size = (size_t)out_patches * out_size;
    proj_tensor.owns_data = 0;
    proj_tensor.strides = NULL;

    /* Linear projection manually: out = merged @ W^T + bias */
    /* Using linear_forward requires tensor ownership, so do it manually */
    {
        int M = out_patches;
        int K = in_size;
        int N = out_size;
        const Tensor* W = merger->proj_linear->weight;
        const Tensor* B = merger->proj_linear->bias;

        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float acc = B ? bf16_to_fp32(B->data[n]) : 0.0f;
                for (int k = 0; k < K; k++) {
                    /* W is [out_features, in_features] = [N, K] */
                    float w = bf16_to_fp32(W->data[n * K + k]);
                    float x_val = bf16_to_fp32(merged[m * K + k]);
                    acc += w * x_val;
                }
                projected[m * N + n] = bf16_from_fp32(acc);
            }
        }
    }

    /* 3. GELU activation */
    bf16_gelu_batch(projected, projected, (size_t)out_patches * out_size);

    /* 4. LayerNorm */
    bf16* normed = (bf16*)calloc((size_t)out_patches * out_size, sizeof(bf16));
    if (!normed) { free(merged); free(projected); return; }
    rmsnorm_batch(normed, projected, merger->layernorm_weight, out_patches, out_size, 1e-5f);

    /* 5. SwiGLU MLP: gate, up, down */
    bf16* gate = (bf16*)calloc((size_t)out_patches * out_size * 3, sizeof(bf16));
    bf16* up = (bf16*)calloc((size_t)out_patches * out_size * 3, sizeof(bf16));
    if (!gate || !up) {
        free(merged); free(projected); free(normed);
        free(gate); free(up); return;
    }

    /* gate = normed @ W_gate^T + b_gate */
    {
        int M = out_patches;
        int K = out_size;
        int N = out_size * 3;
        const Tensor* W = merger->gate_linear->weight;
        const Tensor* B = merger->gate_linear->bias;

        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float acc = B ? bf16_to_fp32(B->data[n]) : 0.0f;
                for (int k = 0; k < K; k++) {
                    float w = bf16_to_fp32(W->data[n * K + k]);
                    float x_val = bf16_to_fp32(normed[m * K + k]);
                    acc += w * x_val;
                }
                gate[m * N + n] = bf16_from_fp32(acc);
            }
        }
    }

    /* up = normed @ W_up^T + b_up */
    {
        int M = out_patches;
        int K = out_size;
        int N = out_size * 3;
        const Tensor* W = merger->up_linear->weight;
        const Tensor* B = merger->up_linear->bias;

        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float acc = B ? bf16_to_fp32(B->data[n]) : 0.0f;
                for (int k = 0; k < K; k++) {
                    float w = bf16_to_fp32(W->data[n * K + k]);
                    float x_val = bf16_to_fp32(normed[m * K + k]);
                    acc += w * x_val;
                }
                up[m * N + n] = bf16_from_fp32(acc);
            }
        }
    }

    /* SiLU(gate) * up */
    bf16_silu_batch(gate, gate, (size_t)out_patches * out_size * 3);
    bf16_mul_binary(up, gate, up, (size_t)out_patches * out_size * 3);

    /* down: up @ W_down^T + b_down */
    {
        int M = out_patches;
        int K = out_size * 3;
        int N = out_size;
        const Tensor* W = merger->down_linear->weight;
        const Tensor* B = merger->down_linear->bias;

        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float acc = B ? bf16_to_fp32(B->data[n]) : 0.0f;
                for (int k = 0; k < K; k++) {
                    float w = bf16_to_fp32(W->data[n * K + k]);
                    float x_val = bf16_to_fp32(up[m * K + k]);
                    acc += w * x_val;
                }
                out->data[m * N + n] = bf16_from_fp32(acc);
            }
        }
    }

    free(merged);
    free(projected);
    free(normed);
    free(gate);
    free(up);
}

void patch_merger_free(PatchMerger* merger) {
    if (!merger) return;
    linear_free(merger->proj_linear);
    linear_free(merger->gate_linear);
    linear_free(merger->up_linear);
    linear_free(merger->down_linear);
    free(merger->layernorm_weight);
    free(merger);
}
