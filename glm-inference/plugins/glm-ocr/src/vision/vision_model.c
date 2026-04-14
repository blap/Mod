#include "vision_model.h"
#include "../math/layernorm.h"
#include <stdlib.h>
#include <string.h>

VisionModel* vision_model_create(
    int hidden_size, int depth, int num_heads, int intermediate_size,
    int out_hidden_size, int image_size, int patch_size, int spatial_merge, float rms_norm_eps) {

    if (depth > 24) return NULL;

    VisionModel* model = (VisionModel*)calloc(1, sizeof(VisionModel));
    if (!model) return NULL;

    model->hidden_size = hidden_size;
    model->depth = depth;
    model->num_heads = num_heads;
    model->intermediate_size = intermediate_size;
    model->out_hidden_size = out_hidden_size;
    model->image_size = image_size;
    model->patch_size = patch_size;
    model->spatial_merge_size = spatial_merge;
    model->rms_norm_eps = rms_norm_eps;

    /* Patch Embedding: 3 channels, temporal=2 para GLM-OCR */
    model->patch_embed = patch_embed_create(3, hidden_size, patch_size, 2);
    if (!model->patch_embed) {
        vision_model_free(model);
        return NULL;
    }

    /* Vision Blocks */
    for (int i = 0; i < depth; i++) {
        model->blocks[i] = vision_block_create(hidden_size, num_heads, intermediate_size, 1, rms_norm_eps);
        if (!model->blocks[i]) {
            vision_model_free(model);
            return NULL;
        }
    }

    /* Post-LayerNorm weight */
    model->post_layernorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    if (!model->post_layernorm_weight) {
        vision_model_free(model);
        return NULL;
    }
    for (int i = 0; i < hidden_size; i++) {
        model->post_layernorm_weight[i] = bf16_from_fp32(1.0f);
    }

    /* Patch Merger */
    model->patch_merger = patch_merger_create(hidden_size, out_hidden_size, spatial_merge);
    if (!model->patch_merger) {
        vision_model_free(model);
        return NULL;
    }

    return model;
}

void vision_model_forward(const VisionModel* model, const Tensor* pixel_values, Tensor* out) {
    if (!model || !pixel_values || !out) return;

    int batch = pixel_values->shape[0];
    int hs = model->hidden_size;

    /* DRY: compute output dimensions from input tensor */
    int T_in = pixel_values->shape[2];
    int H_in = pixel_values->shape[3];
    int W_in = pixel_values->shape[4];

    /* Conv3D output: stride = kernel = [T, patch, patch] */
    int T_out = T_in / 2;
    int H_out = H_in / model->patch_size;
    int W_out = W_in / model->patch_size;

    int conv_out_shape[] = {batch, hs, T_out, H_out, W_out};
    Tensor* conv_out = tensor_create(5, conv_out_shape);
    if (!conv_out) return;

    patch_embed_forward(model->patch_embed, pixel_values, conv_out);

    /* Reshape para [batch * num_patches, hidden_size] */
    int total_patches = batch * T_out * H_out * W_out;
    Tensor* x = tensor_create(2, (int[]){total_patches, hs});
    if (!x) { tensor_free(conv_out); return; }

    /* Copiar dados: conv_out é [batch, hs, T, H, W] -> [total, hs] */
    for (int b = 0; b < batch; b++) {
        for (int t = 0; t < T_out; t++) {
            for (int h = 0; h < H_out; h++) {
                for (int w = 0; w < W_out; w++) {
                    int patch_idx = b * (T_out * H_out * W_out) + t * (H_out * W_out) + h * W_out + w;
                    for (int c = 0; c < hs; c++) {
                        int src = (((b * hs + c) * T_out + t) * H_out + h) * W_out + w;
                        x->data[patch_idx * hs + c] = conv_out->data[src];
                    }
                }
            }
        }
    }
    tensor_free(conv_out);

    /* Generate 2D position IDs for RoPE based on actual grid dimensions */
    int merge = model->spatial_merge_size;
    int out_grid_h = H_out / merge;
    int out_grid_w = W_out / merge;
    float* pos_ids = (float*)calloc((size_t)total_patches * 2, sizeof(float));
    if (!pos_ids) { tensor_free(x); return; }

    for (int b = 0; b < batch; b++) {
        for (int gh = 0; gh < out_grid_h; gh++) {
            for (int gw = 0; gw < out_grid_w; gw++) {
                for (int mh = 0; mh < merge; mh++) {
                    for (int mw = 0; mw < merge; mw++) {
                        int patch_idx = b * (T_out * H_out * W_out) + 0 * (H_out * W_out)
                                      + (gh * merge + mh) * W_out + (gw * merge + mw);
                        if (patch_idx < total_patches) {
                            pos_ids[patch_idx * 2 + 0] = (float)(gh * merge + mh);
                            pos_ids[patch_idx * 2 + 1] = (float)(gw * merge + mw);
                        }
                    }
                }
            }
        }
    }

    /* 2. Vision Blocks with RoPE (DRY: single loop for all blocks) */
    for (int i = 0; i < model->depth; i++) {
        Tensor* next_x = tensor_create(2, (int[]){total_patches, hs});
        if (!next_x) { free(pos_ids); tensor_free(x); return; }
        vision_block_forward(model->blocks[i], x, pos_ids, total_patches, next_x);
        tensor_free(x);
        x = next_x;
    }

    free(pos_ids);

    /* 3. Post-LayerNorm */
    rmsnorm_batch(x->data, x->data, model->post_layernorm_weight, total_patches, hs, model->rms_norm_eps);

    /* 4. Patch Merger -> [merged_patches, out_hidden_size] */
    patch_merger_forward(model->patch_merger, x, out, H_out, W_out);

    tensor_free(x);
}

void vision_model_free(VisionModel* model) {
    if (!model) return;
    patch_embed_free(model->patch_embed);
    for (int i = 0; i < model->depth; i++) {
        vision_block_free(model->blocks[i]);
    }
    free(model->post_layernorm_weight);
    patch_merger_free(model->patch_merger);
    free(model);
}
