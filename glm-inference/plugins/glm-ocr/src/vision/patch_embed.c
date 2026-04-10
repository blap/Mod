#include "patch_embed.h"
#include "../core/bfloat16.h"
#include <stdlib.h>
#include <string.h>

PatchEmbed* patch_embed_create(int in_channels, int hidden_size, int patch_size, int temporal_size) {
    PatchEmbed* pe = (PatchEmbed*)calloc(1, sizeof(PatchEmbed));
    if (!pe) return NULL;

    pe->in_channels = in_channels;
    pe->hidden_size = hidden_size;
    pe->patch_size = patch_size;
    pe->temporal_size = temporal_size;

    /* Conv3D: in_channels -> hidden_size, kernel=stride=[T, P, P], no padding */
    pe->conv = conv3d_create(
        in_channels, hidden_size,
        temporal_size, patch_size, patch_size,
        temporal_size, patch_size, patch_size,
        0, 0, 0,
        1  /* with bias */
    );
    if (!pe->conv) {
        free(pe);
        return NULL;
    }

    return pe;
}

void patch_embed_forward(const PatchEmbed* pe, const Tensor* pixel_values, Tensor* out) {
    if (!pe || !pe->conv || !pixel_values || !out) return;

    /* Conv3d forward: [B, C, T, H, W] -> [B, hidden, T_out, H_out, W_out] */
    conv3d_forward(pe->conv, pixel_values, out);
}

void patch_embed_load_weights(PatchEmbed* pe, const bf16* conv_weight, const bf16* conv_bias) {
    if (!pe || !pe->conv) return;

    if (pe->conv->weight && conv_weight) {
        size_t n = pe->conv->weight->size;
        memcpy(pe->conv->weight->data, conv_weight, n * sizeof(bf16));
    }
    if (pe->conv->bias && conv_bias) {
        size_t n = pe->conv->bias->size;
        memcpy(pe->conv->bias->data, conv_bias, n * sizeof(bf16));
    }
}

void patch_embed_free(PatchEmbed* pe) {
    if (!pe) return;
    conv3d_free(pe->conv);
    free(pe);
}
