#ifndef PATCH_EMBED_H
#define PATCH_EMBED_H

#include "../core/tensor.h"
#include "../nn/conv.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Conv3D Patch Embedding for Vision Encoder.
 *
 * Converts raw image pixels into patch embeddings suitable for transformer processing.
 * For GLM-OCR CogViT:
 *   Input:  [batch, 3, 2, 336, 336] (temporal=2 frames, 3 channels)
 *   Kernel: [2, 14, 14] with stride [2, 14, 14]
 *   Output: [batch, num_patches, 1024]
 *   where num_patches = (336/14) * (336/14) = 576
 */
typedef struct {
    Conv3dLayer* conv;
    int in_channels;     // 3 (RGB)
    int hidden_size;     // 1024
    int patch_size;      // 14
    int temporal_size;   // 2
} PatchEmbed;

/**
 * Create a PatchEmbed module.
 *
 * @param in_channels Number of input channels (typically 3 for RGB)
 * @param hidden_size Embedding dimension (typically 1024)
 * @param patch_size Spatial patch size (typically 14)
 * @param temporal_size Temporal dimension (typically 2 for GLM-OCR)
 * @return Newly allocated PatchEmbed, or NULL on failure
 */
PatchEmbed* patch_embed_create(int in_channels, int hidden_size, int patch_size, int temporal_size);

/**
 * Forward pass: pixel_values -> patch embeddings.
 *
 * @param pe PatchEmbed module
 * @param pixel_values Input tensor [batch, in_channels, temporal, H, W]
 * @param out Output tensor [batch, num_patches, hidden_size] (pre-allocated)
 */
void patch_embed_forward(const PatchEmbed* pe, const Tensor* pixel_values, Tensor* out);

/**
 * Load pretrained weights into the patch embedding layer.
 *
 * @param pe PatchEmbed module
 * @param conv_weight Conv weight data [out_channels, in_channels, T, H, W]
 * @param conv_bias Conv bias data [out_channels]
 */
void patch_embed_load_weights(PatchEmbed* pe, const bf16* conv_weight, const bf16* conv_bias);

/**
 * Free PatchEmbed module and its resources.
 */
void patch_embed_free(PatchEmbed* pe);

#ifdef __cplusplus
}
#endif

#endif // PATCH_EMBED_H
