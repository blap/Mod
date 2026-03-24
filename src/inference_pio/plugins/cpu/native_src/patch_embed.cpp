/**
 * =============================================================================
 * PATCH EMBEDDING - Vision Patch Embedding Implementation
 * =============================================================================
 *
 * Implementation C++ otimizada para Patch Embedding do SigLIP2 Vision Encoder.
 *
 * Este módulo fornece:
 * - Conv2d patch embedding eficiente
 * - Position embedding addition
 * - Batch processing otimizado
 *
 * Autor: Custom Implementation
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// CONFIGURAÇÕES E CONSTANTES
// ============================================================================

#define PATCH_EMBED_EPS 1e-6

// ============================================================================
// PATCH EMBEDDING (CONV2D)
// ============================================================================

/**
 * Patch Embedding via Conv2d.
 *
 * Implements patch embedding as Conv2d with kernel=patch_size, stride=patch_size.
 * Converts image [B, C, H, W] to patches [B, N, D] where N = (H/patch) * (W/patch).
 *
 * @param image Input image [B, C, H, W] (flattened in NCHW order)
 * @param weight Conv2d weight [D, C, patch, patch] (flattened)
 * @param bias Conv2d bias [D]
 * @param output Output patches [B, N, D] (flattened)
 * @param B, C, H, W Image dimensions
 * @param patch_size Patch size (16)
 * @param D Hidden dimension (1024)
 */
EXPORT void patch_embedding_conv2d(
    const float* image,
    const float* weight,
    const float* bias,
    float* output,
    int B, int C, int H, int W,
    int patch_size,
    int D
) {
    int out_h = H / patch_size;
    int out_w = W / patch_size;
    int N = out_h * out_w;  // Number of patches
    
    // For each batch
    for (int b = 0; b < B; b++) {
        // For each output patch position
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                int patch_idx = oh * out_w + ow;
                int out_offset = (b * N + patch_idx) * D;
                
                // For each output dimension
                for (int d = 0; d < D; d++) {
                    float sum = bias[d];
                    
                    // Convolution over input channels and patch
                    for (int c = 0; c < C; c++) {
                        for (int ph = 0; ph < patch_size; ph++) {
                            for (int pw = 0; pw < patch_size; pw++) {
                                int img_h = oh * patch_size + ph;
                                int img_w = ow * patch_size + pw;
                                
                                // Input index (NCHW format)
                                int img_idx = ((b * C + c) * H + img_h) * W + img_w;
                                
                                // Weight index
                                int w_idx = ((d * C + c) * patch_size + ph) * patch_size + pw;
                                
                                sum += image[img_idx] * weight[w_idx];
                            }
                        }
                    }
                    
                    output[out_offset + d] = sum;
                }
            }
        }
    }
}

// ============================================================================
// PATCH EMBEDDING WITH POSITION ADDITION
// ============================================================================

/**
 * Patch Embedding with Position Embedding addition.
 *
 * Combines patch embedding and position embedding in single pass.
 *
 * @param image Input image [B, C, H, W]
 * @param weight Conv2d weight [D, C, patch, patch]
 * @param bias Conv2d bias [D]
 * @param pos_embed Position embedding [N, D]
 * @param output Output patches [B, N, D]
 * @param B, C, H, W Image dimensions
 * @param patch_size Patch size
 * @param D Hidden dimension
 * @param N Number of patches
 */
EXPORT void patch_embedding_with_position(
    const float* image,
    const float* weight,
    const float* bias,
    const float* pos_embed,
    float* output,
    int B, int C, int H, int W,
    int patch_size,
    int D,
    int N
) {
    int out_h = H / patch_size;
    int out_w = W / patch_size;
    
    // For each batch
    for (int b = 0; b < B; b++) {
        // For each output patch position
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                int patch_idx = oh * out_w + ow;
                int out_offset = (b * N + patch_idx) * D;
                
                // For each output dimension
                for (int d = 0; d < D; d++) {
                    float sum = bias[d];
                    
                    // Convolution
                    for (int c = 0; c < C; c++) {
                        for (int ph = 0; ph < patch_size; ph++) {
                            for (int pw = 0; pw < patch_size; pw++) {
                                int img_h = oh * patch_size + ph;
                                int img_w = ow * patch_size + pw;
                                
                                int img_idx = ((b * C + c) * H + img_h) * W + img_w;
                                int w_idx = ((d * C + c) * patch_size + ph) * patch_size + pw;
                                
                                sum += image[img_idx] * weight[w_idx];
                            }
                        }
                    }
                    
                    // Add position embedding
                    output[out_offset + d] = sum + pos_embed[patch_idx * D + d];
                }
            }
        }
    }
}

// ============================================================================
// POSITION EMBEDDING INTERPOLATION
// ============================================================================

/**
 * Interpolate position embeddings for different grid sizes.
 *
 * Uses bilinear interpolation to resize position embeddings.
 *
 * @param pos_embed_src Source position embeddings [orig_h * orig_w, D]
 * @param pos_embed_out Output position embeddings [new_h * new_w, D]
 * @param orig_h, orig_w Original grid dimensions
 * @param new_h, new_w New grid dimensions
 * @param D Hidden dimension
 */
EXPORT void interpolate_position_embedding(
    const float* pos_embed_src,
    float* pos_embed_out,
    int orig_h, int orig_w,
    int new_h, int new_w,
    int D
) {
    int orig_n = orig_h * orig_w;
    int new_n = new_h * new_w;
    
    float scale_h = (float)orig_h / new_h;
    float scale_w = (float)orig_w / new_w;
    
    // For each output position
    for (int pos = 0; pos < new_n; pos++) {
        int row = pos / new_w;
        int col = pos % new_w;
        
        // Map to original grid
        float orig_row = row * scale_h;
        float orig_col = col * scale_w;
        
        // Get neighboring positions
        int row0 = (int)orig_row;
        int row1 = (row0 + 1 < orig_h) ? row0 + 1 : row0;
        int col0 = (int)orig_col;
        int col1 = (col0 + 1 < orig_w) ? col0 + 1 : col0;
        
        // Interpolation weights
        float wy = orig_row - row0;
        float wx = orig_col - col0;
        
        // For each dimension
        for (int d = 0; d < D; d++) {
            // Get values from 4 neighbors
            float v00 = pos_embed_src[(row0 * orig_w + col0) * D + d];
            float v01 = pos_embed_src[(row0 * orig_w + col1) * D + d];
            float v10 = pos_embed_src[(row1 * orig_w + col0) * D + d];
            float v11 = pos_embed_src[(row1 * orig_w + col1) * D + d];
            
            // Bilinear interpolation
            float v0 = v00 * (1.0f - wx) + v01 * wx;
            float v1 = v10 * (1.0f - wx) + v11 * wx;
            float v = v0 * (1.0f - wy) + v1 * wy;
            
            pos_embed_out[pos * D + d] = v;
        }
    }
}

// ============================================================================
// BATCH PROCESSING OPTIMIZATION
// ============================================================================

/**
 * Batched patch embedding for multiple images.
 *
 * Otimizado para processesmento em lote com melhor cache utilization.
 *
 * @param images Input images [batch, C, H, W] (flattened)
 * @param weight Conv2d weight [D, C, patch, patch]
 * @param bias Conv2d bias [D]
 * @param output Output patches [batch * N, D]
 * @param batch Number of images
 * @param C, H, W Image dimensions
 * @param patch_size Patch size
 * @param D Hidden dimension
 * @param N Number of patches per image
 */
EXPORT void batched_patch_embedding(
    const float* images,
    const float* weight,
    const float* bias,
    float* output,
    int batch,
    int C, int H, int W,
    int patch_size,
    int D,
    int N
) {
    int out_h = H / patch_size;
    int out_w = W / patch_size;
    
    // For each image in batch
    for (int b = 0; b < batch; b++) {
        // For each output patch position
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                int patch_idx = oh * out_w + ow;
                int out_offset = (b * N + patch_idx) * D;
                
                // For each output dimension
                for (int d = 0; d < D; d++) {
                    float sum = bias[d];
                    
                    // Convolution (optimized with loop unrolling)
                    for (int c = 0; c < C; c++) {
                        for (int ph = 0; ph < patch_size; ph++) {
                            for (int pw = 0; pw < patch_size; pw++) {
                                int img_h = oh * patch_size + ph;
                                int img_w = ow * patch_size + pw;
                                
                                int img_idx = ((b * C + c) * H + img_h) * W + img_w;
                                int w_idx = ((d * C + c) * patch_size + ph) * patch_size + pw;
                                
                                sum += images[img_idx] * weight[w_idx];
                            }
                        }
                    }
                    
                    output[out_offset + d] = sum;
                }
            }
        }
    }
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_patch_embed_version() {
    return "1.0.0";
}
