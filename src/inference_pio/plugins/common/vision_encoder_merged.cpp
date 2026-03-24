/**
 * =============================================================================
 * VISION PATCH MERGING - 2x2 Average Pooling for Vision Tokens
 * =============================================================================
 *
 * Implementation C++ for Vision Patch Merging para Qwen3-VL-2B.
 *
 * Este módulo fornece:
 * - Merge de 256 patches → 64 patches (pooling 2x2)
 * - Redução de tokens visuais para inferência mais rápida
 * - Preservação de informações importantes via média ponderada
 * - Suporte a múltiplas estratégias de merging
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-01
 * =============================================================================
 */

#include "exports.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

// OpenMP support for parallel patch processing
#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// CONSTANTS
// ============================================================================

#define DEFAULT_PATCH_DIM 1024
#define DEFAULT_GRID_SIZE 16  // 16x16 = 256 patches
#define MERGED_GRID_SIZE 8    // 8x8 = 64 merged patches
#define POOL_SIZE 2           // 2x2 pooling

// ============================================================================
// TENSOR STRUCTURE (simplified for C compatibility)
// ============================================================================

typedef struct {
    float* data;      // Pointer to data
    int* shape;       // Shape array [batch, patches, dim]
    int ndim;         // Number of dimensions
    int total_size;   // Total number of elements
    int allocated;    // Whether data is owned by this struct
} Tensor;

// ============================================================================
// TENSOR HELPERS
// ============================================================================

/**
 * Create a new tensor.
 *
 * @param shape Shape array
 * @param ndim Number of dimensions
 * @return New tensor, NULL on failure
 */
static Tensor* tensor_create(int* shape, int ndim) {
    if (shape == NULL || ndim <= 0) {
        return NULL;
    }

    Tensor* tensor = (Tensor*)malloc(sizeof(Tensor));
    if (tensor == NULL) {
        return NULL;
    }

    tensor->ndim = ndim;
    tensor->shape = (int*)malloc(ndim * sizeof(int));
    if (tensor->shape == NULL) {
        free(tensor);
        return NULL;
    }

    tensor->total_size = 1;
    for (int i = 0; i < ndim; i++) {
        tensor->shape[i] = shape[i];
        tensor->total_size *= shape[i];
    }

    tensor->data = (float*)malloc(tensor->total_size * sizeof(float));
    if (tensor->data == NULL) {
        free(tensor->shape);
        free(tensor);
        return NULL;
    }

    tensor->allocated = 1;
    memset(tensor->data, 0, tensor->total_size * sizeof(float));

    return tensor;
}

/**
 * Create tensor from existing data (no copy).
 *
 * @param data Data pointer
 * @param shape Shape array
 * @param ndim Number of dimensions
 * @return New tensor wrapping data
 */
static Tensor* tensor_wrap(float* data, int* shape, int ndim) {
    if (data == NULL || shape == NULL || ndim <= 0) {
        return NULL;
    }

    Tensor* tensor = (Tensor*)malloc(sizeof(Tensor));
    if (tensor == NULL) {
        return NULL;
    }

    tensor->ndim = ndim;
    tensor->shape = (int*)malloc(ndim * sizeof(int));
    if (tensor->shape == NULL) {
        free(tensor);
        return NULL;
    }

    tensor->total_size = 1;
    for (int i = 0; i < ndim; i++) {
        tensor->shape[i] = shape[i];
        tensor->total_size *= shape[i];
    }

    tensor->data = data;
    tensor->allocated = 0;  // Don't own data

    return tensor;
}

/**
 * Free tensor resources.
 *
 * @param tensor Tensor to free
 */
static void tensor_free(Tensor* tensor) {
    if (tensor == NULL) {
        return;
    }

    if (tensor->allocated && tensor->data != NULL) {
        free(tensor->data);
    }
    if (tensor->shape != NULL) {
        free(tensor->shape);
    }
    free(tensor);
}

// ============================================================================
// PATCH MERGING - 2x2 AVERAGE POOLING
// ============================================================================

/**
 * Merge vision patches using 2x2 average pooling.
 *
 * Reduces 256 patches (16x16 grid) to 64 patches (8x8 grid).
 * Each merged patch is the average of 4 neighboring patches.
 *
 * @param patches Input patches [batch, num_patches, dim]
 * @param batch Batch size
 * @param num_patches Number of input patches (256 for 16x16)
 * @param patch_dim Patch dimension (1024 for SigLIP2)
 * @param grid_h Input grid height (16)
 * @param grid_w Input grid width (16)
 * @return Merged patches [batch, num_patches/4, dim]
 */
EXPORT Tensor* merge_patches_2x2(Tensor* patches) {
    if (patches == NULL || patches->data == NULL || patches->ndim < 3) {
        return NULL;
    }

    int batch = patches->shape[0];
    int num_patches = patches->shape[1];
    int patch_dim = patches->shape[2];

    // Calculate grid dimensions
    int grid_size = (int)sqrt((float)num_patches);
    if (grid_size * grid_size != num_patches) {
        return NULL;  // Not a square grid
    }

    if (grid_size % 2 != 0) {
        return NULL;  // Grid size must be even for 2x2 pooling
    }

    int merged_grid_size = grid_size / 2;
    int merged_patches = merged_grid_size * merged_grid_size;

    // Create output tensor
    int out_shape[3] = {batch, merged_patches, patch_dim};
    Tensor* merged = tensor_create(out_shape, 3);
    if (merged == NULL) {
        return NULL;
    }

    // 2x2 average pooling with OpenMP parallelization
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3)
    #endif
    for (int b = 0; b < batch; b++) {
        for (int mh = 0; mh < merged_grid_size; mh++) {
            for (int mw = 0; mw < merged_grid_size; mw++) {
                int merged_idx = (mh * merged_grid_size + mw);
                
                // Calculate source patch indices (2x2 block)
                int h0 = mh * 2;
                int w0 = mw * 2;
                int src_indices[4] = {
                    h0 * grid_size + w0,           // Top-left
                    h0 * grid_size + w0 + 1,       // Top-right
                    (h0 + 1) * grid_size + w0,     // Bottom-left
                    (h0 + 1) * grid_size + w0 + 1  // Bottom-right
                };

                // Average pooling for each dimension
                for (int d = 0; d < patch_dim; d++) {
                    float sum = 0.0f;
                    
                    for (int p = 0; p < 4; p++) {
                        int src_idx = ((b * num_patches + src_indices[p]) * patch_dim + d);
                        sum += patches->data[src_idx];
                    }

                    int out_idx = ((b * merged_patches + merged_idx) * patch_dim + d);
                    merged->data[out_idx] = sum * 0.25f;  // Average
                }
            }
        }
    }

    return merged;
}

/**
 * Merge patches with weighted average (center-weighted).
 *
 * Gives more weight to center patches in 2x2 block.
 *
 * @param patches Input patches
 * @param weights Weight array [4] for 2x2 block
 * @return Merged patches
 */
EXPORT Tensor* merge_patches_weighted(Tensor* patches, float* weights) {
    if (patches == NULL || patches->data == NULL || patches->ndim < 3) {
        return NULL;
    }

    if (weights == NULL) {
        // Fallback to uniform weights
        return merge_patches_2x2(patches);
    }

    int batch = patches->shape[0];
    int num_patches = patches->shape[1];
    int patch_dim = patches->shape[2];

    int grid_size = (int)sqrt((float)num_patches);
    if (grid_size * grid_size != num_patches || grid_size % 2 != 0) {
        return NULL;
    }

    int merged_grid_size = grid_size / 2;
    int merged_patches = merged_grid_size * merged_grid_size;

    // Calculate weight sum for normalization
    float weight_sum = 0.0f;
    for (int i = 0; i < 4; i++) {
        weight_sum += weights[i];
    }
    float inv_weight_sum = 1.0f / weight_sum;

    // Create output tensor
    int out_shape[3] = {batch, merged_patches, patch_dim};
    Tensor* merged = tensor_create(out_shape, 3);
    if (merged == NULL) {
        return NULL;
    }

    // Weighted average pooling
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3)
    #endif
    for (int b = 0; b < batch; b++) {
        for (int mh = 0; mh < merged_grid_size; mh++) {
            for (int mw = 0; mw < merged_grid_size; mw++) {
                int merged_idx = (mh * merged_grid_size + mw);
                int h0 = mh * 2;
                int w0 = mw * 2;

                for (int d = 0; d < patch_dim; d++) {
                    float weighted_sum = 0.0f;

                    // Top-left
                    int idx0 = (b * num_patches + h0 * grid_size + w0) * patch_dim + d;
                    weighted_sum += patches->data[idx0] * weights[0];

                    // Top-right
                    int idx1 = (b * num_patches + h0 * grid_size + w0 + 1) * patch_dim + d;
                    weighted_sum += patches->data[idx1] * weights[1];

                    // Bottom-left
                    int idx2 = (b * num_patches + (h0 + 1) * grid_size + w0) * patch_dim + d;
                    weighted_sum += patches->data[idx2] * weights[2];

                    // Bottom-right
                    int idx3 = (b * num_patches + (h0 + 1) * grid_size + w0 + 1) * patch_dim + d;
                    weighted_sum += patches->data[idx3] * weights[3];

                    int out_idx = ((b * merged_patches + merged_idx) * patch_dim + d);
                    merged->data[out_idx] = weighted_sum * inv_weight_sum;
                }
            }
        }
    }

    return merged;
}

/**
 * Merge patches using max pooling (preserves strongest features).
 *
 * @param patches Input patches
 * @return Merged patches with max pooling
 */
EXPORT Tensor* merge_patches_max(Tensor* patches) {
    if (patches == NULL || patches->data == NULL || patches->ndim < 3) {
        return NULL;
    }

    int batch = patches->shape[0];
    int num_patches = patches->shape[1];
    int patch_dim = patches->shape[2];

    int grid_size = (int)sqrt((float)num_patches);
    if (grid_size * grid_size != num_patches || grid_size % 2 != 0) {
        return NULL;
    }

    int merged_grid_size = grid_size / 2;
    int merged_patches = merged_grid_size * merged_grid_size;

    // Create output tensor
    int out_shape[3] = {batch, merged_patches, patch_dim};
    Tensor* merged = tensor_create(out_shape, 3);
    if (merged == NULL) {
        return NULL;
    }

    // Max pooling
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3)
    #endif
    for (int b = 0; b < batch; b++) {
        for (int mh = 0; mh < merged_grid_size; mh++) {
            for (int mw = 0; mw < merged_grid_size; mw++) {
                int merged_idx = (mh * merged_grid_size + mw);
                int h0 = mh * 2;
                int w0 = mw * 2;

                for (int d = 0; d < patch_dim; d++) {
                    float max_val = -1e30f;

                    // Check all 4 patches
                    int indices[4] = {
                        (b * num_patches + h0 * grid_size + w0) * patch_dim + d,
                        (b * num_patches + h0 * grid_size + w0 + 1) * patch_dim + d,
                        (b * num_patches + (h0 + 1) * grid_size + w0) * patch_dim + d,
                        (b * num_patches + (h0 + 1) * grid_size + w0 + 1) * patch_dim + d
                    };

                    for (int p = 0; p < 4; p++) {
                        if (patches->data[indices[p]] > max_val) {
                            max_val = patches->data[indices[p]];
                        }
                    }

                    int out_idx = ((b * merged_patches + merged_idx) * patch_dim + d);
                    merged->data[out_idx] = max_val;
                }
            }
        }
    }

    return merged;
}

// ============================================================================
// DIRECT ARRAY INTERFACE (for Python FFI)
// ============================================================================

/**
 * Merge patches - direct array interface.
 *
 * @param input_data Input patches [batch, num_patches, dim]
 * @param output_data Output merged patches [batch, num_patches/4, dim]
 * @param batch Batch size
 * @param num_patches Number of input patches
 * @param patch_dim Patch dimension
 * @return 0 on success, -1 on failure
 */
EXPORT int merge_patches_2x2_array(
    float* input_data,
    float* output_data,
    int batch,
    int num_patches,
    int patch_dim
) {
    if (input_data == NULL || output_data == NULL) {
        return -1;
    }

    int grid_size = (int)sqrt((float)num_patches);
    if (grid_size * grid_size != num_patches || grid_size % 2 != 0) {
        return -1;
    }

    int merged_grid_size = grid_size / 2;
    int merged_patches = merged_grid_size * merged_grid_size;

    // 2x2 average pooling
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3)
    #endif
    for (int b = 0; b < batch; b++) {
        for (int mh = 0; mh < merged_grid_size; mh++) {
            for (int mw = 0; mw < merged_grid_size; mw++) {
                int merged_idx = (mh * merged_grid_size + mw);
                int h0 = mh * 2;
                int w0 = mw * 2;

                int src_indices[4] = {
                    h0 * grid_size + w0,
                    h0 * grid_size + w0 + 1,
                    (h0 + 1) * grid_size + w0,
                    (h0 + 1) * grid_size + w0 + 1
                };

                for (int d = 0; d < patch_dim; d++) {
                    float sum = 0.0f;
                    
                    for (int p = 0; p < 4; p++) {
                        int src_idx = ((b * num_patches + src_indices[p]) * patch_dim + d);
                        sum += input_data[src_idx];
                    }

                    int out_idx = ((b * merged_patches + merged_idx) * patch_dim + d);
                    output_data[out_idx] = sum * 0.25f;
                }
            }
        }
    }

    return 0;
}

/**
 * Get expected output size for merged patches.
 *
 * @param num_patches Input number of patches
 * @return Output number of patches (num_patches / 4)
 */
EXPORT int get_merged_patch_count(int num_patches) {
    return num_patches / 4;
}

/**
 * Get memory requirement for merged patches.
 *
 * @param batch Batch size
 * @param num_patches Input number of patches
 * @param patch_dim Patch dimension
 * @return Memory size in bytes
 */
EXPORT size_t get_merged_memory_size(int batch, int num_patches, int patch_dim) {
    int merged_patches = num_patches / 4;
    return (size_t)batch * merged_patches * patch_dim * sizeof(float);
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_vision_patch_merge_version() {
    return "1.0.0";
}
