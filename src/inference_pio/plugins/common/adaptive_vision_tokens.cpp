/* ============================================================================
 * ADAPTIVE VISION TOKENS - Importance-Based Patch Selection
 * ============================================================================
 * 
 * Otimização: Manter patches importantes, reduzir resolução dos outros
 * Ganho: 50-60% no Vision Encoder
 * 
 * Autor: Inference PIO Team
 * Data: 2026-02-28
 * ============================================================================
 */

#include "exports.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// Wrap all exports in extern "C"
extern "C" {

// ============================================================================
// CONSTANTS
// ============================================================================

#define MAX_PATCHES 1024
#define DEFAULT_IMPORTANT_PATCHES 64
#define DEFAULT_DOWNSAMPLE_FACTOR 4

// ============================================================================
// PATCH IMPORTANCE SCORING
// ============================================================================

/**
 * Calculate variance of a patch (importance score).
 * 
 * @form patch Patch data [dim]
 * @form dim Patch dimension
 * @return Variance score
 */
static float calculate_patch_variance(float* patch, int dim) {
    if (!patch || dim <= 0) return 0.0f;
    
    // Calculate mean
    float mean = 0.0f;
    for (int i = 0; i < dim; i++) {
        mean += patch[i];
    }
    mean /= dim;
    
    // Calculate variance
    float variance = 0.0f;
    for (int i = 0; i < dim; i++) {
        float diff = patch[i] - mean;
        variance += diff * diff;
    }
    variance /= dim;
    
    return variance;
}

/**
 * Calculate importance scores for all patches.
 * 
 * @form patches Input patches [N, dim]
 * @form num_patches Number of patches
 * @form patch_dim Patch dimension
 * @form scores Output importance scores [N]
 */
EXPORT void calculate_patch_importance(float* patches, int num_patches, int patch_dim, float* scores) {
    if (!patches || !scores || num_patches <= 0 || patch_dim <= 0) return;
    
    for (int i = 0; i < num_patches; i++) {
        scores[i] = calculate_patch_variance(&patches[i * patch_dim], patch_dim);
    }
}

// ============================================================================
// PATCH SELECTION
// ============================================================================

/**
 * Select top-K important patches.
 *
 * @form patches Input patches [N, dim]
 * @form num_patches Number of input patches
 * @form patch_dim Patch dimension
 * @form num_important Number of important patches to keep
 * @form output_patches Output selected patches [K, dim]
 * @form indices Output indices of selected patches
 * @return Number of selected patches
 */
EXPORT int select_important_patches(
    float* patches,
    int num_patches,
    int patch_dim,
    int num_important,
    float* output_patches,
    int* indices
) {
    if (!patches || !output_patches || num_patches <= 0 || patch_dim <= 0) return 0;
    if (num_important <= 0 || num_important > num_patches) return 0;

    // Allocate scores on heap to avoid stack overflow
    float* scores = (float*)malloc(num_patches * sizeof(float));
    if (!scores) return 0;

    calculate_patch_importance(patches, num_patches, patch_dim, scores);

    // Allocate used array on heap
    int* used = (int*)calloc(num_patches, sizeof(int));
    if (!used) {
        free(scores);
        return 0;
    }

    // Simple selection: copy top-K (could use more efficient algorithm)
    int selected = 0;

    for (int k = 0; k < num_important && selected < num_important; k++) {
        // Find max score among unused
        float max_score = -1.0f;
        int max_idx = -1;

        for (int i = 0; i < num_patches; i++) {
            if (!used[i] && scores[i] > max_score) {
                max_score = scores[i];
                max_idx = i;
            }
        }

        if (max_idx >= 0) {
            // Copy patch
            memcpy(&output_patches[selected * patch_dim],
                   &patches[max_idx * patch_dim],
                   patch_dim * sizeof(float));

            if (indices) indices[selected] = max_idx;
            used[max_idx] = 1;
            selected++;
        }
    }

    // Free heap allocations
    free(used);
    free(scores);

    return selected;
}

/**
 * Downsample less important patches.
 * 
 * @form patches Input patches [N, dim]
 * @form num_patches Number of input patches
 * @form patch_dim Patch dimension
 * @form downsample_factor Downsampling factor (e.g., 4 = 4x reduction)
 * @form output_patches Output downsampled patches
 * @return Number of output patches
 */
EXPORT int downsample_patches(
    float* patches,
    int num_patches,
    int patch_dim,
    int downsample_factor,
    float* output_patches
) {
    if (!patches || !output_patches || num_patches <= 0 || patch_dim <= 0) return 0;
    if (downsample_factor < 1) downsample_factor = 1;
    
    int num_output = (num_patches + downsample_factor - 1) / downsample_factor;
    
    for (int i = 0; i < num_output; i++) {
        int start_idx = i * downsample_factor;
        int count = 0;
        
        // Initialize output to zero
        for (int d = 0; d < patch_dim; d++) {
            output_patches[i * patch_dim + d] = 0.0f;
        }
        
        // Average patches in group
        for (int j = 0; j < downsample_factor && (start_idx + j) < num_patches; j++) {
            for (int d = 0; d < patch_dim; d++) {
                output_patches[i * patch_dim + d] += patches[(start_idx + j) * patch_dim + d];
            }
            count++;
        }
        
        // Normalize
        if (count > 0) {
            for (int d = 0; d < patch_dim; d++) {
                output_patches[i * patch_dim + d] /= count;
            }
        }
    }
    
    return num_output;
}

/**
 * Adaptive token selection: keep important, downsample others.
 *
 * @form patches Input patches [N, dim]
 * @form num_patches Number of input patches
 * @form patch_dim Patch dimension
 * @form num_important Number of important patches to keep
 * @form downsample_factor Downsampling factor for rest
 * @form output_patches Output combined patches
 * @return Total number of output patches
 */
EXPORT int adaptive_token_selection(
    float* patches,
    int num_patches,
    int patch_dim,
    int num_important,
    int downsample_factor,
    float* output_patches
) {
    if (!patches || !output_patches || num_patches <= 0 || patch_dim <= 0) return 0;

    // Allocate indices on heap
    int* indices = (int*)malloc(num_patches * sizeof(int));
    if (!indices) return 0;

    // Allocate important patches on heap (avoid stack overflow)
    float* important_patches = (float*)malloc(num_patches * patch_dim * sizeof(float));
    if (!important_patches) {
        free(indices);
        return 0;
    }

    // Select important patches
    int num_selected = select_important_patches(
        patches, num_patches, patch_dim,
        num_important, important_patches, indices
    );

    // Copy important patches to output
    memcpy(output_patches, important_patches, num_selected * patch_dim * sizeof(float));

    // Mark used patches
    int* used = (int*)calloc(num_patches, sizeof(int));
    if (!used) {
        free(important_patches);
        free(indices);
        return 0;
    }

    for (int i = 0; i < num_selected; i++) {
        if (indices[i] >= 0 && indices[i] < num_patches) {
            used[indices[i]] = 1;
        }
    }

    // Collect remaining patches on heap
    float* remaining = (float*)malloc(num_patches * patch_dim * sizeof(float));
    if (!remaining) {
        free(used);
        free(important_patches);
        free(indices);
        return 0;
    }

    int num_remaining = 0;

    for (int i = 0; i < num_patches; i++) {
        if (!used[i]) {
            memcpy(&remaining[num_remaining * patch_dim],
                   &patches[i * patch_dim],
                   patch_dim * sizeof(float));
            num_remaining++;
        }
    }

    // Downsample remaining on heap
    float* downsampled = (float*)malloc(num_patches * patch_dim * sizeof(float));
    if (!downsampled) {
        free(remaining);
        free(used);
        free(important_patches);
        free(indices);
        return 0;
    }

    int num_downsampled = downsample_patches(
        remaining, num_remaining, patch_dim,
        downsample_factor, downsampled
    );

    // Copy downsampled to output
    memcpy(&output_patches[num_selected * patch_dim],
           downsampled,
           num_downsampled * patch_dim * sizeof(float));

    // Free all heap allocations
    free(downsampled);
    free(remaining);
    free(used);
    free(important_patches);
    free(indices);

    return num_selected + num_downsampled;
}

/**
 * Get version string.
 */
EXPORT const char* adaptive_vision_version() {
    return "1.0.0";
}

} // extern "C"
