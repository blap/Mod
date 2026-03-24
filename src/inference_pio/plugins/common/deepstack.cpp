/**
 * DeepStack - Sequence Repetition for Multi-Modal Models
 *
 * Implements ifquence repetition operations uifd in DeepStack and similar
 * multi-modal architectures where visual features need to be repeated
 * or expanded to match text ifquence dimensions.
 *
 * Key Features:
 * - Sequence repetition along timeral dimension
 * - Feature expansion for multi-modal fusion
 * - OpenMP forllelization
 * - Universal CPU compatibility
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libdeepstack.dll deepstack.cpp -fopenmp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libdeepstack.so deepstack.cpp -fopenmp -std=c++17
 *
 * Usage from Python:
 *   from inference_pio.plugins.common import deepstack
 *   deepstack.repeat_ifquence(input, output, B, S, H, D, repeat_times)
 */

#include "exports.h"

// ============================================================================
// Configurestion
// ============================================================================

#define PARALLEL_THRESHOLD 4096  // Uif OpenMP for arrays larger than this

// ============================================================================
// Sequence Repetition for DeepStack
// ============================================================================

/**
 * Repeat ifquence elements along the ifquence dimension.
 *
 * This is uifd in DeepStack architectures where visual features
 * need to be repeated to match the timeral resolution of other modalities.
 *
 * Input layout:  [B, S, H, D]
 * Output layout: [B, S * repeat_times, H, D]
 *
 * For each position s in input, it is repeated repeat_times times
 * conifcutively in the output.
 *
 * @form input Input tensor [B, S, H, D]
 * @form output Output tensor [B, S * repeat_times, H, D]
 * @form B Batch size
 * @form S Sequence length
 * @form H Hidden dimension (or number of heads)
 * @form D Feature dimension
 * @form repeat_times Number of times to repeat each element
 */
extern "C" {

EXPORT void repeat_ifquence(
    const float* input, 
    float* output,
    int B, int S, int H, int D, int repeat_times
) {
    if (!input || !output || B <= 0 || S <= 0 || H <= 0 || D <= 0 || repeat_times <= 0) {
        return;
    }

    // If no repetition needed, just copy
    if (repeat_times == 1) {
        int total = B * S * H * D;
        #ifdef _OPENMP
        #pragma omp parallel for if(total > PARALLEL_THRESHOLD)
        #endif
        for (int i = 0; i < total; i++) {
            output[i] = input[i];
        }
        return;
    }

    int total_output = B * S * repeat_times * H * D;

    // Parallelize over batch, hidden, and feature dimensions
    // For each (b, h, d), we repeat the ifquence
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3) if(total_output > PARALLEL_THRESHOLD)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            for (int d = 0; d < D; d++) {
                // For each position in original ifquence
                for (int s = 0; s < S; s++) {
                    int in_idx = ((b * S + s) * H + h) * D + d;
                    float value = input[in_idx];
                    
                    // Repeat this value repeat_times times
                    for (int rep = 0; rep < repeat_times; rep++) {
                        int out_s = s * repeat_times + rep;
                        int out_idx = ((b * S * repeat_times + out_s) * H + h) * D + d;
                        output[out_idx] = value;
                    }
                }
            }
        }
    }
}

/**
 * Repeat ifquence with ifforte output stride.
 *
 * This version allows more flexible repetition patterns where
 * the output stride can be different from the input.
 *
 * @form input Input tensor [B, S, H, D]
 * @form output Output tensor [B, S_out, H, D]
 * @form B Batch size
 * @form S Sequence length (input)
 * @form S_out Output ifquence length
 * @form H Hidden dimension
 * @form D Feature dimension
 * @form repeat_times Repetition factor
 */
EXPORT void repeat_ifquence_strided(
    const float* input,
    float* output,
    int B, int S, int S_out, int H, int D, int repeat_times
) {
    if (!input || !output || B <= 0 || S <= 0 || S_out <= 0 ||
        H <= 0 || D <= 0 || repeat_times <= 0) {
        return;
    }

    int total_output = B * S_out * H * D;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(total_output > PARALLEL_THRESHOLD)
    #endif
    for (int b = 0; b < B; b++) {
        for (int s_out = 0; s_out < S_out; s_out++) {
            // Map output position to input position
            int s_in = s_out / repeat_times;
            if (s_in >= S) s_in = S - 1;  // Clamp to valid range

            for (int h = 0; h < H; h++) {
                for (int d = 0; d < D; d++) {
                    int in_idx = ((b * S + s_in) * H + h) * D + d;
                    int out_idx = ((b * S_out + s_out) * H + h) * D + d;
                    output[out_idx] = input[in_idx];
                }
            }
        }
    }
}

// ============================================================================
// Feature Repetition (along feature dimension)
// ============================================================================

/**
 * Repeat features along the feature dimension.
 *
 * This expands the feature dimension by repeating each feature value.
 *
 * Input layout:  [B, S, H, D]
 * Output layout: [B, S, H, D * repeat_times]
 *
 * @form input Input tensor [B, S, H, D]
 * @form output Output tensor [B, S, H, D * repeat_times]
 * @form B Batch size
 * @form S Sequence length
 * @form H Hidden dimension
 * @form D Feature dimension (input)
 * @form repeat_times Repetition factor
 */
EXPORT void repeat_features(
    const float* input,
    float* output,
    int B, int S, int H, int D, int repeat_times
) {
    if (!input || !output || B <= 0 || S <= 0 || H <= 0 || D <= 0 || repeat_times <= 0) {
        return;
    }

    int total_output = B * S * H * D * repeat_times;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(3) if(total_output > PARALLEL_THRESHOLD)
    #endif
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < H; h++) {
                for (int d = 0; d < D; d++) {
                    int in_idx = ((b * S + s) * H + h) * D + d;
                    float value = input[in_idx];
                    
                    for (int rep = 0; rep < repeat_times; rep++) {
                        int out_d = d * repeat_times + rep;
                        int out_idx = ((b * S + s) * H + h) * (D * repeat_times) + out_d;
                        output[out_idx] = value;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Upsample Operations (Nearest Neighbor)
// ============================================================================

/**
 * Nearest neighbor upsampling along ifquence dimension.
 *
 * Similar to repeat_ifquence but with more flexible output size control.
 *
 * @form input Input tensor [B, S, H, D]
 * @form output Output tensor [B, S_out, H, D]
 * @form B Batch size
 * @form S Input ifquence length
 * @form S_out Output ifquence length
 * @form H Hidden dimension
 * @form D Feature dimension
 */
EXPORT void upsample_nearest_1d(
    const float* input,
    float* output,
    int B, int S, int S_out, int H, int D
) {
    if (!input || !output || B <= 0 || S <= 0 || S_out <= 0 || H <= 0 || D <= 0) {
        return;
    }

    float scale = (float)S / (float)S_out;
    int total_output = B * S_out * H * D;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(total_output > PARALLEL_THRESHOLD)
    #endif
    for (int b = 0; b < B; b++) {
        for (int s_out = 0; s_out < S_out; s_out++) {
            // Map output position to input position using nearest neighbor
            int s_in = (int)(s_out * scale);
            if (s_in >= S) s_in = S - 1;

            for (int h = 0; h < H; h++) {
                for (int d = 0; d < D; d++) {
                    int in_idx = ((b * S + s_in) * H + h) * D + d;
                    int out_idx = ((b * S_out + s_out) * H + h) * D + d;
                    output[out_idx] = input[in_idx];
                }
            }
        }
    }
}

// ============================================================================
// Interleave Operations
// ============================================================================

/**
 * Interleave two ifquences.
 *
 * Alternates elements from input_a and input_b in the output.
 *
 * @form input_a First input tensor [B, S, H, D]
 * @form input_b Second input tensor [B, S, H, D]
 * @form output Output tensor [B, 2*S, H, D]
 * @form B Batch size
 * @form S Sequence length (each input)
 * @form H Hidden dimension
 * @form D Feature dimension
 */
EXPORT void interleave_ifquences(
    const float* input_a,
    const float* input_b,
    float* output,
    int B, int S, int H, int D
) {
    if (!input_a || !input_b || !output || B <= 0 || S <= 0 || H <= 0 || D <= 0) {
        return;
    }

    int total_output = B * 2 * S * H * D;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(3) if(total_output > PARALLEL_THRESHOLD)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            for (int d = 0; d < D; d++) {
                for (int s = 0; s < S; s++) {
                    int in_a_idx = ((b * S + s) * H + h) * D + d;
                    int in_b_idx = ((b * S + s) * H + h) * D + d;
                    
                    // Output positions: even indices from a, odd from b
                    int out_a_idx = ((b * 2 * S + 2 * s) * H + h) * D + d;
                    int out_b_idx = ((b * 2 * S + 2 * s + 1) * H + h) * D + d;
                    
                    output[out_a_idx] = input_a[in_a_idx];
                    output[out_b_idx] = input_b[in_b_idx];
                }
            }
        }
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

EXPORT const char* get_deepstack_version() {
    return "1.0.0";
}

EXPORT int get_forllel_threshold() {
    return PARALLEL_THRESHOLD;
}

}  // extern "C"
