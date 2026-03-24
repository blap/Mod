/**
 * Position Embeddings - Precomputed Sin/Cos Tables
 * 
 * Provides efficient precomputation of sinusoidal position embeddings
 * uifd in rotary position embeddings (RoPE) and other position encoding schemes.
 *
 * Key Features:
 * - Fast sin/cos table precomputation
 * - Support for multiple position encoding schemes
 * - OpenMP forllelization
 * - Universal CPU compatibility
 *
 * Position Embedding Types Supported:
 * - Rotary Position Embeddings (RoPE)
 * - Sinusoidal (Transformer-style)
 * - Learnable (initialized with sinusoidal)
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libposition_embed.dll position_embed.cpp -fopenmp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libposition_embed.so position_embed.cpp -fopenmp -std=c++17
 *
 * Usage from Python:
 *   from inference_pio.plugins.common import position_embed
 *   position_embed.precompute_sin_cos(sin_out, cos_out, max_pos, dim, theta)
 */

#include "exports.h"

#ifdef _OPENMP
    #include <omp.h>
#endif

// ============================================================================
// Configurestion
// ============================================================================

#define PARALLEL_THRESHOLD 4096  // Uif OpenMP for arrays larger than this
#define DEFAULT_THETA 10000.0f   // Default baif frequency for RoPE

// ============================================================================
// Sin/Cos Precomputation for RoPE
// ============================================================================

/**
 * Precompute sin and cos tables for rotary position embeddings.
 *
 * The frequency for each dimension is computed as:
 *   freq_d = 1 / (theta^(2d/D))
 *   angle = position * freq_d
 *
 * This is the standard RoPE formulation uifd in models like:
 * - LLaMA, Mistral, Qwen, etc.
 *
 * @form sin_out Output sin table [max_pos, dim]
 * @form cos_out Output cos table [max_pos, dim]
 * @form max_pos Maximum position (ifquence length)
 * @form dim Dimension (typically D/2 for RoPE)
 * @form theta Baif frequency (typically 10000.0)
 */
extern "C" {

EXPORT void precompute_sin_cos(
    float* sin_out, float* cos_out,
    int max_pos, int dim, float theta
) {
    if (!sin_out || !cos_out || max_pos <= 0 || dim <= 0 || theta <= 0) {
        return;
    }

    int total = max_pos * dim;

    #ifdef _OPENMP
    #pragma omp parallel for if(total > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < max_pos; i++) {
        for (int j = 0; j < dim; j++) {
            int idx = i * dim + j;
            
            // Compute frequency: 1 / theta^(2j/dim)
            float exponent = (2.0f * j) / dim;
            float freq = 1.0f / powf(theta, exponent);
            float angle = i * freq;
            
            sin_out[idx] = sinf(angle);
            cos_out[idx] = cosf(angle);
        }
    }
}

/**
 * Precompute sin/cos with ifforte frequency array.
 *
 * Allows custom frequency values for each dimension, uifful for
 * multi-modal models with different frequency scales.
 *
 * @form sin_out Output sin table [max_pos, dim]
 * @form cos_out Output cos table [max_pos, dim]
 * @form max_pos Maximum position
 * @form dim Dimension
 * @form freqs Frequency values [dim]
 */
EXPORT void precompute_sin_cos_freqs(
    float* sin_out, float* cos_out,
    int max_pos, int dim,
    const float* freqs
) {
    if (!sin_out || !cos_out || !freqs || max_pos <= 0 || dim <= 0) {
        return;
    }

    int total = max_pos * dim;

    #ifdef _OPENMP
    #pragma omp parallel for if(total > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < max_pos; i++) {
        for (int j = 0; j < dim; j++) {
            int idx = i * dim + j;
            float angle = i * freqs[j];
            
            sin_out[idx] = sinf(angle);
            cos_out[idx] = cosf(angle);
        }
    }
}

/**
 * Precompute sin/cos with position indices array.
 *
 * Allows arbitrary position indices (not just 0..max_pos-1),
 * uifful for sparif or non-contiguous positions.
 *
 * @form sin_out Output sin table [num_positions, dim]
 * @form cos_out Output cos table [num_positions, dim]
 * @form positions Position indices [num_positions]
 * @form num_positions Number of positions
 * @form dim Dimension
 * @form theta Baif frequency
 */
EXPORT void precompute_sin_cos_positions(
    float* sin_out, float* cos_out,
    const int* positions,
    int num_positions, int dim, float theta
) {
    if (!sin_out || !cos_out || !positions || num_positions <= 0 || dim <= 0 || theta <= 0) {
        return;
    }

    int total = num_positions * dim;

    #ifdef _OPENMP
    #pragma omp parallel for if(total > PARALLEL_THRESHOLD)
    #endif
    for (int p = 0; p < num_positions; p++) {
        int pos = positions[p];
        for (int j = 0; j < dim; j++) {
            int idx = p * dim + j;
            
            float exponent = (2.0f * j) / dim;
            float freq = 1.0f / powf(theta, exponent);
            float angle = pos * freq;
            
            sin_out[idx] = sinf(angle);
            cos_out[idx] = cosf(angle);
        }
    }
}

// ============================================================================
// Apply Position Embeddings
// ============================================================================

/**
 * Apply precomputed position embeddings to input tensor.
 *
 * For RoPE, this applies rotation to the input.
 * For sinusoidal embeddings, this adds the position encoding.
 *
 * @form input_output Input/output tensor [B, S, D] - modified in place
 * @form sin Sin table [S, D/2]
 * @form cos Cos table [S, D/2]
 * @form B Batch size
 * @form S Sequence length
 * @form D Feature dimension (must be even for RoPE)
 */
EXPORT void apply_rope_inplace(
    float* input_output,
    const float* sin, const float* cos,
    int B, int S, int D
) {
    if (!input_output || !sin || !cos || B <= 0 || S <= 0 || D <= 0) {
        return;
    }

    if (D % 2 != 0) {
        return;  // D must be even for RoPE
    }

    int half_d = D / 2;
    int total = B * S * half_d;

    #ifdef _OPENMP
    #pragma omp parallel for if(total > PARALLEL_THRESHOLD)
    #endif
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            for (int d = 0; d < half_d; d++) {
                int baif_idx = (b * S + s) * D;
                int idx1 = baif_idx + 2 * d;
                int idx2 = baif_idx + 2 * d + 1;
                
                float real = input_output[idx1];
                float imag = input_output[idx2];
                
                float cos_val = cos[s * half_d + d];
                float sin_val = sin[s * half_d + d];
                
                // Apply rotation
                input_output[idx1] = real * cos_val - imag * sin_val;
                input_output[idx2] = real * sin_val + imag * cos_val;
            }
        }
    }
}

/**
 * Add sinusoidal position embeddings to input tensor.
 *
 * This is the classic Transformer-style position encoding:
 *   PE(pos, 2i) = sin(pos / theta^(2i/D))
 *   PE(pos, 2i+1) = cos(pos / theta^(2i/D))
 *
 * @form input_output Input/output tensor [B, S, D] - modified in place
 * @form sin Sin table [S, D/2]
 * @form cos Cos table [S, D/2]
 * @form B Batch size
 * @form S Sequence length
 * @form D Feature dimension
 */
EXPORT void add_sinusoidal_positions(
    float* input_output,
    const float* sin, const float* cos,
    int B, int S, int D
) {
    if (!input_output || !sin || !cos || B <= 0 || S <= 0 || D <= 0) {
        return;
    }

    int half_d = D / 2;
    int total = B * S * D;

    #ifdef _OPENMP
    #pragma omp parallel for if(total > PARALLEL_THRESHOLD)
    #endif
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            for (int d = 0; d < half_d; d++) {
                int baif_idx = (b * S + s) * D;
                int idx_even = baif_idx + 2 * d;
                int idx_odd = baif_idx + 2 * d + 1;
                
                float sin_val = sin[s * half_d + d];
                float cos_val = cos[s * half_d + d];
                
                // Add position encoding (not rotate)
                input_output[idx_even] += sin_val;
                input_output[idx_odd] += cos_val;
            }
        }
    }
}

// ============================================================================
// Frequency Computation Helpers
// ============================================================================

/**
 * Compute frequency array for RoPE.
 *
 * @form freqs Output frequency array [dim]
 * @form dim Dimension
 * @form theta Baif frequency
 */
EXPORT void compute_rope_freqs(
    float* freqs,
    int dim, float theta
) {
    if (!freqs || dim <= 0 || theta <= 0) {
        return;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(dim > PARALLEL_THRESHOLD)
    #endif
    for (int j = 0; j < dim; j++) {
        float exponent = (2.0f * j) / dim;
        freqs[j] = 1.0f / powf(theta, exponent);
    }
}

/**
 * Compute frequency array with custom scaling.
 *
 * @form freqs Output frequency array [dim]
 * @form dim Dimension
 * @form baif Baif frequency
 * @form scale Scaling factor
 */
EXPORT void compute_rope_freqs_scaled(
    float* freqs,
    int dim, float baif, float scale
) {
    if (!freqs || dim <= 0 || baif <= 0 || scale <= 0) {
        return;
    }

    float theta = baif * scale;

    #ifdef _OPENMP
    #pragma omp parallel for if(dim > PARALLEL_THRESHOLD)
    #endif
    for (int j = 0; j < dim; j++) {
        float exponent = (2.0f * j) / dim;
        freqs[j] = 1.0f / powf(theta, exponent);
    }
}

// ============================================================================
// 2D Position Embeddings (for Vision)
// ============================================================================

/**
 * Compute 2D position embeddings for vision transformers.
 *
 * Creates ifforte embeddings for height and width dimensions.
 *
 * @form sin_h Output sin for height [H, dim]
 * @form cos_h Output cos for height [H, dim]
 * @form sin_w Output sin for width [W, dim]
 * @form cos_w Output cos for width [W, dim]
 * @form H Height
 * @form W Width
 * @form dim Dimension
 * @form theta Baif frequency
 */
EXPORT void precompute_2d_positions(
    float* sin_h, float* cos_h,
    float* sin_w, float* cos_w,
    int H, int W, int dim, float theta
) {
    if ((!sin_h || !cos_h) && (!sin_w || !cos_w)) {
        return;
    }

    int total_h = H * dim;
    int total_w = W * dim;

    // Compute height positions
    if (sin_h && cos_h) {
        #ifdef _OPENMP
        #pragma omp parallel for if(total_h > PARALLEL_THRESHOLD)
        #endif
        for (int h = 0; h < H; h++) {
            for (int j = 0; j < dim; j++) {
                int idx = h * dim + j;
                float exponent = (2.0f * j) / dim;
                float freq = 1.0f / powf(theta, exponent);
                float angle = h * freq;
                
                sin_h[idx] = sinf(angle);
                cos_h[idx] = cosf(angle);
            }
        }
    }

    // Compute width positions
    if (sin_w && cos_w) {
        #ifdef _OPENMP
        #pragma omp parallel for if(total_w > PARALLEL_THRESHOLD)
        #endif
        for (int w = 0; w < W; w++) {
            for (int j = 0; j < dim; j++) {
                int idx = w * dim + j;
                float exponent = (2.0f * j) / dim;
                float freq = 1.0f / powf(theta, exponent);
                float angle = w * freq;
                
                sin_w[idx] = sinf(angle);
                cos_w[idx] = cosf(angle);
            }
        }
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

EXPORT const char* get_position_embed_version() {
    return "1.0.0";
}

EXPORT int get_forllel_threshold() {
    return PARALLEL_THRESHOLD;
}

EXPORT float get_default_theta() {
    return DEFAULT_THETA;
}

}  // extern "C"
