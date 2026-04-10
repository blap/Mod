#include "rope.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

/**
 * Precompute RoPE frequencies.
 */
void rope_precompute_freqs(int dim, int max_seq_len, float theta,
                           float* cos_out, float* sin_out) {
    int half_dim = dim / 2;

    for (int pos = 0; pos < max_seq_len; pos++) {
        for (int i = 0; i < half_dim; i++) {
            // freq = theta^(-2*i/dim) = 1/theta^(2*i/dim)
            float exponent = -2.0f * (float)i / (float)dim;
            float freq = powf(theta, exponent);
            float val = (float)pos * freq;
            int idx = pos * half_dim + i;
            cos_out[idx] = cosf(val);
            sin_out[idx] = sinf(val);
        }
    }
}

/**
 * Apply RoPE to a single head (2D rotation).
 *
 * For each pair (x[2i], x[2i+1]):
 *   x'[2i]   = x[2i] * cos(theta) - x[2i+1] * sin(theta)
 *   x'[2i+1] = x[2i] * sin(theta) + x[2i+1] * cos(theta)
 */
static void rope_apply_head(bf16* x, float cos_theta, float sin_theta, int dim_rope) {
    int half_rope = dim_rope / 2;

    for (int i = 0; i < half_rope; i++) {
        float x0 = bf16_to_fp32(x[2 * i]);
        float x1 = bf16_to_fp32(x[2 * i + 1]);

        x[2 * i] = bf16_from_fp32(x0 * cos_theta - x1 * sin_theta);
        x[2 * i + 1] = bf16_from_fp32(x0 * sin_theta + x1 * cos_theta);
    }
}

/**
 * Apply 2D RoPE for vision encoder.
 */
void rope_2d_apply(bf16* q, bf16* k, const float* pos_ids,
                   int seq_len, int num_heads, int head_dim, int dim_rope, float theta) {
    int half_dim = dim_rope / 2;

    // Precompute freqs for this head
    float* cos_table = (float*)malloc(seq_len * half_dim * sizeof(float));
    float* sin_table = (float*)malloc(seq_len * half_dim * sizeof(float));
    if (!cos_table || !sin_table) {
        free(cos_table);
        free(sin_table);
        return;
    }

    rope_precompute_freqs(dim_rope, seq_len, theta, cos_table, sin_table);

    for (int s = 0; s < seq_len; s++) {
        // For 2D RoPE, pos_ids[s] gives the position for this token
        // In vision, this is typically a flattened grid position
        float pos = pos_ids ? pos_ids[s] : (float)s;

        // Get cos/sin for this position (use first half_dim entries)
        float* cos_p = &cos_table[(int)fmodf(pos, seq_len) * half_dim];
        float* sin_p = &sin_table[(int)fmodf(pos, seq_len) * half_dim];

        // Apply to each head
        for (int h = 0; h < num_heads; h++) {
            bf16* q_head = &q[(s * num_heads + h) * head_dim];
            bf16* k_head = &k[(s * num_heads + h) * head_dim];

            // Apply RoPE only to first dim_rope dimensions
            for (int i = 0; i < half_dim; i++) {
                // Q
                float q0 = bf16_to_fp32(q_head[2 * i]);
                float q1 = bf16_to_fp32(q_head[2 * i + 1]);
                q_head[2 * i] = bf16_from_fp32(q0 * cos_p[i] - q1 * sin_p[i]);
                q_head[2 * i + 1] = bf16_from_fp32(q0 * sin_p[i] + q1 * cos_p[i]);

                // K
                float k0 = bf16_to_fp32(k_head[2 * i]);
                float k1 = bf16_to_fp32(k_head[2 * i + 1]);
                k_head[2 * i] = bf16_from_fp32(k0 * cos_p[i] - k1 * sin_p[i]);
                k_head[2 * i + 1] = bf16_from_fp32(k0 * sin_p[i] + k1 * cos_p[i]);
            }
        }
    }

    free(cos_table);
    free(sin_table);
}

/**
 * Apply 3D M-RoPE for text decoder.
 */
void mrope_apply(bf16* q, bf16* k, const int* position_ids,
                 int seq_len, int num_heads, int head_dim,
                 const int* mrope_section, int num_sections, float theta) {
    if (num_sections != 3 || !mrope_section) return;

    int dim_t = mrope_section[0];  // Temporal dims
    int dim_h = mrope_section[1];  // Height dims
    int dim_w = mrope_section[2];  // Width dims
    int dim_rope = dim_t + dim_h + dim_w;

    for (int s = 0; s < seq_len; s++) {
        // Get 3D positions for this token
        int pos_t = position_ids ? position_ids[s * 3 + 0] : s;
        int pos_h = position_ids ? position_ids[s * 3 + 1] : s;
        int pos_w = position_ids ? position_ids[s * 3 + 2] : s;

        // Precompute cos/sin for each section
        int half_t = dim_t / 2;
        int half_h = dim_h / 2;
        int half_w = dim_w / 2;

        float cos_t[32], sin_t[32];  // Max 64 rotary dims
        float cos_h[32], sin_h[32];
        float cos_w[32], sin_w[32];

        // Temporal section
        for (int i = 0; i < half_t && i < 32; i++) {
            float freq = powf(theta, -2.0f * i / (float)dim_t);
            float val = pos_t * freq;
            cos_t[i] = cosf(val);
            sin_t[i] = sinf(val);
        }

        // Height section
        for (int i = 0; i < half_h && i < 32; i++) {
            float freq = powf(theta, -2.0f * (dim_t / 2 + i) / (float)dim_rope);
            float val = pos_h * freq;
            cos_h[i] = cosf(val);
            sin_h[i] = sinf(val);
        }

        // Width section
        for (int i = 0; i < half_w && i < 32; i++) {
            float freq = powf(theta, -2.0f * (dim_t / 2 + half_h + i) / (float)dim_rope);
            float val = pos_w * freq;
            cos_w[i] = cosf(val);
            sin_w[i] = sinf(val);
        }

        // Apply to each head
        for (int h = 0; h < num_heads; h++) {
            bf16* q_head = &q[(s * num_heads + h) * head_dim];
            bf16* k_head = &k[(s * num_heads + h) * head_dim];

            int offset = 0;

            // Apply temporal section
            for (int i = 0; i < half_t && offset < dim_rope / 2; i++, offset++) {
                float q0 = bf16_to_fp32(q_head[2 * offset]);
                float q1 = bf16_to_fp32(q_head[2 * offset + 1]);
                q_head[2 * offset] = bf16_from_fp32(q0 * cos_t[i] - q1 * sin_t[i]);
                q_head[2 * offset + 1] = bf16_from_fp32(q0 * sin_t[i] + q1 * cos_t[i]);

                float k0 = bf16_to_fp32(k_head[2 * offset]);
                float k1 = bf16_to_fp32(k_head[2 * offset + 1]);
                k_head[2 * offset] = bf16_from_fp32(k0 * cos_t[i] - k1 * sin_t[i]);
                k_head[2 * offset + 1] = bf16_from_fp32(k0 * sin_t[i] + k1 * cos_t[i]);
            }

            // Apply height section
            for (int i = 0; i < half_h && offset < dim_rope / 2; i++, offset++) {
                float q0 = bf16_to_fp32(q_head[2 * offset]);
                float q1 = bf16_to_fp32(q_head[2 * offset + 1]);
                q_head[2 * offset] = bf16_from_fp32(q0 * cos_h[i] - q1 * sin_h[i]);
                q_head[2 * offset + 1] = bf16_from_fp32(q0 * sin_h[i] + q1 * cos_h[i]);

                float k0 = bf16_to_fp32(k_head[2 * offset]);
                float k1 = bf16_to_fp32(k_head[2 * offset + 1]);
                k_head[2 * offset] = bf16_from_fp32(k0 * cos_h[i] - k1 * sin_h[i]);
                k_head[2 * offset + 1] = bf16_from_fp32(k0 * sin_h[i] + k1 * cos_h[i]);
            }

            // Apply width section
            for (int i = 0; i < half_w && offset < dim_rope / 2; i++, offset++) {
                float q0 = bf16_to_fp32(q_head[2 * offset]);
                float q1 = bf16_to_fp32(q_head[2 * offset + 1]);
                q_head[2 * offset] = bf16_from_fp32(q0 * cos_w[i] - q1 * sin_w[i]);
                q_head[2 * offset + 1] = bf16_from_fp32(q0 * sin_w[i] + q1 * cos_w[i]);

                float k0 = bf16_to_fp32(k_head[2 * offset]);
                float k1 = bf16_to_fp32(k_head[2 * offset + 1]);
                k_head[2 * offset] = bf16_from_fp32(k0 * cos_w[i] - k1 * sin_w[i]);
                k_head[2 * offset + 1] = bf16_from_fp32(k0 * sin_w[i] + k1 * cos_w[i]);
            }
        }
    }
}
