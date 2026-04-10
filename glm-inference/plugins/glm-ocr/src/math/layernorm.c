#include "layernorm.h"
#include <math.h>

/**
 * RMSNorm in-place.
 * RMS = sqrt(mean(x^2) + eps)
 * out = (x / RMS) * weight
 */
void rmsnorm_inplace(bf16* x, const bf16* weight, int n, float eps) {
    if (n <= 0) return;

    // Compute mean of squares (in fp32 for precision)
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) {
        float xi = bf16_to_fp32(x[i]);
        sum_sq += xi * xi;
    }
    float rms = sqrtf(sum_sq / (float)n + eps);

    // Normalize and apply weight
    for (int i = 0; i < n; i++) {
        float xi = bf16_to_fp32(x[i]);
        float wi = bf16_to_fp32(weight[i]);
        x[i] = bf16_from_fp32((xi / rms) * wi);
    }
}

/**
 * RMSNorm with separate input/output.
 */
void rmsnorm_forward(bf16* out, const bf16* in, const bf16* weight, int n, float eps) {
    if (n <= 0) return;

    // Compute mean of squares
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) {
        float xi = bf16_to_fp32(in[i]);
        sum_sq += xi * xi;
    }
    float rms = sqrtf(sum_sq / (float)n + eps);

    // Normalize and apply weight
    for (int i = 0; i < n; i++) {
        float xi = bf16_to_fp32(in[i]);
        float wi = bf16_to_fp32(weight[i]);
        out[i] = bf16_from_fp32((xi / rms) * wi);
    }
}

/**
 * RMSNorm applied to each row of a batch.
 */
void rmsnorm_batch(bf16* out, const bf16* in, const bf16* weight, int batch_size, int n, float eps) {
    for (int b = 0; b < batch_size; b++) {
        const bf16* in_row = &in[b * n];
        bf16* out_row = &out[b * n];
        rmsnorm_forward(out_row, in_row, weight, n, eps);
    }
}

/**
 * Full LayerNorm with mean and variance.
 * out = (x - mean) / sqrt(var + eps) * weight + bias
 */
void layernorm_forward(bf16* out, const bf16* in, const bf16* weight, const bf16* bias, int n, float eps) {
    if (n <= 0) return;

    // Compute mean
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += bf16_to_fp32(in[i]);
    }
    float mean = sum / (float)n;

    // Compute variance
    float var = 0.0f;
    for (int i = 0; i < n; i++) {
        float xi = bf16_to_fp32(in[i]);
        float diff = xi - mean;
        var += diff * diff;
    }
    var /= (float)n;

    // Normalize and apply weight + bias
    float inv_std = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; i++) {
        float xi = bf16_to_fp32(in[i]);
        float wi = bf16_to_fp32(weight[i]);
        float bi = bf16_to_fp32(bias[i]);
        float normalized = (xi - mean) * inv_std;
        out[i] = bf16_from_fp32(normalized * wi + bi);
    }
}
