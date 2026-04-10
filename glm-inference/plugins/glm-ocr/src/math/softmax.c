#include "softmax.h"
#include <stdlib.h>
#include <float.h>

/**
 * Numerically stable softmax for 1D array.
 * Uses max subtraction to prevent exp overflow.
 */
void softmax_inplace(bf16* x, int n) {
    if (n <= 0) return;

    // Find max for numerical stability
    float max_val = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        float val = bf16_to_fp32(x[i]);
        if (val > max_val) {
            max_val = val;
        }
    }

    // Compute exp(x[i] - max) and sum
    float sum = 0.0f;
    float* exp_vals = (float*)malloc(n * sizeof(float));
    if (!exp_vals) return;  // Allocation failure guard

    for (int i = 0; i < n; i++) {
        float val = bf16_to_fp32(x[i]) - max_val;
        exp_vals[i] = expf(val);
        sum += exp_vals[i];
    }

    // Normalize and convert back to bf16
    if (sum > 0.0f) {
        for (int i = 0; i < n; i++) {
            x[i] = bf16_from_fp32(exp_vals[i] / sum);
        }
    }

    free(exp_vals);
}

/**
 * Apply softmax to each row of a 2D matrix.
 */
void softmax_rows(bf16* out, const bf16* in, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        // Copy row to output buffer
        const bf16* in_row = &in[i * cols];
        bf16* out_row = &out[i * cols];

        // Copy input to output for in-place processing
        for (int j = 0; j < cols; j++) {
            out_row[j] = in_row[j];
        }

        // Apply softmax to this row
        softmax_inplace(out_row, cols);
    }
}

/**
 * Softmax with temperature scaling.
 */
void softmax_temperature(bf16* out, const bf16* in, int n, float temperature) {
    if (n <= 0 || temperature <= 0.0f) return;

    // Apply temperature scaling and find max
    float max_val = -FLT_MAX;
    float* scaled = (float*)malloc(n * sizeof(float));
    if (!scaled) return;

    for (int i = 0; i < n; i++) {
        scaled[i] = bf16_to_fp32(in[i]) / temperature;
        if (scaled[i] > max_val) {
            max_val = scaled[i];
        }
    }

    // Compute exp(scaled[i] - max) and sum
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        scaled[i] = expf(scaled[i] - max_val);
        sum += scaled[i];
    }

    // Normalize and convert back to bf16
    if (sum > 0.0f) {
        for (int i = 0; i < n; i++) {
            out[i] = bf16_from_fp32(scaled[i] / sum);
        }
    }

    free(scaled);
}
