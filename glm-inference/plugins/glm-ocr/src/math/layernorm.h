#ifndef LAYERNORM_H
#define LAYERNORM_H

#include <stddef.h>
#include "../core/bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * RMSNorm (Root Mean Square Layer Normalization).
 *
 * RMSNorm is a simplified layer normalization that only uses RMS statistics:
 *   RMS = sqrt(mean(x^2) + eps)
 *   out = (x / RMS) * weight
 *
 * This is used in many modern architectures (LLaMA, GLM, etc.) as it's
 * faster than full LayerNorm while maintaining performance.
 *
 * @param x Input/output array of size n (modified in-place)
 * @param weight Learnable weight array of size n
 * @param n Number of elements
 * @param eps Epsilon for numerical stability (e.g., 1e-5)
 */
void rmsnorm_inplace(bf16* x, const bf16* weight, int n, float eps);

/**
 * RMSNorm with separate input/output.
 *
 * @param out Output array of size n
 * @param in Input array of size n
 * @param weight Learnable weight array of size n
 * @param n Number of elements
 * @param eps Epsilon for numerical stability (e.g., 1e-5)
 */
void rmsnorm_forward(bf16* out, const bf16* in, const bf16* weight, int n, float eps);

/**
 * RMSNorm applied to each row of a batch.
 *
 * @param out Output array [batch_size, n], row-major
 * @param in Input array [batch_size, n], row-major
 * @param weight Learnable weight array of size n (shared across batch)
 * @param batch_size Number of samples in batch
 * @param n Number of elements per sample
 * @param eps Epsilon for numerical stability (e.g., 1e-5)
 */
void rmsnorm_batch(bf16* out, const bf16* in, const bf16* weight, int batch_size, int n, float eps);

/**
 * LayerNorm (full version with mean and variance).
 *
 * LayerNorm: out = (x - mean) / sqrt(var + eps) * weight + bias
 *
 * @param out Output array of size n
 * @param in Input array of size n
 * @param weight Learnable weight array of size n
 * @param bias Learnable bias array of size n
 * @param n Number of elements
 * @param eps Epsilon for numerical stability (e.g., 1e-5)
 */
void layernorm_forward(bf16* out, const bf16* in, const bf16* weight, const bf16* bias, int n, float eps);

#ifdef __cplusplus
}
#endif

#endif // LAYERNORM_H
