#ifndef ELEMENTWISE_H
#define ELEMENTWISE_H

#include <stddef.h>
#include "../core/bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Unary element-wise operations
// ============================================================================

/**
 * SiLU batch: out[i] = silu(in[i])
 */
static inline void bf16_silu_batch(bf16* out, const bf16* in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_silu(in[i]);
    }
}

/**
 * GELU batch: out[i] = gelu(in[i])
 */
static inline void bf16_gelu_batch(bf16* out, const bf16* in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_gelu(in[i]);
    }
}

/**
 * ReLU batch: out[i] = relu(in[i])
 */
static inline void bf16_relu_batch(bf16* out, const bf16* in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_relu(in[i]);
    }
}

/**
 * Negate batch: out[i] = -in[i]
 */
static inline void bf16_neg_batch(bf16* out, const bf16* in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_from_fp32(-bf16_to_fp32(in[i]));
    }
}

/**
 * Absolute value batch: out[i] = |in[i]|
 */
static inline void bf16_abs_batch(bf16* out, const bf16* in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float xf = bf16_to_fp32(in[i]);
        out[i] = bf16_from_fp32(xf < 0.0f ? -xf : xf);
    }
}

/**
 * Exp batch: out[i] = exp(in[i])
 */
static inline void bf16_exp_batch(bf16* out, const bf16* in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_from_fp32(expf(bf16_to_fp32(in[i])));
    }
}

/**
 * Sigmoid batch: out[i] = 1 / (1 + exp(-in[i]))
 */
static inline void bf16_sigmoid_batch(bf16* out, const bf16* in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float xf = bf16_to_fp32(in[i]);
        out[i] = bf16_from_fp32(1.0f / (1.0f + expf(-xf)));
    }
}

// ============================================================================
// Binary element-wise operations
// ============================================================================

/**
 * Element-wise add: out[i] = a[i] + b[i]
 */
static inline void bf16_add_binary(bf16* out, const bf16* a, const bf16* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_add(a[i], b[i]);
    }
}

/**
 * Element-wise sub: out[i] = a[i] - b[i]
 */
static inline void bf16_sub_binary(bf16* out, const bf16* a, const bf16* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_sub(a[i], b[i]);
    }
}

/**
 * Element-wise mul: out[i] = a[i] * b[i]
 */
static inline void bf16_mul_binary(bf16* out, const bf16* a, const bf16* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_mul(a[i], b[i]);
    }
}

/**
 * Element-wise div: out[i] = a[i] / b[i]
 */
static inline void bf16_div_binary(bf16* out, const bf16* a, const bf16* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_div(a[i], b[i]);
    }
}

/**
 * Element-wise max: out[i] = max(a[i], b[i])
 */
static inline void bf16_max_binary(bf16* out, const bf16* a, const bf16* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float af = bf16_to_fp32(a[i]);
        float bf_ = bf16_to_fp32(b[i]);
        out[i] = bf16_from_fp32(af > bf_ ? af : bf_);
    }
}

/**
 * Element-wise min: out[i] = min(a[i], b[i])
 */
static inline void bf16_min_binary(bf16* out, const bf16* a, const bf16* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float af = bf16_to_fp32(a[i]);
        float bf_ = bf16_to_fp32(b[i]);
        out[i] = bf16_from_fp32(af < bf_ ? af : bf_);
    }
}

// ============================================================================
// Scalar operations (broadcast scalar to vector)
// ============================================================================

/**
 * Add scalar to each element: out[i] = in[i] + scalar
 */
static inline void bf16_add_scalar(bf16* out, const bf16* in, bf16 scalar, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_add(in[i], scalar);
    }
}

/**
 * Multiply each element by scalar: out[i] = in[i] * scalar
 */
static inline void bf16_mul_scalar(bf16* out, const bf16* in, bf16 scalar, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = bf16_mul(in[i], scalar);
    }
}

/**
 * Scale in-place: in[i] = in[i] * scalar
 */
static inline void bf16_scale_inplace(bf16* in, bf16 scalar, size_t n) {
    for (size_t i = 0; i < n; i++) {
        in[i] = bf16_mul(in[i], scalar);
    }
}

/**
 * Add scalar in-place: in[i] = in[i] + scalar
 */
static inline void bf16_add_scalar_inplace(bf16* in, bf16 scalar, size_t n) {
    for (size_t i = 0; i < n; i++) {
        in[i] = bf16_add(in[i], scalar);
    }
}

#ifdef __cplusplus
}
#endif

#endif // ELEMENTWISE_H
