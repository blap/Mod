#ifndef TENSOR_H
#define TENSOR_H

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * N-dimensional tensor structure.
 * 
 * Supports 1D to 4D tensors with bfloat16 data.
 * Memory layout: row-major (C-style).
 */
typedef struct tensor {
    bf16* data;         // Pointer to bf16 data array
    int* shape;         // Shape array [dim0, dim1, ..., dimN-1]
    int* strides;       // Strides for indexing (optional, for advanced ops)
    int ndim;           // Number of dimensions
    size_t size;        // Total number of elements (product of shape)
    size_t capacity;    // Allocated capacity in bytes
    int owns_data;      // If 1, tensor_free will free data
} Tensor;

// ============================================================================
// Creation and destruction
// ============================================================================

/**
 * Create a new tensor with given shape.
 * Memory is zero-initialized.
 * 
 * @param ndim Number of dimensions
 * @param shape Array of dimension sizes
 * @return Newly allocated tensor, or NULL on failure
 */
static inline Tensor* tensor_create(int ndim, const int* shape) {
    if (ndim < 0 || ndim > 8) {
        fprintf(stderr, "tensor_create: invalid ndim=%d (must be 0-8)\n", ndim);
        return NULL;
    }
    
    // Allocate tensor structure
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    if (!t) {
        fprintf(stderr, "tensor_create: failed to allocate Tensor struct\n");
        return NULL;
    }
    
    t->ndim = ndim;
    t->owns_data = 1;
    
    // Allocate shape array
    t->shape = (int*)malloc(ndim * sizeof(int));
    if (!t->shape && ndim > 0) {
        fprintf(stderr, "tensor_create: failed to allocate shape\n");
        free(t);
        return NULL;
    }
    
    // Calculate total size
    size_t total_size = 1;
    for (int i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
        total_size *= shape[i];
    }
    
    t->size = total_size;
    
    // Allocate strides (optional, for advanced indexing)
    if (ndim > 0) {
        t->strides = (int*)malloc(ndim * sizeof(int));
        if (t->strides) {
            // Calculate row-major strides
            t->strides[ndim - 1] = 1;
            for (int i = ndim - 2; i >= 0; i--) {
                t->strides[i] = t->strides[i + 1] * shape[i + 1];
            }
        }
    } else {
        t->strides = NULL;
    }
    
    // Allocate data (bf16 array)
    t->capacity = total_size * sizeof(bf16);
    if (total_size > 0) {
        t->data = (bf16*)calloc(total_size, sizeof(bf16));
        if (!t->data) {
            fprintf(stderr, "tensor_create: failed to allocate data (%zu bytes)\n", t->capacity);
            free(t->strides);
            free(t->shape);
            free(t);
            return NULL;
        }
    } else {
        t->data = NULL;
    }
    
    return t;
}

/**
 * Create a tensor from existing data (no copy, no ownership).
 * The tensor does NOT own the data and will not free it.
 */
static inline Tensor* tensor_from_data(int ndim, const int* shape, bf16* data) {
    Tensor* t = tensor_create(ndim, shape);
    if (!t) return NULL;
    
    if (t->data) free(t->data);
    t->data = data;
    t->owns_data = 0;
    
    return t;
}

/**
 * Free tensor memory.
 */
static inline void tensor_free(Tensor* t) {
    if (!t) return;
    
    if (t->owns_data && t->data) {
        free(t->data);
    }
    if (t->shape) free(t->shape);
    if (t->strides) free(t->strides);
    free(t);
}

// ============================================================================
// Query operations
// ============================================================================

/**
 * Get total number of elements.
 */
static inline size_t tensor_size(const Tensor* t) {
    return t ? t->size : 0;
}

/**
 * Get memory footprint in bytes.
 */
static inline size_t tensor_bytes(const Tensor* t) {
    return t ? t->size * sizeof(bf16) : 0;
}

/**
 * Check if two tensors have the same shape.
 */
static inline int tensor_shape_eq(const Tensor* a, const Tensor* b) {
    if (!a || !b) return 0;
    if (a->ndim != b->ndim) return 0;
    
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i]) return 0;
    }
    
    return 1;
}

/**
 * Get element at linear index (for row-major layout).
 */
static inline bf16 tensor_get(const Tensor* t, size_t index) {
    if (!t || index >= t->size) {
        fprintf(stderr, "tensor_get: index %zu out of bounds (size=%zu)\n", 
                index, t ? t->size : 0);
        return 0;
    }
    return t->data[index];
}

/**
 * Set element at linear index.
 */
static inline void tensor_set(Tensor* t, size_t index, bf16 value) {
    if (!t || index >= t->size) {
        fprintf(stderr, "tensor_set: index %zu out of bounds (size=%zu)\n",
                index, t ? t->size : 0);
        return;
    }
    t->data[index] = value;
}

// ============================================================================
// Utility operations
// ============================================================================

/**
 * Fill tensor with a constant value.
 */
static inline void tensor_fill(Tensor* t, bf16 value) {
    if (!t || !t->data) return;
    
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
}

/**
 * Fill tensor with zeros.
 */
static inline void tensor_zero(Tensor* t) {
    if (!t || !t->data) return;
    
    memset(t->data, 0, t->size * sizeof(bf16));
}

/**
 * Copy data from one tensor to another (must have same shape).
 */
static inline int tensor_copy(Tensor* dst, const Tensor* src) {
    if (!dst || !src) return -1;
    if (!tensor_shape_eq(dst, src)) return -1;
    
    memcpy(dst->data, src->data, src->size * sizeof(bf16));
    return 0;
}

/**
 * Check if all elements are close within tolerance.
 */
static inline int tensor_allclose(const Tensor* a, const Tensor* b, float tol) {
    if (!a || !b) return 0;
    if (!tensor_shape_eq(a, b)) return 0;
    
    for (size_t i = 0; i < a->size; i++) {
        float fa = bf16_to_fp32(a->data[i]);
        float fb = bf16_to_fp32(b->data[i]);
        if (fabsf(fa - fb) > tol) {
            return 0;
        }
    }
    
    return 1;
}

/**
 * Print tensor info (for debugging).
 */
static inline void tensor_print(const Tensor* t, const char* name) {
    if (!t) {
        printf("%s: (null)\n", name ? name : "tensor");
        return;
    }
    
    printf("%s: shape=[", name ? name : "tensor");
    for (int i = 0; i < t->ndim; i++) {
        if (i > 0) printf(", ");
        printf("%d", t->shape[i]);
    }
    printf("], size=%zu, bytes=%zu\n", t->size, tensor_bytes(t));
}

#ifdef __cplusplus
}
#endif

#endif // TENSOR_H
