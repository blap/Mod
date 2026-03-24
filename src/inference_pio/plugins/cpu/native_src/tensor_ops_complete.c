/**
 * Tensor Operations - Complete C Implementation for cpp_tensor_ops_wrapper
 * 
 * Complete C implementation matching ALL function signatures expected by Python wrapper
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT __attribute__((visibility("default")))
#endif

// ============================================================================
// TENSOR CREATION (must be first - used by other functions)
// ============================================================================

EXPORT float* tensor_zeros(size_t size) {
    float* data = (float*)calloc(size, sizeof(float));
    return data;
}

// ============================================================================
// CTENSOR STRUCTURE (matching Python side)
// ============================================================================

typedef struct {
    float* data;
    int* shape;
    int ndim;
    int size;
    int device_id;
} CTensor;

// ============================================================================
// CTENSOR OPERATIONS (for backend.py)
// ============================================================================

EXPORT CTensor* create_tensor(int* shape, int ndim, int device_id) {
    CTensor* t = (CTensor*)malloc(sizeof(CTensor));
    if (!t) return 0;
    
    t->ndim = ndim;
    t->device_id = device_id;
    t->size = 1;
    for (int i = 0; i < ndim; i++) {
        t->size *= shape[i];
    }
    
    t->shape = (int*)malloc(ndim * sizeof(int));
    memcpy(t->shape, shape, ndim * sizeof(int));
    
    t->data = tensor_zeros(t->size);
    if (!t->data) {
        free(t->shape);
        free(t);
        return 0;
    }
    
    return t;
}

EXPORT void free_tensor(CTensor* t) {
    if (!t) return;
    if (t->data) free(t->data);
    if (t->shape) free(t->shape);
    free(t);
}

EXPORT void tensor_fill(CTensor* t, float value) {
    if (!t || !t->data) return;
    for (int i = 0; i < t->size; i++) t->data[i] = value;
}

EXPORT void tensor_add_tensors(CTensor* a, CTensor* b, CTensor* out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) return;
    if (a->size != b->size || a->size != out->size) return;
    for (int i = 0; i < out->size; i++) out->data[i] = a->data[i] + b->data[i];
}

EXPORT void tensor_mul_tensors(CTensor* a, CTensor* b, CTensor* out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) return;
    if (a->size != b->size || a->size != out->size) return;
    for (int i = 0; i < out->size; i++) out->data[i] = a->data[i] * b->data[i];
}

EXPORT void tensor_load_data(CTensor* t, float* buffer, int size) {
    if (!t || !t->data || !buffer) return;
    int copy_size = (size < t->size) ? size : t->size;
    memcpy(t->data, buffer, copy_size * sizeof(float));
}

EXPORT void tensor_get_data(CTensor* t, float* buffer, int size) {
    if (!t || !t->data || !buffer) return;
    int copy_size = (size < t->size) ? size : t->size;
    memcpy(buffer, t->data, copy_size * sizeof(float));
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_tensor_ops_version() {
    return "1.0.0-c";
}

EXPORT int get_parallel_threshold() {
    return 4096;
}

// ============================================================================
// TENSOR CREATION
// ============================================================================

EXPORT float* tensor_ones(size_t size) {
    float* data = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) data[i] = 1.0f;
    return data;
}

EXPORT float* tensor_full(size_t size, float value) {
    float* data = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) data[i] = value;
    return data;
}

EXPORT float* tensor_arange(float start, float stop, float step) {
    size_t size = (size_t)((stop - start) / step);
    float* data = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) {
        data[i] = start + i * step;
    }
    return data;
}

EXPORT float* tensor_linspace(float start, float stop, size_t num) {
    float* data = (float*)malloc(num * sizeof(float));
    if (num == 1) {
        data[0] = start;
        return data;
    }
    float step = (stop - start) / (num - 1);
    for (size_t i = 0; i < num; i++) {
        data[i] = start + i * step;
    }
    return data;
}

// ============================================================================
// ELEMENT-WISE OPERATIONS
// ============================================================================

EXPORT float* tensor_add(float* a, float* b, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = a[i] + b[i];
    return out;
}

EXPORT float* tensor_subtract(float* a, float* b, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = a[i] - b[i];
    return out;
}

EXPORT float* tensor_multiply(float* a, float* b, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = a[i] * b[i];
    return out;
}

// Alias for tensor_multiply (Python wrapper expects both names)
EXPORT float* tensor_mul(float* a, float* b, size_t size) {
    return tensor_multiply(a, b, size);
}

EXPORT float* tensor_divide(float* a, float* b, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = a[i] / (b[i] + 1e-6f);
    return out;
}

EXPORT float* tensor_power(float* a, float* b, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = powf(a[i], b[i]);
    return out;
}

EXPORT float* tensor_mod(float* a, float* b, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = fmodf(a[i], b[i]);
    return out;
}

EXPORT float* tensor_abs(float* a, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = fabsf(a[i]);
    return out;
}

EXPORT float* tensor_neg(float* a, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = -a[i];
    return out;
}

EXPORT float* tensor_sqrt(float* a, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = sqrtf(a[i]);
    return out;
}

EXPORT float* tensor_exp(float* a, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = expf(a[i]);
    return out;
}

EXPORT float* tensor_log(float* a, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = logf(a[i] + 1e-6f);
    return out;
}

// ============================================================================
// ACTIVATION FUNCTIONS
// ============================================================================

EXPORT float* tensor_silu(float* input, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) {
        float x = input[i];
        float sigmoid = 1.0f / (1.0f + expf(-x));
        out[i] = x * sigmoid;
    }
    return out;
}

EXPORT float* tensor_gelu(float* input, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    const float sqrt_2_pi = 0.7978845608028654f;
    for (size_t i = 0; i < size; i++) {
        float x = input[i];
        out[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_pi * (x + 0.044715f * x * x * x)));
    }
    return out;
}

EXPORT float* tensor_softmax(float* input, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    
    // Find max for numerical stability
    float max_val = input[0];
    for (size_t i = 1; i < size; i++) {
        if (input[i] > max_val) max_val = input[i];
    }
    
    // Compute exp and sum
    float sum = 0.0f;
    for (size_t i = 0; i < size; i++) {
        out[i] = expf(input[i] - max_val);
        sum += out[i];
    }
    
    // Normalize
    float inv_sum = 1.0f / (sum + 1e-6f);
    for (size_t i = 0; i < size; i++) {
        out[i] *= inv_sum;
    }
    
    return out;
}

// ============================================================================
// NORMALIZATION
// ============================================================================

EXPORT float* tensor_rms_norm(float* input, float* weight, size_t size, float eps) {
    float* out = (float*)malloc(size * sizeof(float));
    
    // Compute RMS
    float sum_sq = 0.0f;
    for (size_t i = 0; i < size; i++) {
        sum_sq += input[i] * input[i];
    }
    float rms = sqrtf(sum_sq / size + eps);
    float inv_rms = 1.0f / rms;
    
    // Normalize and scale
    for (size_t i = 0; i < size; i++) {
        out[i] = input[i] * inv_rms * weight[i % size];
    }
    
    return out;
}

// ============================================================================
// MATRIX OPERATIONS
// ============================================================================

EXPORT float* tensor_matmul(float* A, float* B, int M, int K, int N) {
    float* C = (float*)calloc(M * N, sizeof(float));
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[m * K + k] * B[k * N + n];
            }
            C[m * N + n] = sum;
        }
    }
    return C;
}

EXPORT float* tensor_scale(float* a, float scale, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) out[i] = a[i] * scale;
    return out;
}

// ============================================================================
// SWIGLU
// ============================================================================

EXPORT float* tensor_swiglu(float* gate, float* up, size_t size) {
    float* out = (float*)malloc(size * sizeof(float));
    for (size_t i = 0; i < size; i++) {
        float g = gate[i];
        float silu_g = g / (1.0f + expf(-g));
        out[i] = silu_g * up[i];
    }
    return out;
}

// ============================================================================
// MEMORY MANAGEMENT
// ============================================================================

EXPORT void tensor_free(float* data) {
    if (data) free(data);
}
