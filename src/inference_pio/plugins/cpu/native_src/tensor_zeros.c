/**
 * Tensor Operations - C Implementation
 * 
 * Minimal C implementation for essential tensor functions
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT __attribute__((visibility("default")))
#endif

/**
 * Create a tensor filled with zeros
 * Returns pointer to allocated memory (caller must free)
 */
EXPORT float* tensor_zeros(size_t size) {
    float* data = (float*)malloc(size * sizeof(float));
    if (!data) {
        return 0;
    }
    memset(data, 0, size * sizeof(float));
    return data;
}

/**
 * Create a tensor filled with ones
 */
EXPORT float* tensor_ones(size_t size) {
    float* data = (float*)malloc(size * sizeof(float));
    if (!data) {
        return 0;
    }
    for (size_t i = 0; i < size; i++) {
        data[i] = 1.0f;
    }
    return data;
}

/**
 * Create a tensor (wrapper for malloc)
 */
EXPORT float* create_tensor(int* shape, int ndim, int device_id) {
    size_t size = 1;
    for (int i = 0; i < ndim; i++) {
        size *= shape[i];
    }
    return tensor_zeros(size);
}

/**
 * Free tensor memory
 */
EXPORT void tensor_free(float* data) {
    if (data) {
        free(data);
    }
}

/**
 * Free a CTensor structure
 */
EXPORT void free_tensor(void* tensor_ptr) {
    if (tensor_ptr) {
        free(tensor_ptr);
    }
}

/**
 * Softmax function
 */
EXPORT void tensor_softmax(float* input, float* output, size_t size) {
    // Find max for numerical stability
    float max_val = input[0];
    for (size_t i = 1; i < size; i++) {
        if (input[i] > max_val) max_val = input[i];
    }
    
    // Compute exp and sum
    float sum = 0.0f;
    for (size_t i = 0; i < size; i++) {
        output[i] = expf(input[i] - max_val);
        sum += output[i];
    }
    
    // Normalize
    float inv_sum = 1.0f / (sum + 1e-6f);
    for (size_t i = 0; i < size; i++) {
        output[i] *= inv_sum;
    }
}

/**
 * SiLU activation: out = x * sigmoid(x)
 */
EXPORT void tensor_silu(float* input, float* output, size_t size) {
    for (size_t i = 0; i < size; i++) {
        float sigmoid = 1.0f / (1.0f + expf(-input[i]));
        output[i] = input[i] * sigmoid;
    }
}

/**
 * GELU activation
 */
EXPORT void tensor_gelu(float* input, float* output, size_t size) {
    const float sqrt_2_pi = 0.7978845608028654f;
    for (size_t i = 0; i < size; i++) {
        float x = input[i];
        output[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_pi * (x + 0.044715f * x * x * x)));
    }
}

/**
 * RMS Norm
 */
EXPORT void tensor_rms_norm(float* input, float* output, float* weight, size_t size, float eps) {
    // Compute RMS
    float sum_sq = 0.0f;
    for (size_t i = 0; i < size; i++) {
        sum_sq += input[i] * input[i];
    }
    float rms = sqrtf(sum_sq / size + eps);
    float inv_rms = 1.0f / rms;
    
    // Normalize and scale
    for (size_t i = 0; i < size; i++) {
        output[i] = input[i] * inv_rms * weight[i % size];
    }
}

/**
 * Matrix multiplication: C = A * B
 * A: [M, K], B: [K, N], C: [M, N]
 */
EXPORT void tensor_matmul(float* A, float* B, float* C, int M, int K, int N) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[m * K + k] * B[k * N + n];
            }
            C[m * N + n] = sum;
        }
    }
}

/**
 * Element-wise addition: out = a + b
 */
EXPORT void tensor_add(float* a, float* b, float* out, size_t size) {
    for (size_t i = 0; i < size; i++) {
        out[i] = a[i] + b[i];
    }
}

/**
 * Element-wise multiplication: out = a * b
 */
EXPORT void tensor_mul(float* a, float* b, float* out, size_t size) {
    for (size_t i = 0; i < size; i++) {
        out[i] = a[i] * b[i];
    }
}

/**
 * Scale: out = a * scale
 */
EXPORT void tensor_scale(float* a, float* out, float scale, size_t size) {
    for (size_t i = 0; i < size; i++) {
        out[i] = a[i] * scale;
    }
}

/**
 * Fill: t = value
 */
EXPORT void tensor_fill(float* t, float value, size_t size) {
    for (size_t i = 0; i < size; i++) {
        t[i] = value;
    }
}

/**
 * Copy: dst = src
 */
EXPORT void tensor_copy(float* src, float* dst, size_t size) {
    memcpy(dst, src, size * sizeof(float));
}

/**
 * SwiGLU: out = SiLU(gate) * up
 */
EXPORT void tensor_swiglu(float* gate, float* up, float* out, size_t size) {
    for (size_t i = 0; i < size; i++) {
        float g = gate[i];
        float silu_g = g / (1.0f + expf(-g));
        out[i] = silu_g * up[i];
    }
}

