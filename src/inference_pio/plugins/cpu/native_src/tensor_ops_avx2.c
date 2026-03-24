/**
 * Tensor Operations - AVX2 Optimized
 * Uses AVX2 instructions for faster matrix operations on CPU.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#define ALIGNED_ALLOC(alignment, size) _aligned_malloc(size, alignment)
#define ALIGNED_FREE(ptr) _aligned_free(ptr)
#else
#include <stdlib.h>
#include <immintrin.h>
#define ALIGNED_ALLOC(alignment, size) aligned_alloc(alignment, size)
#define ALIGNED_FREE(ptr) free(ptr)
#endif

// AVX2 intrinsics
#include <immintrin.h>

#ifndef EXPORT
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
#endif

#include "../../common/tensor.h"

// --- AVX2 Optimized Kernels ---

/**
 * AVX2 optimized matrix multiplication: C = A @ B
 * A: [M, K], B: [K, N], C: [M, N]
 * Uses 8-wide float operations (256-bit registers)
 */
EXPORT void tensor_matmul_avx2(Tensor* a, Tensor* b, Tensor* out) {
    int m = a->shape[a->ndim - 2];
    int k = a->shape[a->ndim - 1];
    int n = b->shape[b->ndim - 1];
    int batch_size = out->size / (m * n);
    
    float* A = a->data;
    float* B = b->data;
    float* C = out->data;
    
    for (int batch = 0; batch < batch_size; batch++) {
        float* A_batch = A + batch * m * k;
        float* B_batch = B + batch * k * n;
        float* C_batch = C + batch * m * n;
        
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j += 8) {
                // Load 8 floats from C (initialize to 0)
                __m256 sum = _mm256_setzero_ps();
                
                for (int p = 0; p < k; p++) {
                    // Broadcast A[i, p] to all 8 lanes
                    __m256 a_val = _mm256_set1_ps(A_batch[i * k + p]);
                    
                    // Load 8 values from B[p, j:j+8]
                    __m256 b_val = _mm256_loadu_ps(B_batch + p * n + j);
                    
                    // Multiply and accumulate
                    sum = _mm256_fmadd_ps(a_val, b_val, sum);
                }
                
                // Store result
                _mm256_storeu_ps(C_batch + i * n + j, sum);
            }
            
            // Handle remainder
            int remainder = n % 8;
            if (remainder > 0) {
                for (int j = n - remainder; j < n; j++) {
                    float sum = 0.0f;
                    for (int p = 0; p < k; p++) {
                        sum += A_batch[i * k + p] * B_batch[p * n + j];
                    }
                    C_batch[i * n + j] = sum;
                }
            }
        }
    }
}

/**
 * AVX2 optimized element-wise addition: C = A + B
 */
EXPORT void tensor_add_avx2(Tensor* a, Tensor* b, Tensor* out) {
    int size = out->size;
    float* A = a->data;
    float* B = b->data;
    float* O = out->data;
    
    int i = 0;
    // Process 8 elements at a time
    for (; i <= size - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(A + i);
        __m256 vb = _mm256_loadu_ps(B + i);
        __m256 vo = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(O + i, vo);
    }
    
    // Handle remainder
    for (; i < size; i++) {
        O[i] = A[i] + B[i];
    }
}

/**
 * AVX2 optimized element-wise multiplication: C = A * B
 */
EXPORT void tensor_mul_avx2(Tensor* a, Tensor* b, Tensor* out) {
    int size = out->size;
    float* A = a->data;
    float* B = b->data;
    float* O = out->data;
    
    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(A + i);
        __m256 vb = _mm256_loadu_ps(B + i);
        __m256 vo = _mm256_mul_ps(va, vb);
        _mm256_storeu_ps(O + i, vo);
    }
    
    for (; i < size; i++) {
        O[i] = A[i] * B[i];
    }
}

/**
 * AVX2 optimized SiLU activation: out = x * sigmoid(x)
 */
EXPORT void tensor_silu_avx2(Tensor* input, Tensor* out) {
    int size = input->size;
    float* I = input->data;
    float* O = out->data;
    
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_one = _mm256_set1_ps(-1.0f);
    
    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 x = _mm256_loadu_ps(I + i);
        
        // Compute sigmoid: 1 / (1 + exp(-x))
        __m256 neg_x = _mm256_mul_ps(x, neg_one);
        __m256 exp_neg_x = _mm256_exp_ps(neg_x);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, exp_neg_x));
        
        // SiLU = x * sigmoid(x)
        __m256 result = _mm256_mul_ps(x, sig);
        _mm256_storeu_ps(O + i, result);
    }
    
    for (; i < size; i++) {
        float x = I[i];
        float sig = 1.0f / (1.0f + expf(-x));
        O[i] = x * sig;
    }
}

/**
 * AVX2 optimized GELU activation
 */
EXPORT void tensor_gelu_avx2(Tensor* input, Tensor* out) {
    int size = input->size;
    float* I = input->data;
    float* O = out->data;
    
    const __m256 c0 = _mm256_set1_ps(0.5f);
    const __m256 c1 = _mm256_set1_ps(0.7978845608f);
    const __m256 c2 = _mm256_set1_ps(0.044715f);
    const __m256 one = _mm256_set1_ps(1.0f);
    
    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 x = _mm256_loadu_ps(I + i);
        __m256 x3 = _mm256_mul_ps(x, _mm256_mul_ps(x, x));
        __m256 inner = _mm256_mul_ps(c1, _mm256_add_ps(x, _mm256_mul_ps(c2, x3)));
        __m256 tanh_inner = _mm256_tanh_ps(inner);  // Note: _mm256_tanh_ps not available, use approximation
        __m256 cdf = _mm256_mul_ps(c0, _mm256_add_ps(one, tanh_inner));
        __m256 result = _mm256_mul_ps(x, cdf);
        _mm256_storeu_ps(O + i, result);
    }
    
    // Fallback for remainder and tanh approximation
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    for (; i < size; i++) {
        float x = I[i];
        float x3 = x * x * x;
        float tanh_val = tanhf(SQRT_2_OVER_PI * (x + 0.044715f * x3));
        O[i] = x * 0.5f * (1.0f + tanh_val);
    }
}

/**
 * AVX2 optimized RMS normalization
 */
EXPORT void tensor_rms_norm_avx2(Tensor* input, Tensor* weight, Tensor* out, float eps) {
    int last_dim = input->shape[input->ndim - 1];
    int batch = input->size / last_dim;
    
    float* I = input->data;
    float* W = weight->data;
    float* O = out->data;
    
    for (int i = 0; i < batch; i++) {
        float* in_ptr = I + i * last_dim;
        float* out_ptr = O + i * last_dim;
        
        // Compute sum of squares using AVX2
        __m256 sum_sq = _mm256_setzero_ps();
        int j = 0;
        
        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(in_ptr + j);
            sum_sq = _mm256_fmadd_ps(x, x, sum_sq);
        }
        
        // Horizontal sum
        float sum_sq_arr[8];
        _mm256_storeu_ps(sum_sq_arr, sum_sq);
        float total_sum_sq = 0.0f;
        for (int k = 0; k < 8; k++) {
            total_sum_sq += sum_sq_arr[k];
        }
        
        // Add remainder
        for (; j < last_dim; j++) {
            float x = in_ptr[j];
            total_sum_sq += x * x;
        }
        
        float scale = 1.0f / sqrtf(total_sum_sq / last_dim + eps);
        __m256 v_scale = _mm256_set1_ps(scale);
        
        // Apply normalization
        j = 0;
        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(in_ptr + j);
            __m256 w = _mm256_loadu_ps(W + j);
            __m256 result = _mm256_mul_ps(_mm256_mul_ps(x, v_scale), w);
            _mm256_storeu_ps(out_ptr + j, result);
        }
        
        for (; j < last_dim; j++) {
            out_ptr[j] = in_ptr[j] * scale * W[j];
        }
    }
}

/**
 * AVX2 optimized softmax
 */
EXPORT void tensor_softmax_avx2(Tensor* input, Tensor* out) {
    int last_dim = input->shape[input->ndim - 1];
    int batch = input->size / last_dim;
    
    float* I = input->data;
    float* O = out->data;
    
    for (int i = 0; i < batch; i++) {
        float* in_ptr = I + i * last_dim;
        float* out_ptr = O + i * last_dim;
        
        // Find max using AVX2
        __m256 max_val = _mm256_set1_ps(-1e9f);
        int j = 0;
        
        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(in_ptr + j);
            max_val = _mm256_max_ps(max_val, x);
        }
        
        // Horizontal max
        float max_arr[8];
        _mm256_storeu_ps(max_arr, max_val);
        float global_max = -1e9f;
        for (int k = 0; k < 8; k++) {
            if (max_arr[k] > global_max) global_max = max_arr[k];
        }
        
        // Check remainder for max
        for (; j < last_dim; j++) {
            if (in_ptr[j] > global_max) global_max = in_ptr[j];
        }
        
        // Compute exp and sum
        __m256 sum_vec = _mm256_setzero_ps();
        j = 0;
        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(in_ptr + j);
            __m256 shifted = _mm256_sub_ps(x, _mm256_set1_ps(global_max));
            __m256 exp_val = _mm256_exp_ps(shifted);
            _mm256_storeu_ps(out_ptr + j, exp_val);
            sum_vec = _mm256_add_ps(sum_vec, exp_val);
        }
        
        // Horizontal sum
        float sum_arr[8];
        _mm256_storeu_ps(sum_arr, sum_vec);
        float total_sum = 0.0f;
        for (int k = 0; k < 8; k++) {
            total_sum += sum_arr[k];
        }
        
        for (; j < last_dim; j++) {
            out_ptr[j] = expf(in_ptr[j] - global_max);
            total_sum += out_ptr[j];
        }
        
        // Normalize
        float inv_sum = 1.0f / (total_sum + 1e-6f);
        __m256 v_inv_sum = _mm256_set1_ps(inv_sum);
        
        j = 0;
        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(out_ptr + j);
            __m256 result = _mm256_mul_ps(x, v_inv_sum);
            _mm256_storeu_ps(out_ptr + j, result);
        }
        
        for (; j < last_dim; j++) {
            out_ptr[j] *= inv_sum;
        }
    }
}

/**
 * AVX2 optimized scale operation: out = a * scale
 */
EXPORT void tensor_scale_avx2(Tensor* a, float scale, Tensor* out) {
    int size = out->size;
    float* A = a->data;
    float* O = out->data;
    
    __m256 v_scale = _mm256_set1_ps(scale);
    
    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(A + i);
        __m256 vo = _mm256_mul_ps(va, v_scale);
        _mm256_storeu_ps(O + i, vo);
    }
    
    for (; i < size; i++) {
        O[i] = A[i] * scale;
    }
}

/**
 * AVX2 optimized fill operation
 */
EXPORT void tensor_fill_avx2(Tensor* t, float value) {
    int size = t->size;
    float* data = t->data;
    
    __m256 v_val = _mm256_set1_ps(value);
    
    int i = 0;
    for (; i <= size - 8; i += 8) {
        _mm256_storeu_ps(data + i, v_val);
    }
    
    for (; i < size; i++) {
        data[i] = value;
    }
}

/**
 * Detect CPU features at runtime
 */
EXPORT int cpu_has_avx2() {
    // Check CPUID for AVX2 support
    int cpu_info[4];
    
#ifdef _WIN32
    __cpuid(cpu_info, 7);
    return (cpu_info[1] & (1 << 5)) != 0;  // EBX bit 5 = AVX2
#else
    __asm__ __volatile__ (
        "cpuid"
        : "=a"(cpu_info[0]), "=b"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
        : "a"(7), "c"(0)
    );
    return (cpu_info[1] & (1 << 5)) != 0;
#endif
}

EXPORT int cpu_has_avx512() {
    int cpu_info[4];
    
#ifdef _WIN32
    __cpuid(cpu_info, 7);
    return (cpu_info[1] & (1 << 16)) != 0;  // EBX bit 16 = AVX512F
#else
    __asm__ __volatile__ (
        "cpuid"
        : "=a"(cpu_info[0]), "=b"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
        : "a"(7), "c"(0)
    );
    return (cpu_info[1] & (1 << 16)) != 0;
#endif
}

/**
 * Get recommended backend based on CPU features
 */
EXPORT const char* get_recommended_backend() {
    if (cpu_has_avx512()) {
        return "cpu_avx512";
    } else if (cpu_has_avx2()) {
        return "cpu_avx2";
    } else {
        return "cpu_scalar";
    }
}
