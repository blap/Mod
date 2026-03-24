/**
 * =============================================================================
 * TENSOR OPERATIONS - AVX2 OPTIMIZED (C++)
 * =============================================================================
 *
 * Modern C++ implementation of AVX2-optimized tensor operations.
 * Uses AVX2 intrinsics for 8-wide SIMD parallelism.
 *
 * Requirements:
 * - CPU with AVX2 support (Intel Haswell+, AMD Excavator+)
 * - Compiler with AVX2 support (-mavx2 flag)
 */

#ifndef TENSOR_OPS_AVX2_CPP_H
#define TENSOR_OPS_AVX2_CPP_H

#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _WIN32
    #include <intrin.h>
    #define ALIGNED_ALLOC(alignment, size) _aligned_malloc(size, alignment)
    #define ALIGNED_FREE(ptr) _aligned_free(ptr)
#else
    #include <cstdlib>
    #include <cpuid.h>
    #define ALIGNED_ALLOC(alignment, size) aligned_alloc(alignment, size)
    #define ALIGNED_FREE(ptr) free(ptr)
#endif

// AVX2 intrinsics
#include <immintrin.h>

#ifdef _WIN32
    #define EXPORT_CPP __declspec(dllexport)
#else
    #define EXPORT_CPP __attribute__((visibility("default")))
#endif

namespace inference_pio {

// ============================================================================
// CPU Feature Detection
// ============================================================================

/**
 * CPU feature flags
 */
struct CpuFeatures {
    bool has_avx2 = false;
    bool has_avx512 = false;
    bool has_fma = false;
};

/**
 * Detect CPU features at runtime
 */
EXPORT_CPP inline CpuFeatures detect_cpu_features() {
    CpuFeatures features;
    
#ifdef _WIN32
    int cpu_info[4];
    __cpuid(cpu_info, 1);
    features.has_avx2 = (cpu_info[2] & (1 << 5)) != 0;  // EBX bit 5
    features.has_fma = (cpu_info[2] & (1 << 12)) != 0;  // EBX bit 12
    
    __cpuid(cpu_info, 7);
    features.has_avx512 = (cpu_info[1] & (1 << 16)) != 0;  // EBX bit 16
#else
    unsigned int eax, ebx, ecx, edx;
    
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        features.has_avx2 = (ecx & (1 << 5)) != 0;
        features.has_fma = (ecx & (1 << 12)) != 0;
    }
    
    if (__get_cpuid(7, &eax, &ebx, &ecx, &edx)) {
        features.has_avx512 = (ebx & (1 << 16)) != 0;
    }
#endif
    
    return features;
}

/**
 * Get recommended backend based on CPU features
 */
EXPORT_CPP inline std::string get_recommended_backend() {
    CpuFeatures features = detect_cpu_features();
    
    if (features.has_avx512) {
        return "cpu_avx512";
    } else if (features.has_avx2) {
        return "cpu_avx2";
    } else {
        return "cpu_scalar";
    }
}

// ============================================================================
// AVX2 Optimized Operations
// ============================================================================

/**
 * AVX2 optimized matrix multiplication: C = A @ B
 * A: [M, K], B: [K, N], C: [M, N]
 * Uses 8-wide float operations (256-bit registers)
 */
EXPORT_CPP void tensor_matmul_avx2(
    const float* a, const float* b, float* out,
    int m, int k, int n, int batch_size = 1) {
    
    const float* A = a;
    const float* B = b;
    float* C = out;

    for (int batch = 0; batch < batch_size; ++batch) {
        const float* A_batch = A + batch * m * k;
        const float* B_batch = B + batch * k * n;
        float* C_batch = C + batch * m * n;

        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; j += 8) {
                // Load 8 floats from C (initialize to 0)
                __m256 sum = _mm256_setzero_ps();

                for (int p = 0; p < k; ++p) {
                    // Broadcast A[i, p] to all 8 lanes
                    __m256 a_val = _mm256_set1_ps(A_batch[i * k + p]);

                    // Load 8 values from B[p, j:j+8]
                    __m256 b_val = _mm256_loadu_ps(B_batch + p * n + j);

                    // Multiply and accumulate using FMA
                    sum = _mm256_fmadd_ps(a_val, b_val, sum);
                }

                // Store result
                _mm256_storeu_ps(C_batch + i * n + j, sum);
            }

            // Handle remainder
            int remainder = n % 8;
            if (remainder > 0) {
                for (int j = n - remainder; j < n; ++j) {
                    float sum = 0.0f;
                    for (int p = 0; p < k; ++p) {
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
EXPORT_CPP void tensor_add_avx2(
    const float* a, const float* b, float* out, int size) {
    
    const float* A = a;
    const float* B = b;
    float* O = out;

    int i = 0;
    // Process 8 elements at a time
    for (; i <= size - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(A + i);
        __m256 vb = _mm256_loadu_ps(B + i);
        __m256 vo = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(O + i, vo);
    }

    // Handle remainder
    for (; i < size; ++i) {
        O[i] = A[i] + B[i];
    }
}

/**
 * AVX2 optimized element-wise multiplication: C = A * B
 */
EXPORT_CPP void tensor_mul_avx2(
    const float* a, const float* b, float* out, int size) {
    
    const float* A = a;
    const float* B = b;
    float* O = out;

    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(A + i);
        __m256 vb = _mm256_loadu_ps(B + i);
        __m256 vo = _mm256_mul_ps(va, vb);
        _mm256_storeu_ps(O + i, vo);
    }

    for (; i < size; ++i) {
        O[i] = A[i] * B[i];
    }
}

/**
 * AVX2 optimized SiLU activation: out = x * sigmoid(x)
 */
EXPORT_CPP void tensor_silu_avx2(const float* input, float* out, int size) {
    const float* I = input;
    float* O = out;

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

    for (; i < size; ++i) {
        float x = I[i];
        float sig = 1.0f / (1.0f + std::exp(-x));
        O[i] = x * sig;
    }
}

/**
 * AVX2 optimized GELU activation
 * Note: _mm256_tanh_ps is not available, use approximation
 */
EXPORT_CPP void tensor_gelu_avx2(const float* input, float* out, int size) {
    const float* I = input;
    float* O = out;

    const __m256 c0 = _mm256_set1_ps(0.5f);
    const __m256 c1 = _mm256_set1_ps(0.7978845608f);
    const __m256 c2 = _mm256_set1_ps(0.044715f);
    const __m256 one = _mm256_set1_ps(1.0f);

    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 x = _mm256_loadu_ps(I + i);
        __m256 x3 = _mm256_mul_ps(x, _mm256_mul_ps(x, x));
        __m256 inner = _mm256_mul_ps(c1, _mm256_add_ps(x, _mm256_mul_ps(c2, x3)));
        
        // tanh approximation using exp
        __m256 exp_2x = _mm256_exp_ps(_mm256_mul_ps(inner, _mm256_set1_ps(2.0f)));
        __m256 tanh_inner = _mm256_div_ps(
            _mm256_sub_ps(exp_2x, one),
            _mm256_add_ps(exp_2x, one)
        );
        
        __m256 cdf = _mm256_mul_ps(c0, _mm256_add_ps(one, tanh_inner));
        __m256 result = _mm256_mul_ps(x, cdf);
        _mm256_storeu_ps(O + i, result);
    }

    // Fallback for remainder
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    for (; i < size; ++i) {
        float x = I[i];
        float x3 = x * x * x;
        float tanh_val = std::tanh(SQRT_2_OVER_PI * (x + 0.044715f * x3));
        O[i] = x * 0.5f * (1.0f + tanh_val);
    }
}

/**
 * AVX2 optimized RMS normalization
 */
EXPORT_CPP void tensor_rms_norm_avx2(
    const float* input, const float* weight, float* out,
    int last_dim, int batch, float eps) {
    
    const float* I = input;
    const float* W = weight;
    float* O = out;

    for (int i = 0; i < batch; ++i) {
        const float* in_ptr = I + i * last_dim;
        float* out_ptr = O + i * last_dim;

        // Compute sum of squares using AVX2
        __m256 sum_sq = _mm256_setzero_ps();
        int j = 0;

        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(in_ptr + j);
            sum_sq = _mm256_fmadd_ps(x, x, sum_sq);
        }

        // Horizontal sum
        alignas(32) float sum_sq_arr[8];
        _mm256_store_ps(sum_sq_arr, sum_sq);
        float total_sum_sq = 0.0f;
        for (int k = 0; k < 8; ++k) {
            total_sum_sq += sum_sq_arr[k];
        }

        // Add remainder
        for (; j < last_dim; ++j) {
            float x = in_ptr[j];
            total_sum_sq += x * x;
        }

        float scale = 1.0f / std::sqrt(total_sum_sq / last_dim + eps);
        __m256 v_scale = _mm256_set1_ps(scale);

        // Apply normalization
        j = 0;
        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(in_ptr + j);
            __m256 w = _mm256_loadu_ps(W + j);
            __m256 result = _mm256_mul_ps(_mm256_mul_ps(x, v_scale), w);
            _mm256_storeu_ps(out_ptr + j, result);
        }

        for (; j < last_dim; ++j) {
            out_ptr[j] = in_ptr[j] * scale * W[j];
        }
    }
}

/**
 * AVX2 optimized softmax
 */
EXPORT_CPP void tensor_softmax_avx2(
    const float* input, float* out, int last_dim, int batch) {
    
    const float* I = input;
    float* O = out;

    for (int i = 0; i < batch; ++i) {
        const float* in_ptr = I + i * last_dim;
        float* out_ptr = O + i * last_dim;

        // Find max using AVX2
        __m256 max_val = _mm256_set1_ps(-1e9f);
        int j = 0;

        for (; j <= last_dim - 8; j += 8) {
            __m256 x = _mm256_loadu_ps(in_ptr + j);
            max_val = _mm256_max_ps(max_val, x);
        }

        // Horizontal max
        alignas(32) float max_arr[8];
        _mm256_store_ps(max_arr, max_val);
        float global_max = -1e9f;
        for (int k = 0; k < 8; ++k) {
            if (max_arr[k] > global_max) global_max = max_arr[k];
        }

        // Check remainder for max
        for (; j < last_dim; ++j) {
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
        alignas(32) float sum_arr[8];
        _mm256_store_ps(sum_arr, sum_vec);
        float total_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            total_sum += sum_arr[k];
        }

        for (; j < last_dim; ++j) {
            out_ptr[j] = std::exp(in_ptr[j] - global_max);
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

        for (; j < last_dim; ++j) {
            out_ptr[j] *= inv_sum;
        }
    }
}

/**
 * AVX2 optimized scale operation: out = a * scale
 */
EXPORT_CPP void tensor_scale_avx2(
    const float* a, float scale, float* out, int size) {
    
    const float* A = a;
    float* O = out;

    __m256 v_scale = _mm256_set1_ps(scale);

    int i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(A + i);
        __m256 vo = _mm256_mul_ps(va, v_scale);
        _mm256_storeu_ps(O + i, vo);
    }

    for (; i < size; ++i) {
        O[i] = A[i] * scale;
    }
}

/**
 * AVX2 optimized fill operation
 */
EXPORT_CPP void tensor_fill_avx2(float* data, float value, int size) {
    __m256 v_val = _mm256_set1_ps(value);

    int i = 0;
    for (; i <= size - 8; i += 8) {
        _mm256_storeu_ps(data + i, v_val);
    }

    for (; i < size; ++i) {
        data[i] = value;
    }
}

// ============================================================================
// Int8 Quantization (DP4A simulation for CPU)
// ============================================================================

/**
 * Int8 dot product helper (scalar fallback)
 */
inline float dot_product_int8(const int8_t* a, const int8_t* b, int size) {
    int sum = 0;
    int i = 0;
    
    // Manual unroll for Scalar performance
    for (; i <= size - 8; i += 8) {
        sum += a[i] * b[i];
        sum += a[i+1] * b[i+1];
        sum += a[i+2] * b[i+2];
        sum += a[i+3] * b[i+3];
        sum += a[i+4] * b[i+4];
        sum += a[i+5] * b[i+5];
        sum += a[i+6] * b[i+6];
        sum += a[i+7] * b[i+7];
    }
    
    for (; i < size; ++i) {
        sum += a[i] * b[i];
    }
    
    return static_cast<float>(sum);
}

/**
 * Int8 matrix multiplication (scalar fallback for CPU)
 */
EXPORT_CPP void tensor_matmul_int8(
    const int8_t* a, const int8_t* b, float* out,
    int m, int k, int n, int batch_size = 1) {
    
    for (int batch = 0; batch < batch_size; ++batch) {
        const int8_t* A = a + batch * m * k;
        const int8_t* B = b + batch * k * n;
        float* C = out + batch * m * n;

        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                int sum = 0;
                for (int p = 0; p < k; ++p) {
                    sum += A[i * k + p] * B[p * n + j];
                }
                C[i * n + j] = static_cast<float>(sum);
            }
        }
    }
}

// ============================================================================
// Fused Operations
// ============================================================================

/**
 * Fused Add-Bias-Activation
 * Out = Act(A + B + Bias)
 */
EXPORT_CPP void tensor_fused_add_bias_activation(
    const float* a, const float* b, const float* bias,
    float* out, int size, const std::string& act_type) {
    
    const float* A = a;
    const float* B = b;
    float* O = out;

    if (act_type == "silu") {
        for (int i = 0; i < size; ++i) {
            float val = A[i] + B[i];
            if (bias) val += bias[i % (bias ? size : 1)];
            O[i] = val / (1.0f + std::exp(-val));
        }
    } else if (act_type == "gelu") {
        constexpr float SQRT_2_OVER_PI = 0.7978845608f;
        for (int i = 0; i < size; ++i) {
            float val = A[i] + B[i];
            if (bias) val += bias[i % (bias ? size : 1)];
            float x3 = val * val * val;
            O[i] = val * 0.5f * (1.0f + std::tanh(SQRT_2_OVER_PI * (val + 0.044715f * x3)));
        }
    } else {
        // No activation
        for (int i = 0; i < size; ++i) {
            float val = A[i] + B[i];
            if (bias) val += bias[i % (bias ? size : 1)];
            O[i] = val;
        }
    }
}

}  // namespace inference_pio

#endif  // TENSOR_OPS_AVX2_CPP_H
