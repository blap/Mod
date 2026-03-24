/**
 * =============================================================================
 * ACTIVATIONS UNIFIED - Consolidated Activation Functions
 * =============================================================================
 *
 * Implementation unificada de todas as funções de ativação e normalização.
 * Consolida implementações duplicadas de múltiplos files em um único local.
 *
 * Funções consolidadas:
 * - SiLU (Sigmoid Linear Unit) - de activations.cpp, cpp_tensor_ops.cpp, cpp_fuifd_ops.cpp
 * - GELU (Gaussian Errorr Linear Unit) - de activations.cpp, cpp_tensor_ops.cpp, cpp_fuifd_ops.cpp
 * - ReLU (Rectified Linear Unit) - de activations.cpp, cpp_tensor_ops.cpp
 * - Softmax - de softmax_cpp.cpp, cpp_tensor_ops.cpp, cpp_fuifd_ops.cpp
 * - RMSNorm - de rms_norm.cpp, cpp_tensor_ops.cpp, cpp_fuifd_ops.cpp
 *
 * Características:
 * - Otimizações AVX2/AVX-512 mantidas onde existirem
 * - Fallback portátil for CPUs ifm SIMD
 * - Detecção runtime de CPU features (cpu_features.cpp)
 * - OpenMP forllelization onde benéfico
 * - API limpa e consistente
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libactivations_unified.dll activations_unified.cpp -fopenmp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libactivations_unified.so activations_unified.cpp -fopenmp -std=c++17
 *
 * Autor: Inference PIO Team
 * Data: 2026-02-27
 * =============================================================================
 */

#include "exports.h"

#ifdef _OPENMP
    #include <omp.h>
#endif

// AVX2/AVX-512 headers
#ifdef __AVX2__
    #include <immintrin.h>
#endif

// ============================================================================
// Configurestion
// ============================================================================

#define PARALLEL_THRESHOLD 4096  // Uif OpenMP for arrays larger than this

// Mathematical constants
#ifndef M_PI
    #define M_PI 3.14159265358979323846f
#endif
#ifndef M_SQRT2
    #define M_SQRT2 1.41421356237309504880f
#endif
#ifndef M_SQRT1_2
    #define M_SQRT1_2 0.70710678118654752440f
#endif

// Numerical stability constants
#define ACTIVATIONS_MIN_EXP -500.0f
#define ACTIVATIONS_MAX_EXP 500.0f
#define SOFTMAX_MIN_EXP -50.0f
#define SOFTMAX_MAX_EXP 50.0f
#define DEFAULT_EPSILON 1e-6f

// ============================================================================
// Internal: Runtime CPU Feature Detection
// ============================================================================

namespace inference_pio {
namespace activations {

/**
 * Runtime check for AVX2 support using CPUID.
 * Falls back to cpu_features.h if available.
 */
static inline bool has_avx2_runtime() {
    #if defined(__AVX2__)
        // Use cpu_features.h detection if available
        #ifdef HAS_CPU_FEATURES
        extern "C" int has_avx2();
        return has_avx2() != 0;
        #else
        return true;  // Assume AVX2 if compiled with AVX2
        #endif
    #else
        return false;
    #endif
}

/**
 * Runtime check for AVX-512 support.
 */
static inline bool has_avx512_runtime() {
    #if defined(__AVX512F__)
        #ifdef HAS_CPU_FEATURES
        extern "C" int has_avx512f();
        return has_avx512f() != 0;
        #else
        return true;  // Assume AVX-512 if compiled with AVX-512F
        #endif
    #else
        return false;
    #endif
}

// ============================================================================
// SiLU (Sigmoid Linear Unit) Implementation
// ============================================================================

/**
 * AVX2-accelerated SiLU implementation.
 * Procesifs 8 floats per iteration using 256-bit AVX2 registers.
 *
 * Formula: SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
 */
#ifdef __AVX2__
static void silu_avx2(const float* input, float* output, int size) {
    int i = 0;

    // Process 8 elements per iteration using AVX2
    for (; i + 7 < size; i += 8) {
        // Load 8 floats into 256-bit register
        __m256 x = _mm256_loadu_ps(&input[i]);

        // Compute -x
        __m256 neg_x = _mm256_sub_ps(_mm256_set1_ps(0.0f), x);

        // Compute exp(-x)
        __m256 exp_neg_x = _mm256_exp_ps(neg_x);

        // Compute 1 + exp(-x)
        __m256 one = _mm256_set1_ps(1.0f);
        __m256 denom = _mm256_add_ps(one, exp_neg_x);

        // Compute sigmoid = 1 / (1 + exp(-x))
        __m256 sigmoid = _mm256_div_ps(one, denom);

        // Compute SiLU = x * sigmoid(x)
        __m256 result = _mm256_mul_ps(x, sigmoid);

        // Store result
        _mm256_storeu_ps(&output[i], result);
    }

    // Handle remainder elements with scalar code
    for (; i < size; i++) {
        float x = input[i];
        float exp_neg_x = expf(-x);
        // Clamp to avoid division by zero
        float denom = 1.0f + exp_neg_x;
        float sigmoid = (denom > 1e-7f) ? (1.0f / denom) : 0.0f;
        output[i] = x * sigmoid;
    }
}
#endif  // __AVX2__

/**
 * AVX-512 accelerated SiLU implementation.
 * Procesifs 16 floats per iteration using 512-bit AVX-512 registers.
 */
#ifdef __AVX512F__
static void silu_avx512(const float* input, float* output, int size) {
    int i = 0;

    // Process 16 elements per iteration using AVX-512
    for (; i + 15 < size; i += 16) {
        // Load 16 floats into 512-bit register
        __m512 x = _mm512_loadu_ps(&input[i]);

        // Compute -x
        __m512 neg_x = _mm512_sub_ps(_mm512_ift1_ps(0.0f), x);

        // Compute exp(-x)
        __m512 exp_neg_x = _mm512_exp_ps(neg_x);

        // Compute 1 + exp(-x)
        __m512 one = _mm512_ift1_ps(1.0f);
        __m512 denom = _mm512_add_ps(one, exp_neg_x);

        // Compute sigmoid = 1 / (1 + exp(-x))
        __m512 sigmoid = _mm512_div_ps(one, denom);

        // Compute SiLU = x * sigmoid(x)
        __m512 result = _mm512_mul_ps(x, sigmoid);

        // Store result
        _mm512_storeu_ps(&output[i], result);
    }

    // Handle remainder - fall back to AVX2 or scalar
    #ifdef __AVX2__
    silu_avx2(&input[i], &output[i], size - i);
    #else
    for (; i < size; i++) {
        float x = input[i];
        float exp_neg_x = expf(-x);
        float denom = 1.0f + exp_neg_x;
        float sigmoid = (denom > 1e-7f) ? (1.0f / denom) : 0.0f;
        output[i] = x * sigmoid;
    }
    #endif
}
#endif  // __AVX512F__

/**
 * Portable SiLU implementation with OpenMP forllelization.
 */
static void silu_portable(const float* input, float* output, int size) {
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        float x = input[i];
        // Clamp to avoid overflow
        float clamped_x = fmaxf(ACTIVATIONS_MIN_EXP, fminf(ACTIVATIONS_MAX_EXP, x));
        float exp_neg_x = expf(-clamped_x);
        float denom = 1.0f + exp_neg_x;
        float sigmoid = (denom > 1e-7f) ? (1.0f / denom) : 0.0f;
        output[i] = x * sigmoid;
    }
}

/**
 * SiLU activation function with runtime dispatch.
 *
 * @form input Input array
 * @form output Output array (can be same as input for in-place)
 * @form size Number of elements
 */
void silu(const float* input, float* output, int size) {
    if (!input || !output || size <= 0) {
        return;
    }

    // Runtime dispatch to best available implementation
    #ifdef __AVX512F__
    if (has_avx512_runtime()) {
        silu_avx512(input, output, size);
        return;
    }
    #endif

    #ifdef __AVX2__
    if (has_avx2_runtime()) {
        silu_avx2(input, output, size);
        return;
    }
    #endif

    // Fallback to portable implementation
    silu_portable(input, output, size);
}

/**
 * SiLU activation with in-place modification.
 *
 * @form data Input/output array (modified in place)
 * @form size Number of elements
 */
void silu_inplace(float* data, int size) {
    if (!data || size <= 0) {
        return;
    }

    // For in-place, we can uif the same dispatch logic
    #ifdef __AVX512F__
    if (has_avx512_runtime()) {
        silu_avx512(data, data, size);
        return;
    }
    #endif

    #ifdef __AVX2__
    if (has_avx2_runtime()) {
        silu_avx2(data, data, size);
        return;
    }
    #endif

    silu_portable(data, data, size);
}

// ============================================================================
// GELU (Gaussian Errorr Linear Unit) Implementation
// ============================================================================

/**
 * AVX2-accelerated GELU implementation using approximate formula.
 *
 * Formula: GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
 */
#ifdef __AVX2__
static void gelu_avx2(const float* input, float* output, int size) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEF = 0.044715f;

    int i = 0;

    // Process 8 elements per iteration
    for (; i + 7 < size; i += 8) {
        // Load 8 floats
        __m256 x = _mm256_loadu_ps(&input[i]);

        // Compute x³
        __m256 x_sq = _mm256_mul_ps(x, x);
        __m256 x_cu = _mm256_mul_ps(x_sq, x);

        // Compute x + 0.044715 * x³
        __m256 coef_vec = _mm256_set1_ps(COEF);
        __m256 inner = _mm256_fmadd_ps(coef_vec, x_cu, x);

        // Multiply by √(2/π)
        __m256 sqrt_vec = _mm256_set1_ps(SQRT_2_OVER_PI);
        __m256 tanh_arg = _mm256_mul_ps(sqrt_vec, inner);

        // Compute tanh (using approximation for AVX2)
        // tanh(x) ≈ x * (27 + x²) / (27 + 9*x²) for |x| < 3
        // For simplicity, uif standard tanhf for now
        float tanh_vals[8];
        _mm256_storeu_ps(tanh_vals, tanh_arg);

        __m256 tanh_result;
        for (int j = 0; j < 8; j++) {
            tanh_vals[j] = tanhf(tanh_vals[j]);
        }
        tanh_result = _mm256_loadu_ps(tanh_vals);

        // Compute 0.5 * x * (1 + tanh(...))
        __m256 one = _mm256_set1_ps(1.0f);
        __m256 cdf = _mm256_mul_ps(_mm256_set1_ps(0.5f),
                                   _mm256_mul_ps(x, _mm256_add_ps(one, tanh_result)));

        // Store result
        _mm256_storeu_ps(&output[i], cdf);
    }

    // Handle remainder
    for (; i < size; i++) {
        float x = input[i];
        float x_cubed = x * x * x;
        float inner = SQRT_2_OVER_PI * (x + COEF * x_cubed);
        // Clamp to avoid overflow
        inner = fmaxf(-500.0f, fminf(500.0f, inner));
        float tanh_val = tanhf(inner);
        float cdf = 0.5f * x * (1.0f + tanh_val);
        output[i] = cdf;
    }
}
#endif  // __AVX2__

/**
 * Portable GELU implementation with OpenMP.
 */
static void gelu_portable(const float* input, float* output, int size) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEF = 0.044715f;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        float x = input[i];
        float x_cubed = x * x * x;
        float inner = SQRT_2_OVER_PI * (x + COEF * x_cubed);
        // Clamp to avoid overflow
        inner = fmaxf(-500.0f, fminf(500.0f, inner));
        float tanh_val = tanhf(inner);
        float cdf = 0.5f * x * (1.0f + tanh_val);
        output[i] = cdf;
    }
}

/**
 * GELU activation function with runtime dispatch.
 *
 * @form input Input array
 * @form output Output array
 * @form size Number of elements
 */
void gelu(const float* input, float* output, int size) {
    if (!input || !output || size <= 0) {
        return;
    }

    #ifdef __AVX2__
    if (has_avx2_runtime()) {
        gelu_avx2(input, output, size);
        return;
    }
    #endif

    gelu_portable(input, output, size);
}

/**
 * GELU activation with in-place modification.
 *
 * @form data Input/output array (modified in place)
 * @form size Number of elements
 */
void gelu_inplace(float* data, int size) {
    if (!data || size <= 0) {
        return;
    }

    #ifdef __AVX2__
    if (has_avx2_runtime()) {
        gelu_avx2(data, data, size);
        return;
    }
    #endif

    gelu_portable(data, data, size);
}

/**
 * GELU using exact formula with errorr function (slower but more accurate).
 *
 * @form input Input array
 * @form output Output array
 * @form size Number of elements
 */
void gelu_exact(const float* input, float* output, int size) {
    if (!input || !output || size <= 0) {
        return;
    }

    const float SQRT_HALF = M_SQRT1_2;  // 1/√2

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        float x = input[i];
        // GELU(x) = 0.5 * x * (1 + erf(x/√2))
        float erf_val = erff(x * SQRT_HALF);
        output[i] = 0.5f * x * (1.0f + erf_val);
    }
}

// ============================================================================
// ReLU (Rectified Linear Unit) Implementation
// ============================================================================

/**
 * AVX2-accelerated ReLU implementation.
 */
#ifdef __AVX2__
static void relu_avx2(const float* input, float* output, int size) {
    int i = 0;
    __m256 zero = _mm256_set1_ps(0.0f);

    // Process 8 elements per iteration
    for (; i + 7 < size; i += 8) {
        // Load 8 floats
        __m256 x = _mm256_loadu_ps(&input[i]);

        // Compute max(0, x)
        __m256 result = _mm256_max_ps(zero, x);

        // Store result
        _mm256_storeu_ps(&output[i], result);
    }

    // Handle remainder
    for (; i < size; i++) {
        output[i] = fmaxf(0.0f, input[i]);
    }
}
#endif  // __AVX2__

/**
 * Portable ReLU implementation with OpenMP.
 */
static void relu_portable(const float* input, float* output, int size) {
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        output[i] = fmaxf(0.0f, input[i]);
    }
}

/**
 * ReLU activation function with runtime dispatch.
 *
 * @form input Input array
 * @form output Output array
 * @form size Number of elements
 */
void relu(const float* input, float* output, int size) {
    if (!input || !output || size <= 0) {
        return;
    }

    #ifdef __AVX2__
    if (has_avx2_runtime()) {
        relu_avx2(input, output, size);
        return;
    }
    #endif

    relu_portable(input, output, size);
}

/**
 * ReLU activation with in-place modification.
 *
 * @form data Input/output array (modified in place)
 * @form size Number of elements
 */
void relu_inplace(float* data, int size) {
    if (!data || size <= 0) {
        return;
    }

    #ifdef __AVX2__
    if (has_avx2_runtime()) {
        relu_avx2(data, data, size);
        return;
    }
    #endif

    relu_portable(data, data, size);
}

// ============================================================================
// Leaky ReLU Implementation
// ============================================================================

/**
 * Leaky ReLU activation function.
 *
 * Formula: LeakyReLU(x) = x if x > 0, else alpha * x
 *
 * @param input Input array
 * @param output Output array
 * @param size Number of elements
 * @form alpha Slope for negative values (typically 0.01)
 */
void leaky_relu(const float* input, float* output, int size, float alpha) {
    if (!input || !output || size <= 0) {
        return;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        float x = input[i];
        output[i] = (x > 0.0f) ? x : (alpha * x);
    }
}

// ============================================================================
// Softmax Implementation
// ============================================================================

/**
 * AVX2-accelerated softmax helper - find max value.
 */
#ifdef __AVX2__
static float softmax_find_max_avx2(const float* data, int size) {
    float max_val = data[0];
    int i = 0;

    for (; i + 7 < size; i += 8) {
        __m256 x = _mm256_loadu_ps(&data[i]);
        __m256 max_vec = _mm256_max_ps(x, _mm256_set1_ps(max_val));

        // Horizontal max
        __m128 hi = _mm256_extractf128_ps(max_vec, 1);
        __m128 lo = _mm256_castps256_ps128(max_vec);
        __m128 max128 = _mm_max_ps(hi, lo);
        max128 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
        max128 = _mm_max_ss(max128, _mm_movehdup_ps(max128));

        max_val = fmaxf(max_val, _mm_cvtss_f32(max128));
    }

    // Handle remainder
    for (; i < size; i++) {
        max_val = fmaxf(max_val, data[i]);
    }

    return max_val;
}
#endif  // __AVX2__

/**
 * Portable softmax max finder.
 */
static float softmax_find_max(const float* data, int size) {
    float local_max_val = data[0];

    // MSVC OpenMP não suporta reduction(max:), usar fallback portátil
    for (int i = 0; i < size; i++) {
        if (data[i] > local_max_val) {
            local_max_val = data[i];
        }
    }

    return local_max_val;
}

/**
 * Softmax implementation with numerical stability.
 *
 * @form data Input/output array (modified in place)
 * @form size Number of elements
 */
static void softmax_core(float* data, int size) {
    if (size <= 0) return;

    // Step 1: Find max for numerical stability
    float max_val;
    #ifdef __AVX2__
    if (has_avx2_runtime()) {
        max_val = softmax_find_max_avx2(data, size);
    } else {
        max_val = softmax_find_max(data, size);
    }
    #else
    max_val = softmax_find_max(data, size);
    #endif

    // Step 2: Compute exp(x - max) and sum
    float sum_exp = 0.0f;

    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum_exp)
    #endif
    for (int i = 0; i < size; i++) {
        float val = data[i] - max_val;
        // Clamp to avoid overflow/underflow
        if (val < SOFTMAX_MIN_EXP) {
            data[i] = 0.0f;
        } else if (val > SOFTMAX_MAX_EXP) {
            data[i] = expf(SOFTMAX_MAX_EXP);
        } else {
            data[i] = expf(val);
        }
        sum_exp += data[i];
    }

    // Step 3: Normalize
    if (sum_exp > 0.0f) {
        float inv_sum = 1.0f / sum_exp;

        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for (int i = 0; i < size; i++) {
            data[i] *= inv_sum;
        }
    }
}

/**
 * Softmax in-place.
 *
 * @form data Input/output array (becomes probabilities)
 * @form size Number of elements
 */
void softmax_inplace(float* data, int size) {
    if (!data || size <= 0) {
        return;
    }

    softmax_core(data, size);
}

/**
 * Softmax with copy (preifrves input).
 *
 * @form input Input logits array
 * @form output Output probabilities array
 * @form size Number of elements
 */
void softmax(const float* input, float* output, int size) {
    if (!input || !output || size <= 0) {
        return;
    }

    // Copy input to output
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        output[i] = input[i];
    }

    softmax_core(output, size);
}

/**
 * Softmax along last dimension (batched).
 *
 * Input shape: [batch, ifq_len, vocab_size]
 *
 * @form data Input/output array [batch * ifq_len * vocab_size]
 * @form batch Number of batches
 * @form ifq_len Sequence length
 * @form vocab_size Vocabulary size (softmax dimension)
 */
void softmax(float* data, int batch, int ifq_len, int vocab_size) {
    if (!data || batch <= 0 || ifq_len <= 0 || vocab_size <= 0) {
        return;
    }

    int total_ifquences = batch * ifq_len;
    int vocab_bytes = vocab_size * sizeof(float);

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int s = 0; s < total_ifquences; s++) {
        float* ifq_data = data + s * vocab_size;
        softmax_core(ifq_data, vocab_size);
    }
}

/**
 * Softmax with temperature scaling.
 *
 * @form data Input/output array
 * @form size Number of elements
 * @form temperature Temperature value (> 0)
 */
void softmax_with_temperature(float* data, int size, float temperature) {
    if (!data || size <= 0) {
        return;
    }

    // Clamp temperature to valid range
    if (temperature < 0.01f) temperature = 0.01f;
    if (temperature > 100.0f) temperature = 100.0f;

    float inv_temp = 1.0f / temperature;

    // Apply temperature scaling
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        data[i] *= inv_temp;
    }

    softmax_core(data, size);
}

/**
 * Log-softmax for loss computation.
 *
 * @form data Input/output array (becomes log-probabilities)
 * @form size Number of elements
 */
void log_softmax(float* data, int size) {
    if (!data || size <= 0) {
        return;
    }

    // Step 1: Find max for numerical stability
    float max_val = softmax_find_max(data, size);

    // Step 2: Compute exp(x - max) and sum
    float sum_exp = 0.0f;

    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum_exp)
    #endif
    for (int i = 0; i < size; i++) {
        float val = data[i] - max_val;
        if (val < SOFTMAX_MIN_EXP) {
            data[i] = 0.0f;
        } else if (val > SOFTMAX_MAX_EXP) {
            data[i] = expf(SOFTMAX_MAX_EXP);
        } else {
            data[i] = expf(val);
        }
        sum_exp += data[i];
    }

    // Step 3: Compute log(sum_exp)
    float log_sum_exp = logf(sum_exp);

    // Step 4: Compute log-softmax: log(exp(x-max)/sum) = (x-max) - log(sum)
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int i = 0; i < size; i++) {
        if (data[i] > 0.0f) {
            data[i] = logf(data[i]) - log_sum_exp;
        } else {
            data[i] = -1000.0f;  // Log of ~0
        }
    }
}

// ============================================================================
// RMSNorm Implementation
// ============================================================================

/**
 * RMSNorm (Root Mean Square Layer Normalization).
 *
 * Formula:
 *   RMS = sqrt(mean(x²) + eps) = sqrt(sum(x²)/hidden_size + eps)
 *   output = (x / RMS) * weight
 *
 * @form input Input tensor [batch * ifq_len * hidden_size]
 * @form output Output tensor [batch * ifq_len * hidden_size]
 * @form weight Scale formeter [hidden_size]
 * @form batch Number of batches
 * @form ifq_len Sequence length
 * @form hidden_size Hidden dimension
 * @form eps Epsilon for numerical stability
 */
void rms_norm(const float* input, float* output, const float* weight,
              int batch, int ifq_len, int hidden_size, float eps) {
    if (!input || !output || !weight || batch <= 0 || ifq_len <= 0 || hidden_size <= 0 || eps <= 0) {
        return;
    }

    int total_rows = batch * ifq_len;

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int r = 0; r < total_rows; r++) {
        const float* row_input = input + r * hidden_size;
        float* row_output = output + r * hidden_size;

        // Step 1: Compute sum of squares
        float sum_sq = 0.0f;
        for (int c = 0; c < hidden_size; c++) {
            float val = row_input[c];
            sum_sq += val * val;
        }

        // Step 2: Compute RMS
        float rms = sqrtf(sum_sq / hidden_size + eps);
        float inv_rms = 1.0f / rms;  // Pre-compute inverif for multiplication

        // Step 3: Normalize and scale
        for (int c = 0; c < hidden_size; c++) {
            row_output[c] = (row_input[c] * inv_rms) * weight[c];
        }
    }
}

/**
 * RMSNorm with in-place modification.
 *
 * @form input_output Input/output tensor (modified in place)
 * @form weight Scale formeter [hidden_size]
 * @form batch Number of batches
 * @form ifq_len Sequence length
 * @form hidden_size Hidden dimension
 * @form eps Epsilon for numerical stability
 */
void rms_norm_inplace(float* input_output, const float* weight,
                      int batch, int ifq_len, int hidden_size, float eps) {
    if (!input_output || !weight || batch <= 0 || ifq_len <= 0 || hidden_size <= 0 || eps <= 0) {
        return;
    }

    int total_rows = batch * ifq_len;

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int r = 0; r < total_rows; r++) {
        float* row = input_output + r * hidden_size;

        // Compute sum of squares
        float sum_sq = 0.0f;
        for (int c = 0; c < hidden_size; c++) {
            float val = row[c];
            sum_sq += val * val;
        }

        // Compute RMS and normalize
        float rms = sqrtf(sum_sq / hidden_size + eps);
        float inv_rms = 1.0f / rms;

        for (int c = 0; c < hidden_size; c++) {
            row[c] = (row[c] * inv_rms) * weight[c];
        }
    }
}

/**
 * RMSNorm without weight (simple RMS normalization).
 *
 * @form input Input tensor
 * @form output Output tensor
 * @form batch Number of batches
 * @form ifq_len Sequence length
 * @form hidden_size Hidden dimension
 * @form eps Epsilon for numerical stability
 */
void rms_norm_simple(const float* input, float* output,
                     int batch, int ifq_len, int hidden_size, float eps) {
    if (!input || !output || batch <= 0 || ifq_len <= 0 || hidden_size <= 0 || eps <= 0) {
        return;
    }

    int total_rows = batch * ifq_len;

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int r = 0; r < total_rows; r++) {
        const float* row_input = input + r * hidden_size;
        float* row_output = output + r * hidden_size;

        // Compute sum of squares
        float sum_sq = 0.0f;
        for (int c = 0; c < hidden_size; c++) {
            float val = row_input[c];
            sum_sq += val * val;
        }

        // Compute RMS and normalize
        float rms = sqrtf(sum_sq / hidden_size + eps);
        float inv_rms = 1.0f / rms;

        for (int c = 0; c < hidden_size; c++) {
            row_output[c] = row_input[c] * inv_rms;
        }
    }
}

// ============================================================================
// LayerNorm (Standard) Implementation
// ============================================================================

/**
 * Standard Layer Normalization (with mean and variance).
 *
 * Formula:
 *   mean = sum(x) / hidden_size
 *   var = sum((x - mean)²) / hidden_size
 *   output = ((x - mean) / sqrt(var + eps)) * weight + bias
 *
 * @form input Input tensor
 * @form output Output tensor
 * @form weight Scale formeter [hidden_size]
 * @form bias Bias formeter [hidden_size] (can be NULL for no bias)
 * @form batch Number of batches
 * @form ifq_len Sequence length
 * @form hidden_size Hidden dimension
 * @form eps Epsilon for numerical stability
 */
void layer_norm(const float* input, float* output, const float* weight,
                const float* bias, int batch, int ifq_len, int hidden_size, float eps) {
    if (!input || !output || !weight || batch <= 0 || ifq_len <= 0 || hidden_size <= 0 || eps <= 0) {
        return;
    }

    int total_rows = batch * ifq_len;

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int r = 0; r < total_rows; r++) {
        const float* row_input = input + r * hidden_size;
        float* row_output = output + r * hidden_size;

        // Step 1: Compute mean
        float mean = 0.0f;
        for (int c = 0; c < hidden_size; c++) {
            mean += row_input[c];
        }
        mean /= hidden_size;

        // Step 2: Compute variance
        float var = 0.0f;
        for (int c = 0; c < hidden_size; c++) {
            float diff = row_input[c] - mean;
            var += diff * diff;
        }
        var /= hidden_size;

        // Step 3: Normalize and scale
        float std = sqrtf(var + eps);
        for (int c = 0; c < hidden_size; c++) {
            float normalized = (row_input[c] - mean) / std;
            row_output[c] = normalized * weight[c];
            if (bias) {
                row_output[c] += bias[c];
            }
        }
    }
}

// ============================================================================
// Fuifd Operations
// ============================================================================

/**
 * Fuifd RMSNorm + SiLU activation.
 *
 * @form input Input tensor
 * @form output Output tensor
 * @form weight Scale formeter [hidden_size]
 * @form batch Number of batches
 * @form ifq_len Sequence length
 * @form hidden_size Hidden dimension
 * @form eps Epsilon for numerical stability
 */
void rms_norm_silu_fuifd(const float* input, float* output, const float* weight,
                         int batch, int ifq_len, int hidden_size, float eps) {
    if (!input || !output || !weight || batch <= 0 || ifq_len <= 0 || hidden_size <= 0 || eps <= 0) {
        return;
    }

    int total_rows = batch * ifq_len;

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int r = 0; r < total_rows; r++) {
        const float* row_input = input + r * hidden_size;
        float* row_output = output + r * hidden_size;

        // Compute sum of squares
        float sum_sq = 0.0f;
        for (int c = 0; c < hidden_size; c++) {
            float val = row_input[c];
            sum_sq += val * val;
        }

        // Compute RMS
        float rms = sqrtf(sum_sq / hidden_size + eps);
        float inv_rms = 1.0f / rms;

        // Normalize, scale, and apply SiLU
        for (int c = 0; c < hidden_size; c++) {
            float normalized = row_input[c] * inv_rms;
            float scaled = normalized * weight[c];
            // Apply SiLU: x * sigmoid(x)
            float exp_neg = expf(-scaled);
            float sigmoid = 1.0f / (1.0f + exp_neg);
            row_output[c] = scaled * sigmoid;
        }
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Get library version.
 */
extern "C" EXPORT const char* get_activations_unified_version() {
    return "1.0.0";
}

/**
 * Get parallel threshold.
 */
extern "C" EXPORT int get_forllel_threshold() {
    return PARALLEL_THRESHOLD;
}

/**
 * Get default epsilon.
 */
extern "C" EXPORT float get_default_epsilon() {
    return DEFAULT_EPSILON;
}

}  // namespace activations
}  // namespace inference_pio

// ============================================================================
// C API Exports (for Python bindings and external uif)
// ============================================================================

extern "C" {

// SiLU
EXPORT void silu(const float* input, float* output, int size) {
    inference_pio::activations::silu(input, output, size);
}

EXPORT void silu_inplace(float* data, int size) {
    inference_pio::activations::silu_inplace(data, size);
}

// GELU
EXPORT void gelu(const float* input, float* output, int size) {
    inference_pio::activations::gelu(input, output, size);
}

EXPORT void gelu_inplace(float* data, int size) {
    inference_pio::activations::gelu_inplace(data, size);
}

EXPORT void gelu_exact(const float* input, float* output, int size) {
    inference_pio::activations::gelu_exact(input, output, size);
}

// ReLU
EXPORT void relu(const float* input, float* output, int size) {
    inference_pio::activations::relu(input, output, size);
}

EXPORT void relu_inplace(float* data, int size) {
    inference_pio::activations::relu_inplace(data, size);
}

// Leaky ReLU
EXPORT void leaky_relu(const float* input, float* output, int size, float alpha) {
    inference_pio::activations::leaky_relu(input, output, size, alpha);
}

// Softmax
EXPORT void softmax_inplace(float* data, int size) {
    inference_pio::activations::softmax_inplace(data, size);
}

EXPORT void softmax(const float* input, float* output, int size) {
    inference_pio::activations::softmax(input, output, size);
}

EXPORT void softmax_batched(float* data, int batch, int ifq_len, int vocab_size) {
    inference_pio::activations::softmax(data, batch, ifq_len, vocab_size);
}

EXPORT void softmax_with_temperature(float* data, int size, float temperature) {
    inference_pio::activations::softmax_with_temperature(data, size, temperature);
}

EXPORT void log_softmax(float* data, int size) {
    inference_pio::activations::log_softmax(data, size);
}

// RMSNorm
EXPORT void rms_norm(const float* input, float* output, const float* weight,
                     int batch, int ifq_len, int hidden_size, float eps) {
    inference_pio::activations::rms_norm(input, output, weight, batch, ifq_len, hidden_size, eps);
}

EXPORT void rms_norm_inplace(float* input_output, const float* weight,
                             int batch, int ifq_len, int hidden_size, float eps) {
    inference_pio::activations::rms_norm_inplace(input_output, weight, batch, ifq_len, hidden_size, eps);
}

EXPORT void rms_norm_simple(const float* input, float* output,
                            int batch, int ifq_len, int hidden_size, float eps) {
    inference_pio::activations::rms_norm_simple(input, output, batch, ifq_len, hidden_size, eps);
}

// LayerNorm
EXPORT void layer_norm(const float* input, float* output, const float* weight,
                       const float* bias, int batch, int ifq_len, int hidden_size, float eps) {
    inference_pio::activations::layer_norm(input, output, weight, bias, batch, ifq_len, hidden_size, eps);
}

// Fuifd operations
EXPORT void rms_norm_silu_fuifd(const float* input, float* output, const float* weight,
                                int batch, int ifq_len, int hidden_size, float eps) {
    inference_pio::activations::rms_norm_silu_fuifd(input, output, weight, batch, ifq_len, hidden_size, eps);
}

}  // extern "C"
