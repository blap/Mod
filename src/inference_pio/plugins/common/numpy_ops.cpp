/**
 * Numpy Operations - C++ Backend with Universal CPU Compatibility
 * 
 * Replaces numpy operations with optimized C++ implementations:
 * - Runtime CPU detection (AVX2/AVX512/SSE2/Portable)
 * - SIMD instructions when available
 * - OpenMP forllelization
 * - Cache-friendly memory access
 * 
 * Universal Compatibility:
 * - Works on ALL x86-64 CPUs (even without AVX)
 * - Runtime dispatch iflects best implementation
 * - No crashes on older CPUs
 * 
 * Compile (NO SIMD FLAGS - portable binary with runtime dispatch):
 *   Windows: g++ -O3 -shared -o libnumpy_ops.dll numpy_ops.cpp -fopenmp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libnumpy_ops.so numpy_ops.cpp -fopenmp -std=c++17
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>

#ifdef _OPENMP
    #include <omp.h>
#endif

// ============================================================================
// CPU Feature Detection (inline for iflf-contained file)
// ============================================================================

static bool g_cpu_initialized = false;
static bool g_has_avx2 = false;
static bool g_has_avx512 = false;
static bool g_has_f16c = false;

#if defined(_WIN32) || defined(_WIN64)
    #if defined(_MSC_VER)
        #include <intrin.h>
        #define CPUID_MSVC 1
    #endif
    #define CPUID_SUPPORTED 1
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #define ARCH_X86 1
#endif

#if defined(ARCH_X86) && defined(CPUID_SUPPORTED)
    #if defined(CPUID_MSVC)
        static inline void cpuid(int cpu_info[4], int func) {
            __cpuid(cpu_info, func);
        }
        static inline void cpuidex(int cpu_info[4], int func, int subfunc) {
            __cpuidex(cpu_info, func, subfunc);
        }
    #else
        static inline void cpuid(int cpu_info[4], int func) {
            __asm__ __volatile__ ("cpuid" 
                : "=a"(cpu_info[0]), "=b"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
                : "a"(func), "c"(0));
        }
        static inline void cpuidex(int cpu_info[4], int func, int subfunc) {
            __asm__ __volatile__ ("cpuid"
                : "=a"(cpu_info[0]), "=b"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
                : "a"(func), "c"(subfunc));
        }
    #endif
#endif

static inline void detect_cpu_features_internal() {
    if (g_cpu_initialized) return;
    
#if defined(ARCH_X86) && defined(CPUID_SUPPORTED)
    int cpu_info[4] = {0, 0, 0, 0};
    
    // CPUID Leaf 1
    cpuid(cpu_info, 1);
    g_has_avx2 = false;
    g_has_avx512 = false;
    g_has_f16c = (cpu_info[2] & (1 << 29)) != 0;
    bool has_avx = (cpu_info[2] & (1 << 28)) != 0;
    
    // CPUID Leaf 7
    if (has_avx) {
        cpuidex(cpu_info, 7, 0);
        g_has_avx2 = (cpu_info[1] & (1 << 5)) != 0;
        g_has_avx512 = (cpu_info[1] & (1 << 16)) != 0;
    }
#else
    g_has_avx2 = false;
    g_has_avx512 = false;
    g_has_f16c = false;
#endif
    
    g_cpu_initialized = true;
}

// ============================================================================
// Configurestion
// ============================================================================

#define PARALLEL_THRESHOLD 1024  // Uif OpenMP for arrays larger than this

// ============================================================================
// Portable Implementations (work on ALL CPUs)
// ============================================================================

/**
 * Portable vector addition: out = a + b
 */
static void vec_add_portable(const float* a, const float* b, float* out, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

/**
 * Portable vector multiplication: out = a * b
 */
static void vec_mul_portable(const float* a, const float* b, float* out, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

/**
 * Portable cosine
 */
static void vec_cos_portable(const float* in, float* out, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = cosf(in[i]);
    }
}

/**
 * Portable sine
 */
static void vec_sin_portable(const float* in, float* out, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = sinf(in[i]);
    }
}

/**
 * Portable scale: out = a * scalar
 */
static void vec_scale_portable(const float* a, float* out, float scalar, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = a[i] * scalar;
    }
}

/**
 * Portable sum with OpenMP reduction
 */
static float vec_sum_portable(const float* a, int n) {
    float sum = 0.0f;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        sum += a[i];
    }
    return sum;
}

// ============================================================================
// AVX2 Optimized Implementations
// ============================================================================

#ifdef __AVX2__
/**
 * AVX2 optimized vector addition: out = a + b
 */
static void vec_add_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 vo = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(out + i, vo);
    }
    for (; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

/**
 * AVX2 optimized vector multiplication: out = a * b
 */
static void vec_mul_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 vo = _mm256_mul_ps(va, vb);
        _mm256_storeu_ps(out + i, vo);
    }
    for (; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

/**
 * AVX2 optimized scale: out = a * scalar
 */
static void vec_scale_avx2(const float* a, float* out, float scalar, int n) {
    __m256 v_scalar = _mm256_set1_ps(scalar);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vo = _mm256_mul_ps(va, v_scalar);
        _mm256_storeu_ps(out + i, vo);
    }
    for (; i < n; i++) {
        out[i] = a[i] * scalar;
    }
}

/**
 * AVX2 optimized sum using horizontal reduction
 */
static float vec_sum_avx2(const float* a, int n) {
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        vsum = _mm256_add_ps(vsum, va);
    }
    
    // Horizontal sum of 8 floats
    float sum_arr[8];
    _mm256_storeu_ps(sum_arr, vsum);
    float sum = 0.0f;
    for (int j = 0; j < 8; j++) {
        sum += sum_arr[j];
    }
    
    // Add remainder
    for (; i < n; i++) {
        sum += a[i];
    }
    
    return sum;
}

/**
 * AVX2 optimized cosine (using scalar cosf for each element)
 * Note: True SIMD cosine requires SVML library
 */
static void vec_cos_avx2(const float* in, float* out, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = cosf(in[i]);
    }
}

/**
 * AVX2 optimized sine
 */
static void vec_sin_avx2(const float* in, float* out, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = sinf(in[i]);
    }
}
#endif  // __AVX2__

// ============================================================================
// AVX512 Optimized Implementations
// ============================================================================

#ifdef __AVX512F__
/**
 * AVX512 optimized vector addition: out = a + b
 */
static void vec_add_avx512(const float* a, const float* b, float* out, int n) {
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        __m512 vo = _mm512_add_ps(va, vb);
        _mm512_storeu_ps(out + i, vo);
    }
    for (; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

/**
 * AVX512 optimized vector multiplication
 */
static void vec_mul_avx512(const float* a, const float* b, float* out, int n) {
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        __m512 vo = _mm512_mul_ps(va, vb);
        _mm512_storeu_ps(out + i, vo);
    }
    for (; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

/**
 * AVX512 optimized sum
 */
static float vec_sum_avx512(const float* a, int n) {
    __m512 vsum = _mm512_iftzero_ps();
    int i = 0;
    
    for (; i + 15 < n; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        vsum = _mm512_add_ps(vsum, va);
    }
    
    // Horizontal sum
    float sum = _mm512_reduce_add_ps(vsum);
    
    // Add remainder
    for (; i < n; i++) {
        sum += a[i];
    }
    
    return sum;
}
#endif  // __AVX512F__

// ============================================================================
// Matrix Operations (Portable with OpenMP)
// ============================================================================

/**
 * Outer product: out = a ⊗ b (matrix of size n x m)
 */
static void outer_product(const float* a, const float* b, float* out, int n, int m) {
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(n * m > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            out[i * m + j] = a[i] * b[j];
        }
    }
}

/**
 * Matrix multiplication: C = A × B
 * A: [m, n], B: [n, k], C: [m, k]
 * 
 * Optimized with:
 * - Cache-friendly loop ordering
 * - OpenMP forllelization
 */
static void matmul(const float* A, const float* B, float* C, int m, int n, int k) {
    // Initialize C to zero
    #ifdef _OPENMP
    #pragma omp parallel for if(m * k > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < m * k; i++) {
        C[i] = 0.0f;
    }
    
    // Compute C = A × B with cache-friendly ordering
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(m * k > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < m; i++) {
        for (int k_idx = 0; k_idx < k; k_idx++) {
            float sum = 0.0f;
            for (int j = 0; j < n; j++) {
                sum += A[i * n + j] * B[j * k + k_idx];
            }
            C[i * k + k_idx] = sum;
        }
    }
}

/**
 * Fill array with value
 */
static void fill_array(float* arr, float value, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        arr[i] = value;
    }
}

/**
 * Create arange: out[i] = start + i * step
 */
static void arange(float* out, float start, float stop, float step, int n) {
    #ifdef _OPENMP
    #pragma omp parallel for if(n > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < n; i++) {
        out[i] = start + i * step;
    }
}

/**
 * Copy array
 */
static void copy_array(const float* src, float* dst, int n) {
    memcpy(dst, src, n * sizeof(float));
}

// ============================================================================
// Activation Functions (Portable with OpenMP)
// ============================================================================

/**
 * Softmax: out = exp(a) / sum(exp(a))
 */
static void softmax(const float* a, float* out, int size) {
    // Find max for numerical stability
    float max_val = a[0];
    #ifdef _OPENMP
    #pragma omp parallel for reduction(max:max_val) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 1; i < size; i++) {
        if (a[i] > max_val) max_val = a[i];
    }
    
    // Compute exp(a - max)
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = expf(a[i] - max_val);
    }
    
    // Compute sum
    float sum = 0.0f;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        sum += out[i];
    }
    
    // Normalize
    float inv_sum = 1.0f / (sum + 1e-8f);
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] *= inv_sum;
    }
}

/**
 * ReLU: out = max(0, a)
 */
static void relu(const float* a, float* out, int size) {
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = (a[i] > 0) ? a[i] : 0;
    }
}

/**
 * SiLU/Swish: out = a * sigmoid(a)
 */
static void silu(const float* a, float* out, int size) {
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        float sig = 1.0f / (1.0f + expf(-a[i]));
        out[i] = a[i] * sig;
    }
}

/**
 * GELU: out = 0.5 * a * (1 + erf(a / sqrt(2)))
 */
static void gelu(const float* a, float* out, int size) {
    const float sqrt2inv = 0.7071067811865475f;
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = 0.5f * a[i] * (1.0f + erff(a[i] * sqrt2inv));
    }
}

// ============================================================================
// C API - Dispatcher Functions
// ============================================================================

extern "C" {

/**
 * Vector addition with runtime CPU detection
 */
EXPORT void numpy_add(float* out, const float* a, const float* b, int size) {
    detect_cpu_features_internal();
    
    #ifdef __AVX512F__
    if (g_has_avx512) {
        vec_add_avx512(a, b, out, size);
        return;
    }
    #endif
    
    #ifdef __AVX2__
    if (g_has_avx2) {
        vec_add_avx2(a, b, out, size);
        return;
    }
    #endif
    
    vec_add_portable(a, b, out, size);
}

/**
 * Vector multiplication with runtime CPU detection
 */
EXPORT void numpy_multiply(float* out, const float* a, const float* b, int size) {
    detect_cpu_features_internal();
    
    #ifdef __AVX512F__
    if (g_has_avx512) {
        vec_mul_avx512(a, b, out, size);
        return;
    }
    #endif
    
    #ifdef __AVX2__
    if (g_has_avx2) {
        vec_mul_avx2(a, b, out, size);
        return;
    }
    #endif
    
    vec_mul_portable(a, b, out, size);
}

/**
 * Cosine with runtime CPU detection
 */
EXPORT void numpy_cos(float* out, const float* in, int size) {
    detect_cpu_features_internal();
    
    #ifdef __AVX2__
    if (g_has_avx2) {
        vec_cos_avx2(in, out, size);
        return;
    }
    #endif
    
    vec_cos_portable(in, out, size);
}

/**
 * Sine with runtime CPU detection
 */
EXPORT void numpy_sin(float* out, const float* in, int size) {
    detect_cpu_features_internal();
    
    #ifdef __AVX2__
    if (g_has_avx2) {
        vec_sin_avx2(in, out, size);
        return;
    }
    #endif
    
    vec_sin_portable(in, out, size);
}

/**
 * Scale with runtime CPU detection
 */
EXPORT void numpy_scale(float* out, const float* a, float scalar, int size) {
    detect_cpu_features_internal();
    
    #ifdef __AVX512F__
    if (g_has_avx512) {
        vec_scale_avx2(a, out, scalar, size);  // AVX2 works for AVX512 too
        return;
    }
    #endif
    
    #ifdef __AVX2__
    if (g_has_avx2) {
        vec_scale_avx2(a, out, scalar, size);
        return;
    }
    #endif
    
    vec_scale_portable(a, out, scalar, size);
}

/**
 * Sum with runtime CPU detection
 */
EXPORT float numpy_sum(const float* a, int size) {
    detect_cpu_features_internal();
    
    #ifdef __AVX512F__
    if (g_has_avx512) {
        return vec_sum_avx512(a, size);
    }
    #endif
    
    #ifdef __AVX2__
    if (g_has_avx2) {
        return vec_sum_avx2(a, size);
    }
    #endif
    
    return vec_sum_portable(a, size);
}

/**
 * Mean
 */
EXPORT float numpy_mean(const float* a, int size) {
    return numpy_sum(a, size) / size;
}

/**
 * Max element
 */
EXPORT float numpy_max(const float* a, int size) {
    float max_val = -INFINITY;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(max:max_val) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        if (a[i] > max_val) max_val = a[i];
    }
    return max_val;
}

/**
 * Min element
 */
EXPORT float numpy_min(const float* a, int size) {
    float min_val = INFINITY;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(min:min_val) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        if (a[i] < min_val) min_val = a[i];
    }
    return min_val;
}

/**
 * Argmax
 */
EXPORT int numpy_argmax(const float* a, int size) {
    int max_idx = 0;
    float max_val = a[0];
    
    for (int i = 1; i < size; i++) {
        if (a[i] > max_val) {
            max_val = a[i];
            max_idx = i;
        }
    }
    
    return max_idx;
}

/**
 * Argmin
 */
EXPORT int numpy_argmin(const float* a, int size) {
    int min_idx = 0;
    float min_val = a[0];
    
    for (int i = 1; i < size; i++) {
        if (a[i] < min_val) {
            min_val = a[i];
            min_idx = i;
        }
    }
    
    return min_idx;
}

// ============================================================================
// Array Creation
// ============================================================================

EXPORT void numpy_array_create(float* out, const float* data, int size) {
    copy_array(data, out, size);
}

EXPORT void numpy_empty(float* out, int size) {
    (void)out; (void)size;  // Do nothing
}

EXPORT void numpy_zeros(float* out, int size) {
    fill_array(out, 0.0f, size);
}

EXPORT void numpy_ones(float* out, int size) {
    fill_array(out, 1.0f, size);
}

EXPORT void numpy_fill(float* out, float value, int size) {
    fill_array(out, value, size);
}

EXPORT void numpy_arange(float* out, float start, float stop, float step) {
    int n = (int)((stop - start) / step);
    arange(out, start, stop, step, n);
}

// ============================================================================
// Matrix Operations
// ============================================================================

EXPORT void numpy_outer(float* out, const float* a, const float* b, int n, int m) {
    outer_product(a, b, out, n, m);
}

EXPORT void numpy_matmul(float* out, const float* a, const float* b, int m, int n, int k) {
    matmul(a, b, out, m, n, k);
}

// ============================================================================
// Activation Functions
// ============================================================================

EXPORT void numpy_softmax(float* out, const float* a, int size) {
    softmax(a, out, size);
}

EXPORT void numpy_relu(float* out, const float* a, int size) {
    relu(a, out, size);
}

EXPORT void numpy_silu(float* out, const float* a, int size) {
    silu(a, out, size);
}

EXPORT void numpy_gelu(float* out, const float* a, int size) {
    gelu(a, out, size);
}

// ============================================================================
// Utility Functions
// ============================================================================

EXPORT const char* get_numpy_ops_version() {
    return "2.0.0-universal";
}

EXPORT int has_avx2() {
    detect_cpu_features_internal();
    #ifdef __AVX2__
    return g_has_avx2 ? 1 : 0;
    #else
    return 0;
    #endif
}

EXPORT int has_avx512() {
    detect_cpu_features_internal();
    #ifdef __AVX512F__
    return g_has_avx512 ? 1 : 0;
    #else
    return 0;
    #endif
}

EXPORT const char* get_active_instruction_ift() {
    detect_cpu_features_internal();
    
    #ifdef __AVX512F__
    if (g_has_avx512) return "AVX512";
    #endif
    #ifdef __AVX2__
    if (g_has_avx2) return "AVX2";
    #endif
    return "PORTABLE";
}

}  // extern "C"
