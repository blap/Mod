// ============================================================================
// CPP TENSOR OPS - Minimalist Implementation
// ============================================================================
// MSVC-compatible implementation without collapse(2) OpenMP pragmas.
// Provides essential tensor operations for inference workloads.
// ============================================================================

#include "exports.h"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

// Definição mínima de Tensor para tensor_rms_norm
typedef struct {
    float* data;
    int* shape;
    int ndim;
    int size;
    int device_id;
    bool owns_data;
} Tensor;

// ============================================================================
// Constants
// ============================================================================

#define PARALLEL_THRESHOLD 1024
#define VERSION "2.0.0-minimal"

// ============================================================================
// HELPER FUNCTIONS (inline, simple loops)
// ============================================================================

static inline double fast_exp(double x) {
    // Prevent overflow/underflow
    if (x < -500.0) return 0.0;
    if (x > 500.0) return 1.0;
    return std::exp(x);
}

static inline double fast_sigmoid(double x) {
    if (x < -500.0) return 0.0;
    if (x > 500.0) return 1.0;
    return 1.0 / (1.0 + std::exp(-x));
}

// ============================================================================
// TENSOR CREATION
// ============================================================================

extern "C" EXPORT double* tensor_zeros(size_t size) {
    double* data = new double[size]();  // Value-initialize to zero
    return data;
}

extern "C" EXPORT double* tensor_ones(size_t size) {
    double* data = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        data[i] = 1.0;
    }
    
    return data;
}

extern "C" EXPORT double* tensor_full(size_t size, double value) {
    double* data = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        data[i] = value;
    }
    
    return data;
}

extern "C" EXPORT double* tensor_arange(double start, double stop, double step) {
    if (step <= 0.0) {
        return nullptr;
    }
    
    size_t size = static_cast<size_t>((stop - start) / step) + 1;
    double* data = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        data[i] = start + i * step;
    }
    
    return data;
}

extern "C" EXPORT double* tensor_linspace(double start, double stop, size_t num) {
    if (num == 0) {
        return nullptr;
    }
    
    double* data = new double[num];
    
    if (num == 1) {
        data[0] = start;
        return data;
    }
    
    double step = (stop - start) / static_cast<double>(num - 1);
    
    #ifdef _OPENMP
    #pragma omp parallel for if(num > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(num); i++) {
        data[i] = start + i * step;
    }
    
    return data;
}

// ============================================================================
// ELEMENT-WISE OPERATIONS
// ============================================================================

extern "C" EXPORT double* tensor_add(
    const double* a,
    const double* b,
    size_t size
) {
    if (a == nullptr || b == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = a[i] + b[i];
    }
    
    return result;
}

extern "C" EXPORT double* tensor_subtract(
    const double* a,
    const double* b,
    size_t size
) {
    if (a == nullptr || b == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = a[i] - b[i];
    }
    
    return result;
}

extern "C" EXPORT double* tensor_multiply(
    const double* a,
    const double* b,
    size_t size
) {
    if (a == nullptr || b == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = a[i] * b[i];
    }
    
    return result;
}

extern "C" EXPORT double* tensor_divide(
    const double* a,
    const double* b,
    size_t size
) {
    if (a == nullptr || b == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = (b[i] != 0.0) ? (a[i] / b[i]) : 0.0;
    }
    
    return result;
}

extern "C" EXPORT double* tensor_scale(
    const double* a,
    double scalar,
    size_t size
) {
    if (a == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = a[i] * scalar;
    }
    
    return result;
}

extern "C" EXPORT double* tensor_shift(
    const double* a,
    double scalar,
    size_t size
) {
    if (a == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = a[i] + scalar;
    }
    
    return result;
}

extern "C" EXPORT double* tensor_abs(
    const double* a,
    size_t size
) {
    if (a == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = std::abs(a[i]);
    }
    
    return result;
}

extern "C" EXPORT double* tensor_negate(
    const double* a,
    size_t size
) {
    if (a == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = -a[i];
    }
    
    return result;
}

extern "C" EXPORT double* tensor_minimum(
    const double* a,
    const double* b,
    size_t size
) {
    if (a == nullptr || b == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = (a[i] < b[i]) ? a[i] : b[i];
    }
    
    return result;
}

extern "C" EXPORT double* tensor_maximum(
    const double* a,
    const double* b,
    size_t size
) {
    if (a == nullptr || b == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = (a[i] > b[i]) ? a[i] : b[i];
    }
    
    return result;
}

extern "C" EXPORT double* tensor_clip(
    const double* a,
    double min_val,
    double max_val,
    size_t size
) {
    if (a == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        double val = a[i];
        if (val < min_val) val = min_val;
        if (val > max_val) val = max_val;
        result[i] = val;
    }
    
    return result;
}

// ============================================================================
// ACTIVATION FUNCTIONS
// ============================================================================

extern "C" EXPORT double* tensor_relu(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = (x[i] > 0.0) ? x[i] : 0.0;
    }
    
    return result;
}

extern "C" EXPORT double* tensor_sigmoid(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = fast_sigmoid(x[i]);
    }
    
    return result;
}

extern "C" EXPORT double* tensor_silu(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        double sig = fast_sigmoid(x[i]);
        result[i] = x[i] * sig;
    }
    
    return result;
}

extern "C" EXPORT double* tensor_gelu(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    const double sqrt_2_pi = 0.7978845608028654;  // sqrt(2/pi)
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        double val = x[i];
        double x_cubed = val * val * val;
        double tanh_arg = sqrt_2_pi * (val + 0.044715 * x_cubed);
        // Clamp tanh argument to prevent overflow
        if (tanh_arg < -500.0) tanh_arg = -500.0;
        if (tanh_arg > 500.0) tanh_arg = 500.0;
        result[i] = 0.5 * val * (1.0 + std::tanh(tanh_arg));
    }
    
    return result;
}

extern "C" EXPORT double* tensor_softmax(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    // Find max for numerical stability
    double max_val = x[0];
    for (size_t i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    
    // Compute exp(x - max) and sum
    double sum_exp = 0.0;
    for (size_t i = 0; i < size; i++) {
        result[i] = fast_exp(x[i] - max_val);
        sum_exp += result[i];
    }
    
    // Normalize
    if (sum_exp > 0.0) {
        #ifdef _OPENMP
        #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
        #endif
        for (int i = 0; i < static_cast<int>(size); i++) {
            result[i] /= sum_exp;
        }
    } else {
        // Fallback to uniform distribution
        double uniform = 1.0 / static_cast<double>(size);
        #ifdef _OPENMP
        #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
        #endif
        for (int i = 0; i < static_cast<int>(size); i++) {
            result[i] = uniform;
        }
    }
    
    return result;
}

extern "C" EXPORT double* tensor_leaky_relu(
    const double* x,
    double alpha,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = (x[i] > 0.0) ? x[i] : (alpha * x[i]);
    }
    
    return result;
}

// ============================================================================
// REDUCTION OPERATIONS
// ============================================================================

extern "C" EXPORT double tensor_sum(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return 0.0;
    }
    
    double sum = 0.0;
    
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        sum += x[i];
    }
    
    return sum;
}

extern "C" EXPORT double tensor_mean(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return 0.0;
    }
    
    double sum = tensor_sum(x, size);
    return sum / static_cast<double>(size);
}

extern "C" EXPORT double tensor_std(
    const double* x,
    size_t size
) {
    if (x == nullptr || size < 2) {
        return 0.0;
    }
    
    double mean = tensor_mean(x, size);
    double variance = 0.0;
    
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:variance) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        double diff = x[i] - mean;
        variance += diff * diff;
    }
    
    variance /= static_cast<double>(size);
    return std::sqrt(variance);
}

extern "C" EXPORT double tensor_min(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return 0.0;
    }
    
    double min_val = x[0];
    
    #ifdef _OPENMP
    #pragma omp parallel for reduction(min:min_val) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        if (x[i] < min_val) min_val = x[i];
    }
    
    return min_val;
}

extern "C" EXPORT double tensor_max(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return 0.0;
    }
    
    double max_val = x[0];
    
    #ifdef _OPENMP
    #pragma omp parallel for reduction(max:max_val) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    
    return max_val;
}

extern "C" EXPORT size_t tensor_argmax(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return 0;
    }
    
    size_t max_idx = 0;
    double max_val = x[0];
    
    for (size_t i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
            max_idx = i;
        }
    }
    
    return max_idx;
}

extern "C" EXPORT size_t tensor_argmin(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return 0;
    }
    
    size_t min_idx = 0;
    double min_val = x[0];
    
    for (size_t i = 1; i < size; i++) {
        if (x[i] < min_val) {
            min_val = x[i];
            min_idx = i;
        }
    }
    
    return min_idx;
}

// ============================================================================
// NORMALIZATION
// ============================================================================

extern "C" EXPORT double* tensor_layernorm(
    const double* x,
    const double* weight,
    const double* bias,
    size_t size,
    double eps
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    // Compute mean
    double mean = tensor_mean(x, size);
    
    // Compute variance
    double variance = 0.0;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:variance) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        double diff = x[i] - mean;
        variance += diff * diff;
    }
    variance /= static_cast<double>(size);
    
    // Compute reciprocal standard deviation
    double inv_std = 1.0 / std::sqrt(variance + eps);
    
    // Normalize and apply weight/bias
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        double normalized = (x[i] - mean) * inv_std;
        if (weight != nullptr) normalized *= weight[i];
        if (bias != nullptr) normalized += bias[i];
        result[i] = normalized;
    }
    
    return result;
}

extern "C" EXPORT double* tensor_rmsnorm(
    const double* x,
    const double* weight,
    size_t size,
    double eps
) {
    if (x == nullptr || size == 0) {
        return nullptr;
    }
    
    double* result = new double[size];
    
    // Compute mean of squares (RMS)
    double mean_sq = 0.0;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:mean_sq) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        mean_sq += x[i] * x[i];
    }
    mean_sq /= static_cast<double>(size);
    
    // Compute reciprocal RMS
    double inv_rms = 1.0 / std::sqrt(mean_sq + eps);
    
    // Normalize and apply weight
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        double normalized = x[i] * inv_rms;
        if (weight != nullptr) normalized *= weight[i];
        result[i] = normalized;
    }
    
    return result;
}

// ============================================================================
// MATRIX OPERATIONS
// ============================================================================

extern "C" EXPORT double* tensor_transpose(
    const double* matrix,
    size_t rows,
    size_t cols
) {
    if (matrix == nullptr || rows == 0 || cols == 0) {
        return nullptr;
    }
    
    size_t size = rows * cols;
    double* result = new double[size];
    
    // Simple transpose - cannot easily parallelize with single loop
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            result[j * rows + i] = matrix[i * cols + j];
        }
    }
    
    return result;
}

extern "C" EXPORT double* tensor_matmul(
    const double* a,
    const double* b,
    size_t m,
    size_t k,
    size_t n
) {
    // A: [m x k], B: [k x n], Result: [m x n]
    if (a == nullptr || b == nullptr || m == 0 || k == 0 || n == 0) {
        return nullptr;
    }
    
    size_t result_size = m * n;
    double* result = new double[result_size]();  // Zero-initialized
    
    // Simple matrix multiplication
    // Parallelize over output rows
    #ifdef _OPENMP
    #pragma omp parallel for if(m > 1 && result_size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(m); i++) {
        for (size_t j = 0; j < n; j++) {
            double sum = 0.0;
            for (size_t p = 0; p < k; p++) {
                sum += a[i * k + p] * b[p * n + j];
            }
            result[i * n + j] = sum;
        }
    }
    
    return result;
}

extern "C" EXPORT double tensor_dot(
    const double* a,
    const double* b,
    size_t size
) {
    if (a == nullptr || b == nullptr || size == 0) {
        return 0.0;
    }
    
    double sum = 0.0;
    
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        sum += a[i] * b[i];
    }
    
    return sum;
}

// ============================================================================
// TENSOR MANIPULATION
// ============================================================================

extern "C" EXPORT double* tensor_flatten(
    const double* matrix,
    size_t rows,
    size_t cols
) {
    if (matrix == nullptr || rows == 0 || cols == 0) {
        return nullptr;
    }
    
    size_t size = rows * cols;
    double* result = new double[size];
    
    // Copy data (already in row-major order)
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        result[i] = matrix[i];
    }
    
    return result;
}

extern "C" EXPORT double* tensor_reshape(
    const double* data,
    size_t old_size,
    size_t new_size
) {
    if (data == nullptr || old_size == 0 || new_size == 0) {
        return nullptr;
    }
    
    double* result = new double[new_size];
    size_t copy_size = (old_size < new_size) ? old_size : new_size;
    
    #ifdef _OPENMP
    #pragma omp parallel for if(copy_size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(copy_size); i++) {
        result[i] = data[i];
    }
    
    // Zero-fill if new_size > old_size
    if (new_size > old_size) {
        #ifdef _OPENMP
        #pragma omp parallel for if((new_size - old_size) > PARALLEL_THRESHOLD)
        #endif
        for (int i = static_cast<int>(old_size); i < static_cast<int>(new_size); i++) {
            result[i] = 0.0;
        }
    }
    
    return result;
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

extern "C" EXPORT const char* get_tensor_ops_version() {
    return VERSION;
}

extern "C" EXPORT int get_parallel_threshold() {
    return PARALLEL_THRESHOLD;
}

// ============================================================================
// CONSOLIDATED ALIASES (for Python wrapper compatibility)
// ============================================================================

extern "C" EXPORT double* cpp_softmax(
    const double* x,
    size_t size
) {
    return tensor_softmax(x, size);
}

extern "C" EXPORT double* cpp_silu(
    const double* x,
    size_t size
) {
    return tensor_silu(x, size);
}

extern "C" EXPORT double* cpp_gelu(
    const double* x,
    size_t size
) {
    return tensor_gelu(x, size);
}

extern "C" EXPORT double* cpp_rmsnorm(
    const double* x,
    const double* weight,
    size_t size,
    double eps
) {
    return tensor_rmsnorm(x, weight, size, eps);
}

extern "C" EXPORT double* cpp_layernorm(
    const double* x,
    const double* weight,
    const double* bias,
    size_t size,
    double eps
) {
    return tensor_layernorm(x, weight, bias, size, eps);
}

extern "C" EXPORT size_t cpp_softmax_sample(
    const double* x,
    size_t size,
    double temperature
) {
    if (x == nullptr || size == 0 || temperature <= 0.0) {
        return 0;
    }
    
    // Apply temperature scaling
    double* scaled = new double[size];
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        scaled[i] = x[i] / temperature;
    }
    
    // Compute softmax
    double max_val = scaled[0];
    for (size_t i = 1; i < size; i++) {
        if (scaled[i] > max_val) max_val = scaled[i];
    }
    
    double sum_exp = 0.0;
    for (size_t i = 0; i < size; i++) {
        scaled[i] = fast_exp(scaled[i] - max_val);
        sum_exp += scaled[i];
    }
    
    // Sample from categorical distribution
    double rand_val = static_cast<double>(rand()) / RAND_MAX;
    double cumsum = 0.0;
    size_t sample_idx = size - 1;
    
    for (size_t i = 0; i < size; i++) {
        double prob = scaled[i] / sum_exp;
        cumsum += prob;
        if (rand_val <= cumsum) {
            sample_idx = i;
            break;
        }
    }
    
    delete[] scaled;
    return sample_idx;
}

extern "C" EXPORT double cpp_entropy(
    const double* x,
    size_t size
) {
    if (x == nullptr || size == 0) {
        return 0.0;
    }
    
    double entropy = 0.0;
    
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:entropy) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        if (x[i] > 1e-10) {  // Avoid log(0)
            entropy -= x[i] * std::log(x[i]);
        }
    }
    
    return entropy;
}

extern "C" EXPORT double cpp_rms(
    const double* x,
    size_t size,
    double eps
) {
    if (x == nullptr || size == 0) {
        return 0.0;
    }

    double mean_sq = 0.0;

    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:mean_sq) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < static_cast<int>(size); i++) {
        mean_sq += x[i] * x[i];
    }
    mean_sq /= static_cast<double>(size);

    return std::sqrt(mean_sq + eps);
}

// Alias para compatibilidade com lazy_model_loader.cpp
// tensor_rms_norm usa float e Tensor*, enquanto tensor_rmsnorm usa double*
extern "C" EXPORT void tensor_rms_norm(Tensor* input, Tensor* weight, Tensor* out, float eps) {
    if (!input || !out || input->size == 0) return;
    
    const float* x = input->data;
    const float* w = weight ? weight->data : nullptr;
    float* result = out->data;
    size_t size = input->size;
    
    // Compute mean of squares (RMS)
    float mean_sq = 0.0f;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:mean_sq) if(size > PARALLEL_THRESHOLD)
    #endif
    for (size_t i = 0; i < size; i++) {
        mean_sq += x[i] * x[i];
    }
    mean_sq /= static_cast<float>(size);

    // Compute reciprocal RMS
    float inv_rms = 1.0f / std::sqrt(mean_sq + eps);

    // Normalize and apply weight
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (size_t i = 0; i < size; i++) {
        float normalized = x[i] * inv_rms;
        if (w != nullptr) normalized *= w[i];
        result[i] = normalized;
    }
}

// ============================================================================
// TENSOR MEMORY MANAGEMENT (from tensor.cpp)
// ============================================================================

// Forward declare is_mem_safe and mem_malloc from memory_guardian
extern "C" bool is_mem_safe(size_t bytes);
extern "C" void* mem_malloc(size_t bytes);
extern "C" void mem_status();

extern "C" EXPORT Tensor* create_tensor(int* shape, int ndim, int device_id) {
    if (!shape || ndim <= 0) {
        return nullptr;
    }

    // Allocate tensor structure
    Tensor* tensor = new Tensor();
    if (!tensor) {
        return nullptr;
    }

    // Initialize fields
    tensor->ndim = ndim;
    tensor->device_id = device_id;
    tensor->owns_data = true;

    // Allocate shape array
    tensor->shape = (int*)std::malloc(ndim * sizeof(int));
    if (!tensor->shape) {
        delete tensor;
        return nullptr;
    }

    // Calculate total size and copy shape
    tensor->size = 1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] <= 0) {
            std::free(tensor->shape);
            delete tensor;
            return nullptr;
        }
        tensor->shape[i] = shape[i];
        tensor->size *= shape[i];
    }

    // Allocate data memory
    size_t bytes = tensor->size * sizeof(float);
    tensor->data = (float*)std::malloc(bytes);

    if (!tensor->data) {
        std::free(tensor->shape);
        delete tensor;
        return nullptr;
    }

    // Initialize to zero
    std::memset(tensor->data, 0, bytes);

    return tensor;
}

extern "C" EXPORT void free_tensor(Tensor* t) {
    if (!t) {
        return;
    }

    // Free shape array
    if (t->shape) {
        std::free(t->shape);
        t->shape = nullptr;
    }

    // Free data
    if (t->owns_data && t->data) {
        std::free(t->data);
        t->data = nullptr;
    }

    // Free tensor structure
    delete t;
}

// Aliases para compatibilidade com Python ctypes
extern "C" EXPORT Tensor* tensor_ops_create_tensor(int* shape, int ndim, int device_id) {
    return create_tensor(shape, ndim, device_id);
}

extern "C" EXPORT void tensor_ops_free_tensor(Tensor* t) {
    free_tensor(t);
}

// Funções adicionais para compatibilidade com Python ctypes
extern "C" EXPORT int tensor_load_data(Tensor* t, const float* data, int size) {
    if (!t || !data || size <= 0) return -1;
    if (size > t->size) size = t->size;
    std::memcpy(t->data, data, size * sizeof(float));
    return 0;
}

extern "C" EXPORT size_t tensor_get_size(const Tensor* t) {
    return t ? t->size : 0;
}

extern "C" EXPORT int tensor_get_data_float(const Tensor* t, float* out, int size) {
    if (!t || !out || size <= 0) return -1;
    if (size > t->size) size = t->size;
    std::memcpy(out, t->data, size * sizeof(float));
    return 0;
}

extern "C" EXPORT void tensor_free(Tensor* t) {
    free_tensor(t);
}
