/**
 * C++ Tensor Operations for Qwen3-VL-2B - C ABI Compatible Version
 *
 * Pure C++ implementation of tensor operations with C-compatible ABI.
 * All exported functions use C calling convention for Python interoperability.
 *
 * Compile:
 *   Windows MSVC: cl /LD /O2 /openmp cpp_tensor_ops_c.cpp /o cpp_tensor_ops.dll
 *   Windows GCC: g++ -O3 -shared -o cpp_tensor_ops.dll cpp_tensor_ops_c.cpp -fopenmp -std=c++17
 */

#include "exports.h"
#include "tensor_common.h"  // CommonTensor unificado
#include <stdint.h>

#ifdef _OPENMP
    #include <omp.h>
#endif

// ============================================================================
// MEMORY GUARDIAN INTEGRATION
// ============================================================================

// Memory Guardian include (conditional - only if available)
#ifdef _WIN32
#include <windows.h>
typedef HMODULE MemoryGuardianHandle;
#else
#include <dlfcn.h>
typedef void* MemoryGuardianHandle;
#endif

static MemoryGuardianHandle g_memory_guardian_lib = NULL;
static int (*g_is_allocation_safe)(uint64_t) = NULL;
static void* (*g_safe_malloc)(uint64_t) = NULL;
static void (*g_print_memory_status)(void) = NULL;

/**
 * Initialize memory guardian (lazy loading).
 * Returns 1 if successful, 0 if library not available.
 */
static int init_memory_guardian() {
    if (g_memory_guardian_lib != NULL) {
        return (g_is_allocation_safe != NULL) ? 1 : 0;
    }

#ifdef _WIN32
    g_memory_guardian_lib = LoadLibraryA("memory_guardian.dll");
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "safe_malloc");
        g_print_memory_status = (void (*)(void))GetProcAddress(g_memory_guardian_lib, "print_memory_status");
    }
#else
    g_memory_guardian_lib = dlopen("./memory_guardian.so", RTLD_NOW);
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))dlsym(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))dlsym(g_memory_guardian_lib, "safe_malloc");
        g_print_memory_status = (void (*)(void))dlsym(g_memory_guardian_lib, "print_memory_status");
    }
#endif

    return (g_is_allocation_safe != NULL) ? 1 : 0;
}

/**
 * Check if allocation is safe using memory guardian.
 * Falls back to allowing allocation if library not available.
 */
static int is_mem_safe(uint64_t bytes) {
    if (init_memory_guardian() && g_is_allocation_safe) {
        return g_is_allocation_safe(bytes);
    }
    return 1;  // Allow if library not available
}

/**
 * Safe malloc wrapper.
 * Returns NULL if allocation would exceed limits.
 */
static void* mem_malloc(uint64_t size) {
    if (init_memory_guardian() && g_safe_malloc) {
        return g_safe_malloc(size);
    }
    return malloc(size);  // Fallback to standard malloc
}

/**
 * Print memory status if available.
 */
static void mem_status() {
    if (init_memory_guardian() && g_print_memory_status) {
        g_print_memory_status();
    }
}

// ============================================================================
// Configuration
// ============================================================================

#define PARALLEL_THRESHOLD 4096
#define EPSILON 1e-6
#define MAX_EXP_VALUE 500.0
#define MIN_EXP_VALUE -500.0

// ============================================================================
// C-Compatible ABI: Use extern "C" and flat arrays
// ============================================================================

extern "C" {

// ============================================================================
// Helper: Allocate and fill array (caller must free with tensor_free)
// ============================================================================

/**
 * Allocate a float array and fill with zeros.
 * Returns pointer to allocated memory.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT float* tensor_zeros_alloc(size_t size) {
    // MEMORY GUARD: Check if allocation is safe
    uint64_t required = (uint64_t)size * sizeof(float);
    if (!is_mem_safe(required)) {
        fprintf(stderr, "[Tensor Ops] Memory limit exceeded for zeros_alloc: %I64u bytes\n", required);
        return NULL;
    }

    float* result = (float*)mem_malloc(required);
    if (result) {
        memset(result, 0, size * sizeof(float));
    }
    return result;
}

/**
 * Allocate a float array and fill with ones.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT float* tensor_ones_alloc(size_t size) {
    // MEMORY GUARD: Check if allocation is safe
    uint64_t required = (uint64_t)size * sizeof(float);
    if (!is_mem_safe(required)) {
        fprintf(stderr, "[Tensor Ops] Memory limit exceeded for ones_alloc: %I64u bytes\n", required);
        return NULL;
    }

    float* result = (float*)mem_malloc(required);
    if (result) {
        for (size_t i = 0; i < size; i++) {
            result[i] = 1.0f;
        }
    }
    return result;
}

/**
 * Allocate a float array and fill with constant value.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT float* tensor_full_alloc(size_t size, float value) {
    // MEMORY GUARD: Check if allocation is safe
    uint64_t required = (uint64_t)size * sizeof(float);
    if (!is_mem_safe(required)) {
        fprintf(stderr, "[Tensor Ops] Memory limit exceeded for full_alloc: %I64u bytes\n", required);
        return NULL;
    }

    float* result = (float*)mem_malloc(required);
    if (result) {
        for (size_t i = 0; i < size; i++) {
            result[i] = value;
        }
    }
    return result;
}

/**
 * Free allocated tensor memory.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT void tensor_free(float* ptr) {
    if (ptr) {
        free(ptr);
    }
}

// ============================================================================
// TENSOR CREATION - C ABI Compatible
// ============================================================================

/**
 * Create tensor filled with zeros.
 * Usa float para compatibilidade com CommonTensor.
 *
 * @param data Output: pointer to allocated array
 * @param size Number of elements
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_zeros(float** data, size_t size) {
    if (!data || size == 0) {
        return -1;
    }

    // MEMORY GUARD: Check if allocation is safe
    uint64_t required = (uint64_t)size * sizeof(float);
    if (!is_mem_safe(required)) {
        fprintf(stderr, "[Tensor Ops] Memory limit exceeded for zeros: %I64u bytes\n", required);
        return -1;
    }

    *data = (float*)mem_malloc(required);
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = 0.0f;
    }

    return 0;
}

/**
 * Create tensor filled with ones.
 * Usa float para compatibilidade com CommonTensor.
 *
 * @param data Output: pointer to allocated array
 * @param size Number of elements
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_ones(float** data, size_t size) {
    if (!data || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = 1.0f;
    }

    return 0;
}

/**
 * Create tensor filled with a constant value.
 * Usa float para compatibilidade com CommonTensor.
 *
 * @param data Output: pointer to allocated array
 * @param size Number of elements
 * @param value Fill value
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_full(float** data, size_t size, float value) {
    if (!data || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = value;
    }

    return 0;
}

/**
 * Create tensor with evenly spaced values in range [start, stop).
 * Usa float para compatibilidade com CommonTensor.
 *
 * @param data Output: pointer to allocated array
 * @param start Start value (inclusive)
 * @param stop Stop value (exclusive)
 * @param step Step size
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_arange(float** data, float start, float stop, float step) {
    if (!data || step <= 0 || start >= stop) {
        return -1;
    }

    size_t size = (size_t)((stop - start) / step);
    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = start + i * step;
    }

    return 0;
}

/**
 * Create tensor with evenly spaced values between start and stop.
 * Usa float para compatibilidade com CommonTensor.
 *
 * @param data Output: pointer to allocated array
 * @param start Start value
 * @param stop Stop value
 * @param num Number of points to generate
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_linspace(float** data, float start, float stop, size_t num) {
    if (!data || num == 0) {
        return -1;
    }

    *data = (float*)malloc(num * sizeof(float));
    if (!*data) {
        return -1;
    }

    if (num == 1) {
        (*data)[0] = start;
        return 0;
    }

    float step = (stop - start) / (float)(num - 1);

    #ifdef _OPENMP
    #pragma omp parallel for if(num > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)num; i++) {
        (*data)[i] = start + i * step;
    }

    return 0;
}

// ============================================================================
// ELEMENT-WISE OPERATIONS - C ABI Compatible
// Usa float para compatibilidade com CommonTensor.
// ============================================================================

/**
 * Element-wise addition: result = a + b
 *
 * @param data Output: pointer to allocated result array
 * @param a First input array
 * @param b Second input array
 * @param size Number of elements
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_add(float** data, const float* a, const float* b, size_t size) {
    if (!data || !a || !b || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = a[i] + b[i];
    }

    return 0;
}

/**
 * Element-wise subtraction: result = a - b
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int cpp_tensor_subtract(float** data, const float* a, const float* b, size_t size) {
    if (!data || !a || !b || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = a[i] - b[i];
    }

    return 0;
}

/**
 * Element-wise multiplication: result = a * b
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int cpp_tensor_multiply(float** data, const float* a, const float* b, size_t size) {
    if (!data || !a || !b || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = a[i] * b[i];
    }

    return 0;
}

/**
 * Element-wise division: result = a / b
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int cpp_tensor_divide(float** data, const float* a, const float* b, size_t size) {
    if (!data || !a || !b || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = a[i] / b[i];
    }

    return 0;
}

/**
 * Scalar multiplication: result = a * scalar
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int cpp_tensor_scale(float** data, const float* a, float scalar, size_t size) {
    if (!data || !a || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = a[i] * scalar;
    }

    return 0;
}

// ============================================================================
// ACTIVATION FUNCTIONS - C ABI Compatible
// Usa float para compatibilidade com CommonTensor.
// ============================================================================

/**
 * ReLU activation: result = max(0, x)
 */
EXPORT int cpp_tensor_relu(float** data, const float* x, size_t size) {
    if (!data || !x || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        (*data)[i] = (x[i] > 0.0f) ? x[i] : 0.0f;
    }

    return 0;
}

/**
 * Sigmoid activation: result = 1 / (1 + exp(-x))
 */
EXPORT int cpp_tensor_sigmoid(float** data, const float* x, size_t size) {
    if (!data || !x || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        float val = x[i];
        if (val < MIN_EXP_VALUE) {
            (*data)[i] = 0.0f;
        } else if (val > MAX_EXP_VALUE) {
            (*data)[i] = 1.0f;
        } else {
            (*data)[i] = (float)(1.0 / (1.0 + std::exp(-val)));
        }
    }

    return 0;
}

/**
 * SiLU (Swish) activation: result = x * sigmoid(x)
 */
EXPORT int cpp_tensor_silu(float** data, const float* x, size_t size) {
    if (!data || !x || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        float val = x[i];
        float sigmoid;

        if (val < MIN_EXP_VALUE) {
            sigmoid = 0.0f;
        } else if (val > MAX_EXP_VALUE) {
            sigmoid = 1.0f;
        } else {
            sigmoid = (float)(1.0 / (1.0 + std::exp(-val)));
        }

        (*data)[i] = val * sigmoid;
    }

    return 0;
}

/**
 * GELU activation: GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */
EXPORT int cpp_tensor_gelu(float** data, const float* x, size_t size) {
    if (!data || !x || size == 0) {
        return -1;
    }

    const double sqrt_2_pi = 0.7978845608028654;

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        double val = (double)x[i];
        double x_cubed = val * val * val;
        double tanh_arg = sqrt_2_pi * (val + 0.044715 * x_cubed);
        tanh_arg = std::max(-500.0, std::min(500.0, tanh_arg));
        (*data)[i] = (float)(0.5 * val * (1.0 + std::tanh(tanh_arg)));
    }

    return 0;
}

/**
 * Numerically stable softmax.
 * Usa float para compatibilidade com CommonTensor.
 *
 * @param data Output: pointer to allocated result array
 * @param x Input array
 * @param size Number of elements
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_softmax(float** data, const float* x, size_t size) {
    if (!data || !x || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    // Find max for numerical stability
    float max_val = x[0];
    for (size_t i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    // Compute exp(x - max) and sum (usando double para precisão)
    double sum_exp = 0.0;
    for (size_t i = 0; i < size; i++) {
        double exp_val = std::exp((double)x[i] - (double)max_val);
        (*data)[i] = (float)exp_val;
        sum_exp += exp_val;
    }

    // Normalize
    if (sum_exp > 0.0) {
        double inv_sum = 1.0 / sum_exp;
        #ifdef _OPENMP
        #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
        #endif
        for (int i = 0; i < (int)size; i++) {
            (*data)[i] = (float)((double)(*data)[i] * inv_sum);
        }
    } else {
        float uniform = 1.0f / (float)size;
        for (size_t i = 0; i < size; i++) {
            (*data)[i] = uniform;
        }
    }

    return 0;
}

// ============================================================================
// REDUCTION OPERATIONS - C ABI Compatible
// Usa float para compatibilidade com CommonTensor.
// ============================================================================

/**
 * Sum of all elements.
 */
EXPORT float cpp_tensor_sum(const float* x, size_t size) {
    if (!x || size == 0) {
        return 0.0f;
    }

    float sum = 0.0f;

    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum)
    #endif
    for (int i = 0; i < (int)size; i++) {
        sum += x[i];
    }

    return sum;
}

/**
 * Mean (average) of all elements.
 */
EXPORT float cpp_tensor_mean(const float* x, size_t size) {
    if (!x || size == 0) {
        return 0.0f;
    }
    return cpp_tensor_sum(x, size) / (float)size;
}

/**
 * Maximum value in array.
 */
EXPORT float cpp_tensor_max(const float* x, size_t size) {
    if (!x || size == 0) {
        return 0.0f;
    }

    float max_val = x[0];
    for (size_t i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    return max_val;
}

/**
 * Minimum value in array.
 */
EXPORT float cpp_tensor_min(const float* x, size_t size) {
    if (!x || size == 0) {
        return 0.0f;
    }

    float min_val = x[0];
    for (size_t i = 1; i < size; i++) {
        if (x[i] < min_val) {
            min_val = x[i];
        }
    }

    return min_val;
}

// ============================================================================
// NORMALIZATION - C ABI Compatible
// Usa float para compatibilidade com CommonTensor.
// ============================================================================

/**
 * RMS Normalization.
 * RMSNorm(x) = (x / RMS) * weight
 * where RMS = sqrt(mean(x^2) + eps)
 *
 * @param data Output: pointer to allocated result array
 * @param x Input array
 * @param weight Scale factor (can be NULL for unit weight)
 * @param size Number of elements
 * @param eps Epsilon for numerical stability
 * @return 0 on success, -1 on failure
 */
EXPORT int cpp_tensor_rmsnorm(float** data, const float* x, const float* weight, size_t size, float eps) {
    if (!data || !x || size == 0) {
        return -1;
    }

    *data = (float*)malloc(size * sizeof(float));
    if (!*data) {
        return -1;
    }

    // Compute RMS (usando double para precisão)
    double sum_sq = 0.0;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum_sq)
    #endif
    for (int i = 0; i < (int)size; i++) {
        sum_sq += (double)x[i] * (double)x[i];
    }

    double rms = std::sqrt(sum_sq / (double)size + (double)eps);
    double inv_rms = 1.0 / rms;

    // Normalize and scale
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < (int)size; i++) {
        float w = (weight && i < size) ? weight[i] : 1.0f;
        (*data)[i] = (float)((double)x[i] * inv_rms * (double)w);
    }

    return 0;
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

/**
 * Get library version.
 */
EXPORT const char* get_cpp_tensor_ops_version() {
    return "1.0.0-C-ABI";
}

/**
 * Get parallel threshold.
 */
EXPORT int get_parallel_threshold() {
    return PARALLEL_THRESHOLD;
}

// ============================================================================
// CTensor Structure for Python Backend Compatibility
// ============================================================================

// Tipo unificado para compatibilidade entre DLLs
// Usando float para compatibilidade com CommonTensor (tensor_common.h)
typedef float tensor_data_t;

typedef struct {
    tensor_data_t* data;  // float* para compatibilidade
    int* shape;
    int ndim;
    int size;
    int device_id;
} CTensor;

/**
 * Create a tensor with given shape.
 * Returns pointer to CTensor structure.
 * NOTA: Renomeado para tensor_ops_create_tensor para evitar conflito com tensor_common.dll
 */
EXPORT CTensor* tensor_ops_create_tensor(int* shape, int ndim, int device_id) {
    if (!shape || ndim <= 0) return nullptr;

    // Calculate total size
    int size = 1;
    for (int i = 0; i < ndim; i++) {
        size *= shape[i];
    }

    // Allocate CTensor structure
    CTensor* tensor = (CTensor*)malloc(sizeof(CTensor));
    if (!tensor) return nullptr;

    // Allocate shape array
    tensor->shape = (int*)malloc(ndim * sizeof(int));
    if (!tensor->shape) {
        free(tensor);
        return nullptr;
    }
    memcpy(tensor->shape, shape, ndim * sizeof(int));

    // Allocate data array (zeros) - usando tensor_data_t para compatibilidade
    tensor->data = (tensor_data_t*)malloc(size * sizeof(tensor_data_t));
    if (!tensor->data) {
        free(tensor->shape);
        free(tensor);
        return nullptr;
    }
    memset(tensor->data, 0, size * sizeof(tensor_data_t));

    tensor->ndim = ndim;
    tensor->size = size;
    tensor->device_id = device_id;

    return tensor;
}

/**
 * Free a tensor.
 * NOTA: Renomeado para tensor_ops_free_tensor para evitar conflito com tensor_common.dll
 */
EXPORT void tensor_ops_free_tensor(CTensor* tensor) {
    if (!tensor) return;
    if (tensor->data) free(tensor->data);
    if (tensor->shape) free(tensor->shape);
    free(tensor);
}

/**
 * Fill tensor with a value.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT void tensor_fill(CTensor* tensor, float value) {
    if (!tensor || !tensor->data) return;

    #ifdef _OPENMP
    #pragma omp parallel for if(tensor->size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < tensor->size; i++) {
        tensor->data[i] = value;
    }
}

/**
 * Get tensor data (copy to buffer).
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_get_data(CTensor* tensor, float* buffer, int size) {
    if (!tensor || !tensor->data || !buffer) return -1;
    int copy_size = (size < tensor->size) ? size : tensor->size;
    memcpy(buffer, tensor->data, copy_size * sizeof(float));
    return copy_size;
}

// ============================================================================
// TENSOR COMMON INTEGRATION - CommonTensor* versions
// ============================================================================

/**
 * Get tensor data as float (for Python compatibility) - CommonTensor version.
 * 
 * @param tensor Pointer to CommonTensor structure (unificado)
 * @param buffer Output buffer (float)
 * @param size Number of elements to copy
 * @return Number of elements copied, or -1 on error
 */
EXPORT int tensor_get_data_float(CommonTensor* tensor, float* buffer, size_t size) {
    if (!tensor || !tensor->data || !buffer) {
        fprintf(stderr, "[tensor_get_data_float] ERROR: NULL tensor or buffer\n");
        return -1;
    }
    
    size_t copy_size = (size < tensor->size) ? size : tensor->size;
    for (size_t i = 0; i < copy_size; i++) {
        buffer[i] = (float)tensor->data[i];
    }
    return (int)copy_size;
}

/**
 * Get tensor size (number of elements) - CommonTensor version.
 * 
 * @param tensor Pointer to CommonTensor structure (unificado)
 * @return Number of elements in tensor (size_t for 64-bit support)
 */
EXPORT size_t get_tensor_size(CommonTensor* tensor) {
    if (!tensor) {
        fprintf(stderr, "[get_tensor_size] ERROR: tensor is NULL\n");
        return 0;
    }
    return tensor->size;
}

/**
 * Set tensor data from float buffer - CommonTensor version.
 *
 * @param tensor Pointer to CommonTensor structure (unificado)
 * @param buffer Input buffer (float)
 * @param size Number of elements to copy
 * @return Number of elements copied, or -1 on error
 */
EXPORT int tensor_set_data_float(CommonTensor* tensor, const float* buffer, size_t size) {
    if (!tensor || !tensor->data || !buffer) {
        fprintf(stderr, "[tensor_set_data_float] ERROR: NULL tensor or buffer\n");
        return -1;
    }

    size_t copy_size = (size < tensor->size) ? size : tensor->size;
    for (size_t i = 0; i < copy_size; i++) {
        tensor->data[i] = buffer[i];  // Ambos são float, cópia direta
    }
    return (int)copy_size;
}

// ============================================================================
// LEGACY CTensor FUNCTIONS - Mantidas para compatibilidade
// ============================================================================

/**
 * Get tensor data as float (for Python compatibility) - CTensor legacy version.
 */
EXPORT int tensor_get_data_float_legacy(CTensor* tensor, float* buffer, int size) {
    if (!tensor || !tensor->data || !buffer) return -1;
    int copy_size = (size < tensor->size) ? size : tensor->size;
    for (int i = 0; i < copy_size; i++) {
        buffer[i] = (float)tensor->data[i];
    }
    return copy_size;
}

// ============================================================================
// LEGACY CTensor FUNCTIONS - Mantidas para compatibilidade (continuação)
// ============================================================================

/**
 * Get tensor size (number of elements).
 *
 * @param tensor Pointer to CTensor structure
 * @return Number of elements in tensor (size_t for 64-bit support)
 */
EXPORT size_t tensor_get_size(CTensor* tensor) {
    if (!tensor) {
        fprintf(stderr, "[ERROR] tensor_get_size: tensor is NULL\n");
        return 0;
    }

    return (size_t)tensor->size;
}

/**
 * Load data into tensor.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_load_data(CTensor* tensor, const float* buffer, int size) {
    if (!tensor || !tensor->data || !buffer) return -1;
    int copy_size = (size < tensor->size) ? size : tensor->size;
    // Copiar float para float (agora compatível)
    memcpy(tensor->data, buffer, copy_size * sizeof(float));
    return copy_size;
}

// ============================================================================
// ADVANCED TENSOR OPERATIONS
// ============================================================================

/**
 * RMSNorm: y = (x / rms(x)) * weight
 * rms(x) = sqrt(mean(x^2) + eps)
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_rms_norm(CTensor* input, CTensor* weight, CTensor* output, float eps) {
    if (!input || !weight || !output || !input->data || !weight->data || !output->data) return -1;
    if (input->size != output->size) return -1;

    int size = input->size;
    tensor_data_t* in = input->data;
    tensor_data_t* w = weight->data;
    tensor_data_t* out = output->data;

    // Calculate RMS (usando double para precisão numérica)
    double sum_sq = 0.0;
    for (int i = 0; i < size; i++) {
        sum_sq += (double)in[i] * (double)in[i];
    }
    double rms = sqrt(sum_sq / size + (double)eps);
    double inv_rms = 1.0 / rms;

    // Apply normalization and weight
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = (tensor_data_t)((double)in[i] * inv_rms * (double)w[i % weight->size]);
    }

    return 0;
}

/**
 * Softmax: y[i] = exp(x[i]) / sum(exp(x))
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_softmax(CTensor* input, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;
    if (input->size != output->size) return -1;

    int size = input->size;
    tensor_data_t* in = input->data;
    tensor_data_t* out = output->data;

    // Find max for numerical stability
    tensor_data_t max_val = in[0];
    for (int i = 1; i < size; i++) {
        if (in[i] > max_val) max_val = in[i];
    }

    // Calculate exp(x - max) and sum (usando double para precisão)
    double sum_exp = 0.0;
    #ifdef _OPENMP
    #pragma omp parallel for reduction(+:sum_exp) if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = (tensor_data_t)std::exp((double)in[i] - (double)max_val);
        sum_exp += (double)out[i];
    }

    // Normalize
    double inv_sum = 1.0 / sum_exp;
    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = (tensor_data_t)((double)out[i] * inv_sum);
    }

    return 0;
}

/**
 * Linear/Fully Connected: y = x * W^T + b
 * For simplicity: y = x * W (no bias, no transpose)
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_linear(CTensor* input, CTensor* weight, CTensor* bias, CTensor* output) {
    if (!input || !weight || !output || !input->data || !weight->data || !output->data) return -1;

    // Simple element-wise multiply for now (full matmul requires shape info)
    int size = (input->size < output->size) ? input->size : output->size;
    tensor_data_t* in = input->data;
    tensor_data_t* w = weight->data;
    tensor_data_t* out = output->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = in[i] * w[i % weight->size];
        if (bias && bias->data) {
            out[i] += bias->data[i % bias->size];
        }
    }

    return 0;
}

/**
 * Permute tensor dimensions (requires shape info - simplified version)
 * For now, just copy data (full permute requires multi-dimensional indexing)
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_permute(CTensor* input, CTensor* output, int* axes, int ndim) {
    if (!input || !output || !input->data || !output->data) return -1;
    if (input->size != output->size) return -1;

    // Simple copy for now (full permute requires shape-aware indexing)
    memcpy(output->data, input->data, input->size * sizeof(tensor_data_t));

    return 0;
}

/**
 * Scatter add: output[index] += src
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_scatter_add(CTensor* input, CTensor* index, CTensor* src, CTensor* output, int dim) {
    if (!input || !index || !src || !output) return -1;
    if (!input->data || !index->data || !src->data || !output->data) return -1;

    // Copy input to output first
    memcpy(output->data, input->data, input->size * sizeof(tensor_data_t));

    // Simple scatter add (dim parameter ignored for now)
    int src_size = (src->size < output->size) ? src->size : output->size;
    for (int i = 0; i < src_size; i++) {
        int idx = (int)index->data[i % index->size];
        if (idx >= 0 && idx < output->size) {
            output->data[idx] += src->data[i];
        }
    }

    return 0;
}

/**
 * Argmax: returns index of maximum value
 * Returns result in output tensor (first element)
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_argmax(CTensor* input, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;

    int size = input->size;
    tensor_data_t* in = input->data;

    int max_idx = 0;
    tensor_data_t max_val = in[0];

    for (int i = 1; i < size; i++) {
        if (in[i] > max_val) {
            max_val = in[i];
            max_idx = i;
        }
    }

    output->data[0] = (tensor_data_t)max_idx;
    return 0;
}

// ============================================================================
// EMBEDDING OPERATIONS
// ============================================================================

/**
 * Efficient embedding lookup without converting to Python.
 *
 * weight: [vocab_size, hidden_size]
 * indices: [batch, seq_len]
 * output: [batch, seq_len, hidden_size]
 *
 * @param weight CTensor pointer to embedding weight matrix
 * @param indices CTensor pointer to token indices
 * @param output CTensor pointer to output tensor
 * @return 0 on success, -1 on error
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_embed(CTensor* weight, CTensor* indices, CTensor* output) {
    // Validate pointers
    if (!weight || !indices || !output) {
        fprintf(stderr, "[tensor_embed] NULL tensor pointer\n");
        return -1;
    }

    if (!weight->data || !indices->data || !output->data) {
        fprintf(stderr, "[tensor_embed] NULL data pointer\n");
        return -1;
    }

    // Validate dimensions
    if (weight->ndim < 2) {
        fprintf(stderr, "[tensor_embed] Weight must be at least 2D, got %dD\n", weight->ndim);
        return -1;
    }

    if (indices->ndim < 1) {
        fprintf(stderr, "[tensor_embed] Indices must be at least 1D, got %dD\n", indices->ndim);
        return -1;
    }

    int vocab_size = weight->shape[0];
    int hidden_size = weight->shape[1];

    // Calculate batch and seq_len from indices shape
    int batch = 1;
    int seq_len = indices->size;

    if (indices->ndim >= 2) {
        batch = indices->shape[0];
        seq_len = indices->shape[1];
    }

    // Validate output size
    int expected_output_size = batch * seq_len * hidden_size;
    if (output->size < expected_output_size) {
        fprintf(stderr, "[tensor_embed] Output tensor too small: expected %d, got %d\n",
                expected_output_size, output->size);
        return -1;
    }

    // Validate indices range
    for (int i = 0; i < batch * seq_len; i++) {
        int idx = (int)indices->data[i];
        if (idx < 0 || idx >= vocab_size) {
            fprintf(stderr, "[tensor_embed] Invalid token index: %d (vocab: %d) at position %d\n",
                    idx, vocab_size, i);
            return -1;
        }
    }

    // Embedding lookup: output[b,s,:] = weight[indices[b,s],:]
    // Using memcpy for efficient block copy
    for (int b = 0; b < batch; b++) {
        for (int s = 0; s < seq_len; s++) {
            int idx = (int)indices->data[b * seq_len + s];
            tensor_data_t* src = &weight->data[idx * hidden_size];
            tensor_data_t* dst = &output->data[(b * seq_len + s) * hidden_size];

            // Use memcpy for efficient block copy
            memcpy(dst, src, hidden_size * sizeof(tensor_data_t));
        }
    }

    return 0;
}

// ============================================================================
// MATRIX OPERATIONS
// ============================================================================

/**
 * Matrix multiplication: C = A * B
 * A: [M, K], B: [K, N], C: [M, N]
 * Uses shape-aware indexing for proper matrix multiplication.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_matmul(CTensor* a, CTensor* b, CTensor* c) {
    if (!a || !b || !c || !a->data || !b->data || !c->data) return -1;
    if (!a->shape || !b->shape || !c->shape) return -1;

    // Get shapes
    int M = (a->ndim >= 2) ? a->shape[a->ndim - 2] : 1;
    int K_a = a->shape[a->ndim - 1];
    int K_b = (b->ndim >= 2) ? b->shape[b->ndim - 2] : 1;
    int N = b->shape[b->ndim - 1];

    // Validate dimensions
    if (K_a != K_b) return -1;  // K dimensions must match

    tensor_data_t* in_a = a->data;
    tensor_data_t* in_b = b->data;
    tensor_data_t* out = c->data;

    // Proper matrix multiplication: C[i,j] = sum_k(A[i,k] * B[k,j])
    // Usando double para precisão na acumulação
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(M * N > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < K_a; k++) {
                sum += (double)in_a[i * K_a + k] * (double)in_b[k * N + j];
            }
            out[i * N + j] = (tensor_data_t)sum;
        }
    }

    return 0;
}

/**
 * Matrix transpose: B = A^T
 * Uses shape-aware indexing for proper transpose.
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_transpose(CTensor* input, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;
    if (!input->shape || !output->shape) return -1;
    if (input->ndim < 2) return -1;  // Need at least 2D for transpose

    int rows = input->shape[input->ndim - 2];
    int cols = input->shape[input->ndim - 1];

    tensor_data_t* in = input->data;
    tensor_data_t* out = output->data;

    // Proper transpose: B[j,i] = A[i,j]
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(rows * cols > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            out[j * rows + i] = in[i * cols + j];
        }
    }

    return 0;
}

/**
 * Tensor addition: C = A + B
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_add(CTensor* a, CTensor* b, CTensor* c) {
    if (!a || !b || !c || !a->data || !b->data || !c->data) return -1;

    int size = (a->size < c->size) ? a->size : c->size;
    tensor_data_t* in_a = a->data;
    tensor_data_t* in_b = b->data;
    tensor_data_t* out = c->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = in_a[i % a->size] + in_b[i % b->size];
    }

    return 0;
}

/**
 * Tensor subtraction: C = A - B
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_subtract(CTensor* a, CTensor* b, CTensor* c) {
    if (!a || !b || !c || !a->data || !b->data || !c->data) return -1;

    int size = (a->size < c->size) ? a->size : c->size;
    tensor_data_t* in_a = a->data;
    tensor_data_t* in_b = b->data;
    tensor_data_t* out = c->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = in_a[i % a->size] - in_b[i % b->size];
    }

    return 0;
}

/**
 * Element-wise multiplication: C = A * B
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_multiply(CTensor* a, CTensor* b, CTensor* c) {
    if (!a || !b || !c || !a->data || !b->data || !c->data) return -1;

    int size = (a->size < c->size) ? a->size : c->size;
    tensor_data_t* in_a = a->data;
    tensor_data_t* in_b = b->data;
    tensor_data_t* out = c->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = in_a[i % a->size] * in_b[i % b->size];
    }

    return 0;
}

/**
 * Scalar multiplication: B = A * scalar
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_scale(CTensor* input, float scalar, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;

    int size = output->size;
    tensor_data_t* in = input->data;
    tensor_data_t* out = output->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = in[i % input->size] * scalar;
    }

    return 0;
}

/**
 * ReLU activation: y = max(0, x)
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_relu(CTensor* input, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;

    int size = output->size;
    tensor_data_t* in = input->data;
    tensor_data_t* out = output->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        out[i] = (in[i % input->size] > 0) ? in[i % input->size] : 0;
    }

    return 0;
}

/**
 * Sigmoid activation: y = 1 / (1 + exp(-x))
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_sigmoid(CTensor* input, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;

    int size = output->size;
    tensor_data_t* in = input->data;
    tensor_data_t* out = output->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        tensor_data_t x = in[i % input->size];
        if (x < MIN_EXP_VALUE) {
            out[i] = 0.0f;
        } else if (x > MAX_EXP_VALUE) {
            out[i] = 1.0f;
        } else {
            out[i] = (tensor_data_t)(1.0 / (1.0 + std::exp(-(double)x)));
        }
    }

    return 0;
}

/**
 * SiLU/Swish activation: y = x * sigmoid(x)
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_silu(CTensor* input, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;

    int size = output->size;
    tensor_data_t* in = input->data;
    tensor_data_t* out = output->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        tensor_data_t x = in[i % input->size];
        tensor_data_t sigmoid;
        if (x < MIN_EXP_VALUE) {
            sigmoid = 0.0f;
        } else if (x > MAX_EXP_VALUE) {
            sigmoid = 1.0f;
        } else {
            sigmoid = (tensor_data_t)(1.0 / (1.0 + std::exp(-(double)x)));
        }
        out[i] = x * sigmoid;
    }

    return 0;
}

/**
 * GELU activation: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 * Usa float para compatibilidade com CommonTensor.
 */
EXPORT int tensor_gelu(CTensor* input, CTensor* output) {
    if (!input || !output || !input->data || !output->data) return -1;

    const double sqrt_2_pi = 0.7978845608028654;
    int size = output->size;
    tensor_data_t* in = input->data;
    tensor_data_t* out = output->data;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < size; i++) {
        double x = (double)in[i % input->size];
        double x3 = x * x * x;
        double tanh_arg = sqrt_2_pi * (x + 0.044715 * x3);
        // Approximate tanh
        double tanh_val = tanh_arg / (1.0 + fabs(tanh_arg));
        out[i] = (tensor_data_t)(0.5 * x * (1.0 + tanh_val));
    }

    return 0;
}

} // extern "C"
