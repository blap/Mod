/**
 * =============================================================================
 * TENSOR.CPP - Implementação das Operações Básicas de Tensor
 * =============================================================================
 *
 * Implementação das funções básicas de criação, destruição e manipulação
 * de tensores para uso nas otimizações de memória.
 *
 * Features:
 * - Criação de tensores em CPU
 * - Liberação de memória de tensores
 * - Cópia de dados entre tensores
 * - Operações utilitárias
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#include "tensor.h"
#include "exports.h"
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <stdint.h>

#ifdef _WIN32
  #include <windows.h>
#else
  #include <unistd.h>
#endif

// ============================================================================
// MEMORY GUARDIAN INTEGRATION
// ============================================================================

// Memory Guardian include (conditional - only if available)
#ifdef _WIN32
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

/* ============================================================================
 * HELPER FUNCTIONS
 * ============================================================================ */

/**
 * Get system page size for alignment.
 */
static size_t get_page_size() {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    return sysconf(_SC_PAGESIZE);
#endif
}

// ============================================================================
// C-Compatible ABI: Wrap all EXPORT functions in extern "C"
// ============================================================================

extern "C" {

/* ============================================================================
 * CORE MEMORY MANAGEMENT
 * ============================================================================ */

/**
 * Create a new tensor with specified shape and device.
 *
 * Allocates memory for a new tensor with the specified dimensions.
 * Memory is allocated on the specified device (CPU only for now).
 *
 * @param shape Array with tensor dimensions [dim0, dim1, ..., dimN-1]
 * @param ndim Number of dimensions (must be > 0)
 * @param device_id Device for allocation: -1=CPU, >=0=CUDA GPU ID
 * @return Pointer to allocated Tensor, or NULL in case of error
 *
 * @note Caller is responsible for calling free_tensor() to free memory
 * @note Shape array is copied internally, can be freed after call
 */
EXPORT Tensor* create_tensor(int* shape, int ndim, int device_id) {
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
    tensor->owns_data = true;  // Tensor é dono dos dados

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

    // Allocate data memory with MEMORY GUARD check
    // Note: For CUDA support, this would need cudaMalloc
    size_t bytes = tensor->size * sizeof(float);

    // MEMORY GUARD: Check if allocation is safe
    if (!is_mem_safe(bytes)) {
        fprintf(stderr, "[Tensor] Memory limit exceeded for create_tensor: %I64u bytes\n", (uint64_t)bytes);
        mem_status();
        std::free(tensor->shape);
        delete tensor;
        return nullptr;
    }

    tensor->data = (float*)mem_malloc(bytes);

    if (!tensor->data) {
        std::free(tensor->shape);
        delete tensor;
        return nullptr;
    }

    // Initialize to zero
    std::memset(tensor->data, 0, bytes);

    return tensor;
}

/**
 * Free tensor and release all associated memory.
 *
 * Frees the memory allocated for the tensor, including data and shape.
 * After call, the pointer should not be used.
 *
 * @param t Tensor to free (can be NULL)
 *
 * @note Call with NULL is safe (no-op)
 * @note After free_tensor(t), pointer t should be considered invalid
 */
EXPORT void free_tensor(Tensor* t) {
    if (!t) {
        return;
    }

    // Free shape array
    if (t->shape) {
        std::free(t->shape);
        t->shape = nullptr;
    }

    // Free data only if tensor owns it
    if (t->owns_data && t->data) {
        std::free(t->data);
        t->data = nullptr;
    }

    // Free tensor structure
    delete t;
}

/* ============================================================================
 * UTILITY OPERATIONS
 * ============================================================================ */

/**
 * Fill tensor with a scalar value.
 *
 * Fills all elements of the tensor with the specified value.
 * O(n) operation where n = tensor.size.
 *
 * @param t Tensor to fill
 * @param value Value to fill
 *
 * @note If t is NULL, function does nothing
 */
EXPORT void tensor_fill(Tensor* t, float value) {
    if (!t || !t->data) {
        return;
    }

    for (int i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
}

/**
 * Load data into tensor from host buffer.
 *
 * Copies data from a host buffer to the tensor.
 * Supports CPU->CPU transfer.
 *
 * @param t Destination tensor
 * @param buffer Source buffer with data
 * @param size Number of elements to copy
 *
 * @note If size > t->size, behavior is undefined
 */
EXPORT void tensor_load_data(Tensor* t, float* buffer, int size) {
    if (!t || !t->data || !buffer || size <= 0) {
        return;
    }

    int copy_size = std::min(size, t->size);
    std::memcpy(t->data, buffer, copy_size * sizeof(float));
}

/**
 * Get data from tensor to host buffer.
 *
 * Copies data from the tensor to a host buffer.
 * Supports CPU->CPU transfer.
 *
 * @param t Source tensor
 * @param buffer Destination buffer for data
 * @param size Number of elements to copy
 *
 * @note If size > t->size, behavior is undefined
 */
EXPORT void tensor_get_data(Tensor* t, float* buffer, int size) {
    if (!t || !t->data || !buffer || size <= 0) {
        return;
    }

    int copy_size = std::min(size, t->size);
    std::memcpy(buffer, t->data, copy_size * sizeof(float));
}

/* ============================================================================
 * TENSOR COPY OPERATIONS
 * ============================================================================ */

/**
 * Copy tensor data from source to destination.
 *
 * @param dst Destination tensor (must be allocated with sufficient size)
 * @param src Source tensor
 *
 * @note Both tensors must have compatible sizes
 */
EXPORT void copy_tensor(Tensor* dst, const Tensor* src) {
    if (!dst || !src || !dst->data || !src->data) {
        return;
    }

    size_t elements = std::min(static_cast<size_t>(dst->size),
                                static_cast<size_t>(src->size));
    std::memcpy(dst->data, src->data, elements * sizeof(float));
}

/**
 * Create a copy of a tensor.
 *
 * @param src Source tensor to copy
 * @return New tensor that is a copy of src, or NULL on error
 *
 * @note Caller is responsible for freeing the returned tensor
 */
EXPORT Tensor* clone_tensor(const Tensor* src) {
    if (!src) {
        return nullptr;
    }

    Tensor* dst = new Tensor();
    if (!dst) {
        return nullptr;
    }

    dst->ndim = src->ndim;
    dst->device_id = src->device_id;
    dst->size = src->size;

    // Copy shape
    for (int i = 0; i < src->ndim; i++) {
        dst->shape[i] = src->shape[i];
    }

    // Allocate and copy data
    size_t bytes = src->size * sizeof(float);
    dst->data = (float*)std::malloc(bytes);

    if (!dst->data) {
        delete dst;
        return nullptr;
    }

    std::memcpy(dst->data, src->data, bytes);

    return dst;
}

/* ============================================================================
 * BASIC MATH OPERATIONS
 * ============================================================================ */

/**
 * Element-wise addition: out = a + b.
 *
 * Adds two tensors element by element.
 * Both tensors must have the same shape.
 *
 * @param a Input tensor A
 * @param b Input tensor B
 * @param out Output tensor (must have same shape as a and b)
 *
 * @note a, b and out must have the same device_id
 * @note out must be allocated before call
 */
EXPORT void tensor_add(Tensor* a, Tensor* b, Tensor* out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        return;
    }

    int size = std::min({a->size, b->size, out->size});

    for (int i = 0; i < size; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }
}

/**
 * Element-wise multiplication: out = a * b.
 *
 * Multiplies two tensors element by element (Hadamard product).
 * Both tensors must have the same shape.
 *
 * @param a Input tensor A
 * @param b Input tensor B
 * @param out Output tensor (must have same shape as a and b)
 *
 * @note a, b and out must have the same device_id
 * @note out must be allocated before call
 */
EXPORT void tensor_mul(Tensor* a, Tensor* b, Tensor* out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        return;
    }

    int size = std::min({a->size, b->size, out->size});

    for (int i = 0; i < size; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }
}

/**
 * Matrix multiplication: out = a @ b.
 *
 * 2D matrix multiplication.
 * - a: [M, K]
 * - b: [K, N]
 * - out: [M, N]
 *
 * @param a Input tensor A [M, K]
 * @param b Input tensor B [K, N]
 * @param out Output tensor [M, N]
 *
 * @note a->shape[1] must equal b->shape[0]
 * @note out must be allocated with shape [a->shape[0], b->shape[1]]
 */
EXPORT void tensor_matmul(Tensor* a, Tensor* b, Tensor* out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        return;
    }

    if (a->ndim != 2 || b->ndim != 2 || out->ndim != 2) {
        return;
    }

    int M = a->shape[0];
    int K_a = a->shape[1];
    int K_b = b->shape[0];
    int N = b->shape[1];

    if (K_a != K_b) {
        return;
    }

    // Initialize output to zero
    for (int i = 0; i < out->size; i++) {
        out->data[i] = 0.0f;
    }

    // Matrix multiplication: out[i,j] = sum_k(a[i,k] * b[k,j])
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K_a; k++) {
                sum += a->data[i * K_a + k] * b->data[k * N + j];
            }
            out->data[i * N + j] = sum;
        }
    }
}

/* ============================================================================
 * ACTIVATION FUNCTIONS
 * ============================================================================ */

/**
 * Softmax activation: out = softmax(input).
 *
 * Applies softmax function along the last dimension.
 * softmax(x)_i = exp(x_i) / sum_j(exp(x_j))
 *
 * @param input Input tensor
 * @param out Output tensor (same shape as input)
 *
 * @note For numerical stability, uses max-subtraction
 */
EXPORT void tensor_softmax(Tensor* input, Tensor* out) {
    if (!input || !out || !input->data || !out->data) {
        return;
    }

    int size = std::min(input->size, out->size);

    // Find max for numerical stability
    float max_val = input->data[0];
    for (int i = 1; i < size; i++) {
        if (input->data[i] > max_val) {
            max_val = input->data[i];
        }
    }

    // Compute exp(x - max) and sum
    float sum_exp = 0.0f;
    for (int i = 0; i < size; i++) {
        float exp_val = std::exp(input->data[i] - max_val);
        out->data[i] = exp_val;
        sum_exp += exp_val;
    }

    // Normalize
    if (sum_exp > 0.0f) {
        for (int i = 0; i < size; i++) {
            out->data[i] /= sum_exp;
        }
    }
}

/**
 * SiLU (Swish) activation: out = x * sigmoid(x).
 *
 * SiLU (Sigmoid Linear Unit) activation function.
 * Also known as Swish.
 *
 * @param input Input tensor
 * @param out Output tensor (same shape as input)
 */
EXPORT void tensor_silu(Tensor* input, Tensor* out) {
    if (!input || !out || !input->data || !out->data) {
        return;
    }

    int size = std::min(input->size, out->size);

    for (int i = 0; i < size; i++) {
        float x = input->data[i];
        // Clamp to prevent overflow
        if (x < -500.0f) x = -500.0f;
        if (x > 500.0f) x = 500.0f;

        float sigmoid = 1.0f / (1.0f + std::exp(-x));
        out->data[i] = input->data[i] * sigmoid;
    }
}

/**
 * GELU activation: out = GELU(input).
 *
 * Gaussian Error Linear Unit activation.
 * Approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * @param input Input tensor
 * @param out Output tensor (same shape as input)
 */
EXPORT void tensor_gelu(Tensor* input, Tensor* out) {
    if (!input || !out || !input->data || !out->data) {
        return;
    }

    const float sqrt_2_pi = 0.7978845608028654f;
    int size = std::min(input->size, out->size);

    for (int i = 0; i < size; i++) {
        float x = input->data[i];
        float x_cubed = x * x * x;
        float tanh_arg = sqrt_2_pi * (x + 0.044715f * x_cubed);

        // Clamp tanh argument to prevent overflow
        if (tanh_arg < -500.0f) tanh_arg = -500.0f;
        if (tanh_arg > 500.0f) tanh_arg = 500.0f;

        out->data[i] = 0.5f * x * (1.0f + std::tanh(tanh_arg));
    }
}

/**
 * RMS Normalization: out = rms_norm(input, weight).
 *
 * Root Mean Square Layer Normalization.
 *
 * rms_norm(x) = (x / rms(x)) * weight
 * where rms(x) = sqrt(mean(x^2) + eps)
 *
 * @param input Input tensor
 * @param weight Weight tensor [hidden_dim]
 * @param out Output tensor (same shape as input)
 * @param eps Epsilon for numerical stability (e.g., 1e-6)
 *
 * @note weight must have dimension equal to last dimension of input
 */
EXPORT void tensor_rms_norm(Tensor* input, Tensor* weight, Tensor* out, float eps) {
    if (!input || !out || !input->data || !out->data) {
        return;
    }

    int size = std::min(input->size, out->size);

    // Compute mean of squares (RMS)
    float mean_sq = 0.0f;
    for (int i = 0; i < size; i++) {
        float x = input->data[i];
        mean_sq += x * x;
    }
    mean_sq /= static_cast<float>(size);

    // Compute reciprocal RMS
    float inv_rms = 1.0f / std::sqrt(mean_sq + eps);

    // Normalize and apply weight
    for (int i = 0; i < size; i++) {
        float normalized = input->data[i] * inv_rms;
        if (weight && weight->data) {
            normalized *= weight->data[i % weight->size];
        }
        out->data[i] = normalized;
    }
}

/* ============================================================================
 * UTILITY FUNCTIONS
 * ============================================================================ */

/**
 * Get tensor element count.
 *
 * @param t Tensor
 * @return Number of elements in tensor (size_t for 64-bit support)
 */
EXPORT size_t tensor_get_size(const Tensor* t) {
    if (!t) {
        return 0;
    }
    return static_cast<size_t>(t->size);
}

/**
 * Get tensor number of dimensions.
 *
 * @param t Tensor
 * @return Number of dimensions (rank)
 */
EXPORT int tensor_get_ndim(const Tensor* t) {
    if (!t) {
        return 0;
    }
    return t->ndim;
}

/**
 * Get tensor shape dimension.
 *
 * @param t Tensor
 * @param dim Dimension index
 * @return Size of specified dimension, or 0 on error
 */
EXPORT int tensor_get_dim(const Tensor* t, int dim) {
    if (!t || dim < 0 || dim >= t->ndim) {
        return 0;
    }
    return t->shape[dim];
}

/**
 * Get tensor device ID.
 *
 * @param t Tensor
 * @return Device ID (-1=CPU, >=0=CUDA GPU ID)
 */
EXPORT int tensor_get_device(const Tensor* t) {
    if (!t) {
        return -1;
    }
    return t->device_id;
}

} // extern "C"
