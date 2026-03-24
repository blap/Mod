/**
 * =============================================================================
 * TENSOR OPERATIONS - C++ IMPLEMENTATION
 * =============================================================================
 *
 * Modern C++ implementation of tensor operations with:
 * - RAII memory management
 * - Exception safety
 * - OpenMP parallelization
 * - Type safety with templates
 *
 * This is a C++ conversion of the original C tensor_ops.c
 */

#ifndef TENSOR_OPS_CPP_H
#define TENSOR_OPS_CPP_H

#include <vector>
#include <memory>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <string>
#include <functional>

#ifdef _OPENMP
    #include <omp.h>
#endif

#ifdef _WIN32
    #define EXPORT_CPP __declspec(dllexport)
#else
    #define EXPORT_CPP __attribute__((visibility("default")))
#endif

namespace inference_pio {

// ============================================================================
// Configurestion
// ============================================================================

constexpr size_t DEFAULT_POOL_SIZE = 1024 * 1024 * 1024;  // 1GB default pool
constexpr size_t ALIGNMENT = 64;  // Cache line alignment for AVX512
constexpr float EPSILON = 1e-6f;

// ============================================================================
// Tensor Class - Modern C++ Wrapper
// ============================================================================

/**
 * Tensor class with automatic memory management.
 * 
 * Features:
 * - RAII memory management
 * - Copy/move semantics
 * - Shape tracking
 * - Device ID for GPU offloading
 */
class EXPORT_CPP Tensor {
public:
    /**
     * Construct a tensor with given shape.
     * 
     * @param shape Tensor dimensions
     * @param device_id Device ID (-1 for CPU, >=0 for GPU)
     */
    explicit Tensor(const std::vector<int>& shape, int device_id = -1)
        : shape_(shape), device_id_(device_id) {
        size_ = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
        allocate_memory();
    }

    /**
     * Construct a tensor from raw data.
     * 
     * @param shape Tensor dimensions
     * @param data Initial data
     * @param device_id Device ID
     */
    Tensor(const std::vector<int>& shape, const float* data, int device_id = -1)
        : shape_(shape), device_id_(device_id) {
        size_ = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
        allocate_memory();
        std::memcpy(data_.get(), data, size_ * sizeof(float));
    }

    // Copy constructor
    Tensor(const Tensor& other)
        : shape_(other.shape_), size_(other.size_), device_id_(other.device_id_) {
        allocate_memory();
        std::memcpy(data_.get(), other.data_.get(), size_ * sizeof(float));
    }

    // Copy assignment
    Tensor& operator=(const Tensor& other) {
        if (this != &other) {
            shape_ = other.shape_;
            size_ = other.size_;
            device_id_ = other.device_id_;
            allocate_memory();
            std::memcpy(data_.get(), other.data_.get(), size_ * sizeof(float));
        }
        return *this;
    }

    // Move constructor
    Tensor(Tensor&& other) noexcept
        : shape_(std::move(other.shape_)), 
          data_(std::move(other.data_)),
          size_(other.size_),
          device_id_(other.device_id_) {
        other.size_ = 0;
    }

    // Move assignment
    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            shape_ = std::move(other.shape_);
            data_ = std::move(other.data_);
            size_ = other.size_;
            device_id_ = other.device_id_;
            other.size_ = 0;
        }
        return *this;
    }

    ~Tensor() = default;

    // Accessors
    float* data() noexcept { return data_.get(); }
    const float* data() const noexcept { return data_.get(); }
    std::vector<int>& shape() noexcept { return shape_; }
    const std::vector<int>& shape() const noexcept { return shape_; }
    int size() const noexcept { return size_; }
    int ndim() const noexcept { return static_cast<int>(shape_.size()); }
    int device_id() const noexcept { return device_id_; }

    // Element access
    float& operator[](size_t idx) { return data_[idx]; }
    float operator[](size_t idx) const { return data_[idx]; }

    // Get stride for dimension
    std::vector<int> strides() const {
        std::vector<int> strides(shape_.size());
        if (shape_.empty()) return strides;
        
        strides[shape_.size() - 1] = 1;
        for (int i = static_cast<int>(shape_.size()) - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * shape_[i + 1];
        }
        return strides;
    }

private:
    void allocate_memory() {
        if (size_ == 0) return;
        
        // Allocate aligned memory
        size_t bytes = size_ * sizeof(float);
        size_t aligned_bytes = ((bytes + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT;
        
        #ifdef _WIN32
            void* ptr = _aligned_malloc(aligned_bytes, ALIGNMENT);
        #else
            void* ptr = nullptr;
            if (posix_memalign(&ptr, ALIGNMENT, aligned_bytes) != 0) {
                throw std::bad_alloc();
            }
        #endif
        
        if (!ptr) {
            throw std::bad_alloc();
        }
        
        std::memset(ptr, 0, aligned_bytes);
        data_.reset(static_cast<float*>(ptr), [aligned_bytes](float* p) {
            #ifdef _WIN32
                _aligned_free(p);
            #else
                free(p);
            #endif
        });
    }

    std::vector<int> shape_;
    std::unique_ptr<float, std::function<void(float*)>> data_{nullptr, nullptr};
    int size_ = 0;
    int device_id_ = -1;
};

// ============================================================================
// Memory Pool - Arena Allocation
// ============================================================================

/**
 * Memory pool for efficient tensor allocation.
 * Uses arena allocation to reduce fragmentation.
 */
class EXPORT_CPP MemoryPool {
public:
    static MemoryPool& instance() {
        static MemoryPool pool;
        return pool;
    }

    void initialize(size_t size_bytes = DEFAULT_POOL_SIZE) {
        if (pool_) return;  // Already initialized
        
        #ifdef _WIN32
            pool_ = static_cast<float*>(_aligned_malloc(size_bytes, ALIGNMENT));
        #else
            void* ptr = nullptr;
            if (posix_memalign(&ptr, ALIGNMENT, size_bytes) == 0) {
                pool_ = static_cast<float*>(ptr);
            }
        #endif
        
        if (pool_) {
            pool_size_ = size_bytes;
            pool_offset_ = 0;
        }
    }

    void* allocate(size_t bytes) {
        if (!pool_) return nullptr;
        
        // Align to 64 bytes
        size_t alignment_padding = (ALIGNMENT - (pool_offset_ % ALIGNMENT)) % ALIGNMENT;
        
        if (pool_offset_ + bytes + alignment_padding > pool_size_) {
            return nullptr;  // Pool exhausted
        }
        
        pool_offset_ += alignment_padding;
        void* ptr = static_cast<char*>(pool_) + pool_offset_;
        pool_offset_ += bytes;
        return ptr;
    }

    void reset() {
        pool_offset_ = 0;
    }

    void shutdown() {
        if (pool_) {
            #ifdef _WIN32
                _aligned_free(pool_);
            #else
                free(pool_);
            #endif
            pool_ = nullptr;
            pool_size_ = 0;
            pool_offset_ = 0;
        }
    }

private:
    MemoryPool() = default;
    ~MemoryPool() { shutdown(); }
    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    float* pool_ = nullptr;
    size_t pool_size_ = 0;
    size_t pool_offset_ = 0;
};

// ============================================================================
// Element-wise Operations
// ============================================================================

/**
 * Create a tensor filled with zeros
 */
EXPORT_CPP float* tensor_zeros(size_t size) {
    float* data = new (std::nothrow) float[size]();
    if (!data) {
        throw std::bad_alloc();
    }
    return data;
}

/**
 * Fill tensor with a constant value.
 */
EXPORT_CPP void tensor_fill(Tensor& t, float value) {
    #ifdef _OPENMP
    #pragma omp parallel for if(t.size() > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < t.size(); ++i) {
        t[i] = value;
    }
}

/**
 * Element-wise addition: out = a + b
 */
EXPORT_CPP void tensor_add(const Tensor& a, const Tensor& b, Tensor& out) {
    if (a.size() != b.size() || a.size() != out.size()) {
        throw std::invalid_argument("Tensor size mismatch in add operation");
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(out.size() > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < out.size(); ++i) {
        out[i] = a[i] + b[i];
    }
}

/**
 * Element-wise multiplication: out = a * b
 */
EXPORT_CPP void tensor_mul(const Tensor& a, const Tensor& b, Tensor& out) {
    if (a.size() != b.size() || a.size() != out.size()) {
        throw std::invalid_argument("Tensor size mismatch in mul operation");
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(out.size() > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < out.size(); ++i) {
        out[i] = a[i] * b[i];
    }
}

/**
 * Scale operation: out = a * scale
 */
EXPORT_CPP void tensor_scale(const Tensor& a, float scale, Tensor& out) {
    if (a.size() != out.size()) {
        throw std::invalid_argument("Tensor size mismatch in scale operation");
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(out.size() > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < out.size(); ++i) {
        out[i] = a[i] * scale;
    }
}

// ============================================================================
// Matrix Operations
// ============================================================================

/**
 * Matrix multiplication: C = A @ B
 * A: [M, K], B: [K, N], C: [M, N]
 */
EXPORT_CPP void tensor_matmul(const Tensor& a, const Tensor& b, Tensor& out) {
    if (a.ndim() < 2 || b.ndim() < 2) {
        throw std::invalid_argument("Tensors must be at least 2D for matmul");
    }

    int m = a.shape()[a.ndim() - 2];
    int k = a.shape()[a.ndim() - 1];
    int n = b.shape()[b.ndim() - 1];
    int batch_size = out.size() / (m * n);

    if (k != b.shape()[b.ndim() - 2]) {
        throw std::invalid_argument("Inner dimensions must match for matmul");
    }

    for (int batch = 0; batch < batch_size; ++batch) {
        const float* A = a.data() + batch * m * k;
        const float* B = b.data() + batch * k * n;
        float* C = out.data() + batch * m * n;

        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float sum = 0.0f;
                for (int p = 0; p < k; ++p) {
                    sum += A[i * k + p] * B[p * n + j];
                }
                C[i * n + j] = sum;
            }
        }
    }
}

/**
 * Matrix multiplication with transposed B: C = A @ B^T
 */
EXPORT_CPP void tensor_matmul_transposed(const Tensor& a, const Tensor& b, Tensor& out) {
    if (a.ndim() < 2 || b.ndim() < 2) {
        throw std::invalid_argument("Tensors must be at least 2D for matmul_transposed");
    }

    int m = a.shape()[a.ndim() - 2];
    int k = a.shape()[a.ndim() - 1];
    int n = b.shape()[b.ndim() - 2];
    int batch_size = out.size() / (m * n);

    for (int batch = 0; batch < batch_size; ++batch) {
        const float* A = a.data() + batch * m * k;
        const float* B = b.data() + batch * n * k;
        float* C = out.data() + batch * m * n;

        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float sum = 0.0f;
                for (int p = 0; p < k; ++p) {
                    sum += A[i * k + p] * B[j * k + p];
                }
                C[i * n + j] = sum;
            }
        }
    }
}

/**
 * Linear layer: out = input @ weight^T + bias
 */
EXPORT_CPP void tensor_linear(const Tensor& input, const Tensor& weight, 
                               const Tensor* bias, Tensor& out) {
    tensor_matmul_transposed(input, weight, out);
    
    if (bias) {
        int last_dim = out.shape()[out.ndim() - 1];
        int batch = out.size() / last_dim;
        
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for (int i = 0; i < batch; ++i) {
            for (int j = 0; j < last_dim; ++j) {
                out[i * last_dim + j] += (*bias)[j];
            }
        }
    }
}

// ============================================================================
// Activation Functions
// ============================================================================

/**
 * SiLU (Swish) activation: out = x * sigmoid(x)
 */
EXPORT_CPP void tensor_silu(const Tensor& input, Tensor& out) {
    if (input.size() != out.size()) {
        throw std::invalid_argument("Tensor size mismatch in silu operation");
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(out.size() > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < out.size(); ++i) {
        float x = input[i];
        out[i] = x / (1.0f + std::exp(-x));
    }
}

/**
 * GELU activation: out = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */
EXPORT_CPP void tensor_gelu(const Tensor& input, Tensor& out) {
    if (input.size() != out.size()) {
        throw std::invalid_argument("Tensor size mismatch in gelu operation");
    }

    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;

    #ifdef _OPENMP
    #pragma omp parallel for if(out.size() > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < out.size(); ++i) {
        float x = input[i];
        float x3 = x * x * x;
        out[i] = x * 0.5f * (1.0f + std::tanh(SQRT_2_OVER_PI * (x + 0.044715f * x3)));
    }
}

/**
 * Softmax along last dimension
 */
EXPORT_CPP void tensor_softmax(const Tensor& input, Tensor& out) {
    int last_dim = input.shape()[input.ndim() - 1];
    int batch = input.size() / last_dim;

    for (int i = 0; i < batch; ++i) {
        const float* in_ptr = input.data() + i * last_dim;
        float* out_ptr = out.data() + i * last_dim;

        // Find max for numerical stability
        float max_val = -1e9f;
        for (int j = 0; j < last_dim; ++j) {
            if (in_ptr[j] > max_val) max_val = in_ptr[j];
        }

        // Compute exp and sum
        float sum = 0.0f;
        for (int j = 0; j < last_dim; ++j) {
            out_ptr[j] = std::exp(in_ptr[j] - max_val);
            sum += out_ptr[j];
        }

        // Normalize
        float inv_sum = 1.0f / (sum + EPSILON);
        for (int j = 0; j < last_dim; ++j) {
            out_ptr[j] *= inv_sum;
        }
    }
}

// ============================================================================
// Normalization
// ============================================================================

/**
 * RMSNorm: out = (x / RMS(x)) * weight
 * where RMS(x) = sqrt(mean(x^2) + eps)
 */
EXPORT_CPP void tensor_rms_norm(const Tensor& input, const Tensor& weight, 
                                 Tensor& out, float eps) {
    int last_dim = input.shape()[input.ndim() - 1];
    int batch = input.size() / last_dim;

    for (int i = 0; i < batch; ++i) {
        const float* in_ptr = input.data() + i * last_dim;
        float* out_ptr = out.data() + i * last_dim;

        // Compute sum of squares
        float sum_sq = 0.0f;
        for (int j = 0; j < last_dim; ++j) {
            sum_sq += in_ptr[j] * in_ptr[j];
        }

        // Compute scale
        float scale = 1.0f / std::sqrt(sum_sq / last_dim + eps);

        // Apply normalization
        for (int j = 0; j < last_dim; ++j) {
            out_ptr[j] = in_ptr[j] * scale * weight[j];
        }
    }
}

// ============================================================================
// RoPE (Rotary Position Embedding)
// ============================================================================

/**
 * Apply RoPE to query and key tensors.
 */
EXPORT_CPP void tensor_rope(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin,
                            Tensor& out_q, Tensor& out_k) {
    if (!q.data() || !k.data() || !cos.data() || !sin.data() || 
        !out_q.data() || !out_k.data()) {
        throw std::invalid_argument("Null tensor data in rope operation");
    }

    if (q.ndim() != 4 || k.ndim() != 4) {
        throw std::invalid_argument("RoPE requires 4D tensors [batch, seq, heads, head_dim]");
    }

    int head_dim = q.shape()[3];
    int heads = q.shape()[2];
    int seq_len = q.shape()[1];
    int batch = q.shape()[0];
    int half_dim = head_dim / 2;

    if (head_dim % 2 != 0) {
        throw std::invalid_argument("head_dim must be even for RoPE");
    }

    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < heads; ++h) {
                int offset = ((b * seq_len + s) * heads + h) * head_dim;
                int cos_offset = s * half_dim;

                for (int i = 0; i < half_dim; ++i) {
                    float q_r = q[offset + i];
                    float q_i = q[offset + i + half_dim];
                    float k_r = k[offset + i];
                    float k_i = k[offset + i + half_dim];
                    float cs = cos[cos_offset + i];
                    float sn = sin[cos_offset + i];

                    out_q[offset + i] = q_r * cs - q_i * sn;
                    out_q[offset + i + half_dim] = q_r * sn + q_i * cs;
                    out_k[offset + i] = k_r * cs - k_i * sn;
                    out_k[offset + i + half_dim] = k_r * sn + k_i * cs;
                }
            }
        }
    }
}

// ============================================================================
// Attention Operations
// ============================================================================

/**
 * Scaled dot-product attention.
 */
EXPORT_CPP void tensor_scaled_dot_product_attention(
    const Tensor& q, const Tensor& k, const Tensor& v, 
    Tensor& out, float scale) {
    
    int batch = q.shape()[0];
    int heads = q.shape()[1];
    int seq = q.shape()[2];
    int head_dim = q.shape()[3];

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            // Allocate scores
            std::vector<float> scores(seq * seq);

            // Compute attention scores
            for (int i = 0; i < seq; ++i) {
                const float* q_vec = q.data() + (((b * heads + h) * seq + i) * head_dim);
                for (int j = 0; j < seq; ++j) {
                    const float* k_vec = k.data() + (((b * heads + h) * seq + j) * head_dim);
                    float sum = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        sum += q_vec[d] * k_vec[d];
                    }
                    scores[i * seq + j] = sum * scale;
                }
            }

            // Softmax
            for (int i = 0; i < seq; ++i) {
                float max_val = -1e9f;
                for (int j = 0; j < seq; ++j) {
                    if (scores[i * seq + j] > max_val) max_val = scores[i * seq + j];
                }
                float sum = 0.0f;
                for (int j = 0; j < seq; ++j) {
                    scores[i * seq + j] = std::exp(scores[i * seq + j] - max_val);
                    sum += scores[i * seq + j];
                }
                float inv_sum = 1.0f / (sum + EPSILON);
                for (int j = 0; j < seq; ++j) {
                    scores[i * seq + j] *= inv_sum;
                }
            }

            // Apply attention to values
            for (int i = 0; i < seq; ++i) {
                float* out_vec = out.data() + (((b * heads + h) * seq + i) * head_dim);
                std::fill(out_vec, out_vec + head_dim, 0.0f);
                for (int j = 0; j < seq; ++j) {
                    float score = scores[i * seq + j];
                    const float* v_vec = v.data() + (((b * heads + h) * seq + j) * head_dim);
                    for (int d = 0; d < head_dim; ++d) {
                        out_vec[d] += score * v_vec[d];
                    }
                }
            }
        }
    }
}

// ============================================================================
// SwiGLU Operations
// ============================================================================

/**
 * SwiGLU: out = SiLU(gate) * up
 */
EXPORT_CPP void tensor_swiglu(const Tensor& gate, const Tensor& up, Tensor& out) {
    if (gate.size() != up.size() || gate.size() != out.size()) {
        throw std::invalid_argument("Tensor size mismatch in swiglu operation");
    }

    #ifdef _OPENMP
    #pragma omp parallel for if(out.size() > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < out.size(); ++i) {
        float g = gate[i];
        float u = up[i];
        float silu_g = g / (1.0f + std::exp(-g));
        out[i] = silu_g * u;
    }
}

/**
 * Fused gate-up SwiGLU: gate_up contains [gate, up] concatenated
 */
EXPORT_CPP void tensor_fused_gate_up_swiglu(const Tensor& gate_up, Tensor& out) {
    int hidden = out.shape()[out.ndim() - 1];
    int rows = out.size() / hidden;

    for (int i = 0; i < rows; ++i) {
        const float* in_ptr = gate_up.data() + i * hidden * 2;
        float* out_ptr = out.data() + i * hidden;
        
        for (int j = 0; j < hidden; ++j) {
            float g = in_ptr[j];
            float u = in_ptr[j + hidden];
            float silu_g = g / (1.0f + std::exp(-g));
            out_ptr[j] = silu_g * u;
        }
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Load data into tensor
 */
EXPORT_CPP void tensor_load_data(Tensor& t, const float* buffer, int size) {
    if (size > t.size()) {
        throw std::invalid_argument("Buffer size exceeds tensor size");
    }
    std::memcpy(t.data(), buffer, size * sizeof(float));
}

/**
 * Get data from tensor
 */
EXPORT_CPP void tensor_get_data(const Tensor& t, float* buffer, int size) {
    if (size > t.size()) {
        throw std::invalid_argument("Buffer size exceeds tensor size");
    }
    std::memcpy(buffer, t.data(), size * sizeof(float));
}

/**
 * Reshape tensor (copy data)
 */
EXPORT_CPP void tensor_reshape(const Tensor& input, Tensor& out) {
    std::memcpy(out.data(), input.data(), input.size() * sizeof(float));
}

// ============================================================================
// Configurestion
// ============================================================================

constexpr int PARALLEL_THRESHOLD = 4096;

}  // namespace inference_pio

#endif  // TENSOR_OPS_CPP_H
