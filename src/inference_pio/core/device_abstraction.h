/**
 * =============================================================================
 * DEVICE ABSTRACTION LAYER
 * =============================================================================
 *
 * Unified abstraction layer for CPU, CUDA, and OpenCL devices.
 * Provides a common interface for memory management and device operations
 * across different hardware backends.
 *
 * Supported Backends:
 * - CPU (with OpenMP parallelization)
 * - CUDA (NVIDIA GPUs)
 * - OpenCL (Intel/AMD GPUs)
 */

#ifndef DEVICE_ABSTRACTION_H
#define DEVICE_ABSTRACTION_H

#include <vector>
#include <memory>
#include <string>
#include <cstdint>
#include <stdexcept>
#include <functional>

#ifdef _WIN32
    #define DEVICE_EXPORT __declspec(dllexport)
#else
    #define DEVICE_EXPORT __attribute__((visibility("default")))
#endif

// Forward declarations for CUDA
#ifdef HAS_CUDA
    #include <cuda_runtime.h>
#endif

// Forward declarations for OpenCL
#ifdef HAS_OPENCL
    #ifdef _WIN32
        #include <CL/cl.h>
    #else
        #include <CL/cl.h>
    #endif
#endif

namespace inference_pio {

// ============================================================================
// Device Types
// ============================================================================

/**
 * Enumeration of supported device types.
 */
enum class DeviceType {
    CPU,            // CPU with OpenMP
    CUDA,           // NVIDIA GPU via CUDA
    OPENCL_INTEL,   // Intel GPU via OpenCL
    OPENCL_AMD,     // AMD GPU via OpenCL
    OPENCL_GENERIC  // Generic OpenCL device
};

/**
 * Convert DeviceType to string.
 */
inline std::string device_type_to_string(DeviceType type) {
    switch (type) {
        case DeviceType::CPU: return "CPU";
        case DeviceType::CUDA: return "CUDA";
        case DeviceType::OPENCL_INTEL: return "OpenCL (Intel)";
        case DeviceType::OPENCL_AMD: return "OpenCL (AMD)";
        case DeviceType::OPENCL_GENERIC: return "OpenCL (Generic)";
        default: return "Unknown";
    }
}

// ============================================================================
// Buffer Abstraction
// ============================================================================

/**
 * Abstract base class for device memory buffers.
 * 
 * Provides a unified interface for memory allocation and access
 * across CPU, CUDA, and OpenCL backends.
 */
class DEVICE_EXPORT Buffer {
public:
    virtual ~Buffer() = default;
    
    /**
     * Get raw pointer to data.
     * Returns nullptr for device-only buffers (CUDA/OpenCL).
     */
    virtual void* data() = 0;
    virtual const void* data() const = 0;
    
    /**
     * Get buffer size in bytes.
     */
    virtual size_t size() const = 0;
    
    /**
     * Get number of elements (size / element_size).
     */
    virtual size_t num_elements() const = 0;
    
    /**
     * Get device type.
     */
    virtual DeviceType device_type() const = 0;
    
    /**
     * Copy data from host to this buffer.
     */
    virtual void copy_from_host(const void* host_data, size_t bytes) = 0;
    
    /**
     * Copy data from this buffer to host.
     */
    virtual void copy_to_host(void* host_data, size_t bytes) = 0;
    
    /**
     * Copy data from another buffer (can be cross-device).
     */
    virtual void copy_from_buffer(const Buffer& other, size_t bytes) = 0;
    
    /**
     * Fill buffer with a value (for float buffers).
     */
    virtual void fill(float value) = 0;
    
    /**
     * Set buffer to zero.
     */
    virtual void zero() = 0;
    
    /**
     * Synchronize with host (block until operations complete).
     */
    virtual void synchronize() = 0;
};

// ============================================================================
// CPU Buffer Implementation
// ============================================================================

/**
 * CPU memory buffer using std::vector.
 */
class DEVICE_EXPORT CPUBuffer : public Buffer {
public:
    /**
     * Create a CPU buffer with given size.
     * 
     * @param num_elements Number of float elements
     */
    explicit CPUBuffer(size_t num_elements)
        : data_(num_elements), element_size_(sizeof(float)) {}
    
    /**
     * Create a CPU buffer with given size and element type.
     */
    CPUBuffer(size_t num_elements, size_t element_size)
        : byte_data_(num_elements * element_size), 
          element_size_(element_size) {}
    
    void* data() override { return data_.empty() ? byte_data_.data() : data_.data(); }
    const void* data() const override { 
        return data_.empty() ? byte_data_.data() : data_.data(); 
    }
    
    size_t size() const override { 
        return data_.empty() ? byte_data_.size() : data_.size() * sizeof(float); 
    }
    
    size_t num_elements() const override {
        return data_.empty() ? byte_data_.size() / element_size_ : data_.size();
    }
    
    DeviceType device_type() const override { return DeviceType::CPU; }
    
    void copy_from_host(const void* host_data, size_t bytes) override {
        if (data_.empty()) {
            std::memcpy(byte_data_.data(), host_data, std::min(bytes, byte_data_.size()));
        } else {
            std::memcpy(data_.data(), host_data, std::min(bytes, data_.size() * sizeof(float)));
        }
    }
    
    void copy_to_host(void* host_data, size_t bytes) override {
        if (data_.empty()) {
            std::memcpy(host_data, byte_data_.data(), std::min(bytes, byte_data_.size()));
        } else {
            std::memcpy(host_data, data_.data(), std::min(bytes, data_.size() * sizeof(float)));
        }
    }
    
    void copy_from_buffer(const Buffer& other, size_t bytes) override {
        copy_from_host(other.data(), bytes);
    }
    
    void fill(float value) override {
        if (!data_.empty()) {
            std::fill(data_.begin(), data_.end(), value);
        }
    }
    
    void zero() override {
        if (!data_.empty()) {
            std::fill(data_.begin(), data_.end(), 0.0f);
        } else {
            std::fill(byte_data_.begin(), byte_data_.end(), 0);
        }
    }
    
    void synchronize() override {
        // CPU buffers are always synchronized
    }
    
    // Direct access to underlying vector
    std::vector<float>& vector() { return data_; }
    const std::vector<float>& vector() const { return data_; }

private:
    std::vector<float> data_;
    std::vector<uint8_t> byte_data_;
    size_t element_size_;
};

// ============================================================================
// CUDA Buffer Implementation
// ============================================================================

#ifdef HAS_CUDA

/**
 * CUDA device memory buffer.
 */
class DEVICE_EXPORT CUDABuffer : public Buffer {
public:
    /**
     * Create a CUDA buffer with given size.
     * 
     * @param num_elements Number of float elements
     * @param device_id CUDA device ID (default: 0)
     */
    explicit CUDABuffer(size_t num_elements, int device_id = 0)
        : num_elements_(num_elements), device_id_(device_id) {
        cudaSetDevice(device_id_);
        cudaErrorr_t err = cudaMalloc(&device_ptr_, num_elements_ * sizeof(float));
        if (err != cudaSuccess || !device_ptr_) {
            throw std::runtime_errorr("CUDA malloc failed: " + std::string(cudaGetErrorrString(err)));
        }
    }
    
    ~CUDABuffer() override {
        if (device_ptr_) {
            cudaSetDevice(device_id_);
            cudaFree(device_ptr_);
        }
    }
    
    // Non-copyable
    CUDABuffer(const CUDABuffer&) = delete;
    CUDABuffer& operator=(const CUDABuffer&) = delete;
    
    // Movable
    CUDABuffer(CUDABuffer&& other) noexcept
        : device_ptr_(other.device_ptr_),
          num_elements_(other.num_elements_),
          device_id_(other.device_id_) {
        other.device_ptr_ = nullptr;
    }
    
    void* data() override { return device_ptr_; }
    const void* data() const override { return device_ptr_; }
    
    size_t size() const override { return num_elements_ * sizeof(float); }
    size_t num_elements() const override { return num_elements_; }
    DeviceType device_type() const override { return DeviceType::CUDA; }
    
    void copy_from_host(const void* host_data, size_t bytes) override {
        cudaSetDevice(device_id_);
        cudaMemcpy(device_ptr_, host_data, bytes, cudaMemcpyHostToDevice);
    }
    
    void copy_to_host(void* host_data, size_t bytes) override {
        cudaSetDevice(device_id_);
        cudaMemcpy(host_data, device_ptr_, bytes, cudaMemcpyDeviceToHost);
    }
    
    void copy_from_buffer(const Buffer& other, size_t bytes) override {
        cudaSetDevice(device_id_);
        if (other.device_type() == DeviceType::CUDA) {
            // Device-to-device copy
            cudaMemcpyPeer(device_ptr_, device_id_, 
                          other.data(), dynamic_cast<const CUDABuffer&>(other).device_id_,
                          bytes);
        } else {
            // Assume other is host-accessible
            cudaMemcpy(device_ptr_, other.data(), bytes, cudaMemcpyHostToDevice);
        }
    }
    
    void fill(float value) override {
        cudaSetDevice(device_id_);
        cudaMemset(device_ptr_, 0, num_elements_ * sizeof(float));  // Note: cudaMemset sets bytes
        // For actual float fill, need a kernel
    }
    
    void zero() override {
        cudaSetDevice(device_id_);
        cudaMemset(device_ptr_, 0, num_elements_ * sizeof(float));
    }
    
    void synchronize() override {
        cudaSetDevice(device_id_);
        cudaDeviceSynchronize();
    }
    
    int device_id() const { return device_id_; }

private:
    void* device_ptr_ = nullptr;
    size_t num_elements_ = 0;
    int device_id_ = 0;
};

#endif  // HAS_CUDA

// ============================================================================
// OpenCL Buffer Implementation
// ============================================================================

#ifdef HAS_OPENCL

/**
 * OpenCL device memory buffer.
 */
class DEVICE_EXPORT OpenCLBuffer : public Buffer {
public:
    /**
     * Create an OpenCL buffer with given size.
     * 
     * @param context OpenCL context
     * @param num_elements Number of float elements
     * @param device_type OpenCL device type
     */
    OpenCLBuffer(cl_context context, size_t num_elements, DeviceType device_type = DeviceType::OPENCL_GENERIC)
        : context_(context), num_elements_(num_elements), device_type_(device_type) {
        cl_int err;
        cl_buffer_ = clCreateBuffer(context_, CL_MEM_READ_WRITE, 
                                     num_elements_ * sizeof(float), nullptr, &err);
        if (err != CL_SUCCESS) {
            throw std::runtime_errorr("OpenCL buffer creation failed");
        }
    }
    
    ~OpenCLBuffer() override {
        if (cl_buffer_) {
            clReleaseMemObject(cl_buffer_);
        }
    }
    
    // Non-copyable
    OpenCLBuffer(const OpenCLBuffer&) = delete;
    OpenCLBuffer& operator=(const OpenCLBuffer&) = delete;
    
    void* data() override { return nullptr; }  // Not directly accessible
    const void* data() const override { return nullptr; }
    
    size_t size() const override { return num_elements_ * sizeof(float); }
    size_t num_elements() const override { return num_elements_; }
    DeviceType device_type() const override { return device_type_; }
    
    void copy_from_host(const void* host_data, size_t bytes, cl_command_queue queue) {
        clEnqueueWriteBuffer(queue, cl_buffer_, CL_TRUE, 0, bytes, host_data, 0, nullptr, nullptr);
    }
    
    void copy_to_host(void* host_data, size_t bytes, cl_command_queue queue) {
        clEnqueueReadBuffer(queue, cl_buffer_, CL_TRUE, 0, bytes, host_data, 0, nullptr, nullptr);
    }
    
    // Buffer interface (requires queue)
    void copy_from_host(const void* host_data, size_t bytes) override {
        // Default implementation - requires queue to be set
    }
    
    void copy_to_host(void* host_data, size_t bytes) override {
        // Default implementation - requires queue to be set
    }
    
    void copy_from_buffer(const Buffer& other, size_t bytes) override {
        // Requires implementation with command queue
    }
    
    void fill(float value) override {
        // Requires kernel implementation
    }
    
    void zero() override {
        // Requires kernel or pattern fill
    }
    
    void synchronize() override {
        // Requires command queue
    }
    
    cl_mem cl_buffer() const { return cl_buffer_; }
    cl_context context() const { return context_; }

private:
    cl_context context_;
    cl_mem cl_buffer_ = nullptr;
    size_t num_elements_ = 0;
    DeviceType device_type_;
};

#endif  // HAS_OPENCL

// ============================================================================
// Buffer Factory
// ============================================================================

/**
 * Factory for creating buffers on different devices.
 */
class DEVICE_EXPORT BufferFactory {
public:
    /**
     * Create a buffer on the specified device type.
     */
    static std::unique_ptr<Buffer> create(DeviceType type, size_t num_elements, 
                                           int device_id = 0) {
        switch (type) {
            case DeviceType::CPU:
                return std::make_unique<CPUBuffer>(num_elements);
                
#ifdef HAS_CUDA
            case DeviceType::CUDA:
                return std::make_unique<CUDABuffer>(num_elements, device_id);
#endif
                
#ifdef HAS_OPENCL
            case DeviceType::OPENCL_INTEL:
            case DeviceType::OPENCL_AMD:
            case DeviceType::OPENCL_GENERIC:
                // Requires OpenCL context - use specific constructor
                throw std::runtime_errorr("OpenCL buffer requires context");
#endif
                
            default:
                throw std::invalid_argument("Unknown device type");
        }
    }
    
    /**
     * Get available device types.
     */
    static std::vector<DeviceType> get_available_devices() {
        std::vector<DeviceType> devices = {DeviceType::CPU};
        
#ifdef HAS_CUDA
        int cuda_device_count = 0;
        cudaGetDeviceCount(&cuda_device_count);
        if (cuda_device_count > 0) {
            devices.push_back(DeviceType::CUDA);
        }
#endif
        
#ifdef HAS_OPENCL
        // Check for OpenCL devices
        cl_uint platform_count = 0;
        clGetPlatformIDs(0, nullptr, &platform_count);
        if (platform_count > 0) {
            devices.push_back(DeviceType::OPENCL_GENERIC);
        }
#endif
        
        return devices;
    }
};

// ============================================================================
// Device Manager
// ============================================================================

/**
 * Manages device initialization and buffer allocation.
 */
class DEVICE_EXPORT DeviceManager {
public:
    static DeviceManager& instance() {
        static DeviceManager manager;
        return manager;
    }
    
    /**
     * Initialize CUDA if available.
     */
    bool initialize_cuda(int device_id = 0) {
#ifdef HAS_CUDA
        cudaErrorr_t err = cudaSetDevice(device_id);
        if (err != cudaSuccess) {
            return false;
        }
        
        // Verify device is usable
        cudaDeviceProp prop;
        err = cudaGetDeviceProperties(&prop, device_id);
        if (err != cudaSuccess) {
            return false;
        }
        
        cuda_initialized_ = true;
        cuda_device_id_ = device_id;
        return true;
#else
        return false;
#endif
    }
    
    /**
     * Initialize OpenCL if available.
     */
    bool initialize_opencl(const std::string& vendor_filter = "") {
#ifdef HAS_OPENCL
        cl_uint platform_count = 0;
        clGetPlatformIDs(0, nullptr, &platform_count);
        
        if (platform_count == 0) {
            return false;
        }
        
        std::vector<cl_platform_id> platforms(platform_count);
        clGetPlatformIDs(platform_count, platforms.data(), nullptr);
        
        // Select platform based on vendor filter
        cl_platform_id selected_platform = platforms[0];
        for (cl_uint i = 0; i < platform_count; ++i) {
            char vendor[256];
            clGetPlatformInfo(platforms[i], CL_PLATFORM_VENDOR, sizeof(vendor), vendor, nullptr);
            
            if (vendor_filter.empty() || 
                std::string(vendor).find(vendor_filter) != std::string::npos) {
                selected_platform = platforms[i];
                break;
            }
        }
        
        // Get GPU device
        cl_device_id device;
        cl_uint num_devices;
        cl_int err = clGetDeviceIDs(selected_platform, CL_DEVICE_TYPE_GPU, 1, &device, &num_devices);
        
        if (err != CL_SUCCESS || num_devices == 0) {
            // Try CPU as fallback
            err = clGetDeviceIDs(selected_platform, CL_DEVICE_TYPE_CPU, 1, &device, &num_devices);
        }
        
        if (err != CL_SUCCESS || num_devices == 0) {
            return false;
        }
        
        // Create context
        context_ = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        if (err != CL_SUCCESS) {
            return false;
        }
        
        // Create command queue
        queue_ = clCreateCommandQueue(context_, device, 0, &err);
        if (err != CL_SUCCESS) {
            clReleaseContext(context_);
            return false;
        }
        
        opencl_initialized_ = true;
        return true;
#else
        return false;
#endif
    }
    
    /**
     * Check if CUDA is available.
     */
    bool has_cuda() const {
#ifdef HAS_CUDA
        return cuda_initialized_;
#else
        return false;
#endif
    }
    
    /**
     * Check if OpenCL is available.
     */
    bool has_opencl() const {
#ifdef HAS_OPENCL
        return opencl_initialized_;
#else
        return false;
#endif
    }
    
#ifdef HAS_OPENCL
    cl_context opencl_context() const { return context_; }
    cl_command_queue opencl_queue() const { return queue_; }
#endif

private:
    DeviceManager() = default;
    ~DeviceManager() {
#ifdef HAS_OPENCL
        if (queue_) clReleaseCommandQueue(queue_);
        if (context_) clReleaseContext(context_);
#endif
    }
    
    bool cuda_initialized_ = false;
    bool opencl_initialized_ = false;
    int cuda_device_id_ = 0;
    
#ifdef HAS_OPENCL
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
#endif
};

// ============================================================================
// ADVANCED OPERATIONS INTERFACE
// ============================================================================

/**
 * Interface for advanced operations (Flash Attention, Paged Attention, etc.)
 * with automatic fallback to CPU implementations.
 */
class DEVICE_EXPORT AdvancedOperations {
public:
    virtual ~AdvancedOperations() = default;

    // ------------------------------------------------------------------------
    // Flash Attention Operations
    // ------------------------------------------------------------------------

    /**
     * Flash Attention V1 with automatic backend selection.
     *
     * @param Q Query matrix [batch, heads, seq_len, head_dim]
     * @param K Key matrix [batch, heads, seq_len, head_dim]
     * @param V Value matrix [batch, heads, seq_len, head_dim]
     * @param O Output matrix [batch, heads, seq_len, head_dim]
     * @param batch, heads, seq_len, head_dim Dimensions
     * @param causal Apply causal mask
     * @return 0 on success, -1 on errorr
     */
    virtual int flash_attention(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) = 0;

    /**
     * Flash Attention V2 (optimized) with automatic backend selection.
     */
    virtual int flash_attention_v2(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) = 0;

    // ------------------------------------------------------------------------
    // Paged Attention Operations
    // ------------------------------------------------------------------------

    /**
     * Paged Attention with automatic backend selection.
     *
     * @param Q Query matrix [B, H, S, D]
     * @param K_cache KV cache [num_blocks, block_size, H, D]
     * @param V_cache KV cache [num_blocks, block_size, H, D]
     * @param block_table Block table [B, max_blocks]
     * @param O Output matrix [B, H, S, D]
     * @param B, H, S, D Dimensions
     * @param block_size Size of each block
     * @param causal Apply causal mask
     * @return 0 on success, -1 on errorr
     */
    virtual int paged_attention(
        const float* Q, const float* K_cache, const float* V_cache,
        const int* block_table, float* O,
        int B, int H, int S, int D,
        int block_size,
        bool causal = false
    ) = 0;

    // ------------------------------------------------------------------------
    // DeltaNet Operations
    // ------------------------------------------------------------------------

    /**
     * DeltaNet recurrence with automatic backend selection.
     *
     * @param x Input features [B, S, D]
     * @param k Keys [B, S, D]
     * @param v Values [B, S, D]
     * @param beta Forget factor [B, S]
     * @param state Recurrent state [B, D, D]
     * @param out Output [B, S, D]
     * @param B, S, D Dimensions
     * @return 0 on success, -1 on errorr
     */
    virtual int deltanet_recurrence(
        const float* x, const float* k, const float* v,
        const float* beta, float* state, float* out,
        int B, int S, int D
    ) = 0;

    // ------------------------------------------------------------------------
    // BF16 Operations
    // ------------------------------------------------------------------------

    /**
     * Convert BF16 to Float32 with automatic backend selection.
     *
     * @param input BF16 data as uint16
     * @param output Float32 output
     * @param size Number of elements
     * @return 0 on success, -1 on errorr
     */
    virtual int bf16_to_float32(
        const uint16_t* input, float* output, int size
    ) = 0;

    /**
     * Convert Float32 to BF16 with automatic backend selection.
     *
     * @param input Float32 input
     * @param output BF16 data as uint16
     * @param size Number of elements
     * @return 0 on success, -1 on errorr
     */
    virtual int float32_to_bf16(
        const float* input, uint16_t* output, int size
    ) = 0;

    // ------------------------------------------------------------------------
    // Tensor Core Operations (with fallback)
    // ------------------------------------------------------------------------

    /**
     * Matrix multiplication with Tensor Core acceleration (or fallback).
     *
     * @param A Matrix A [M, K]
     * @param B Matrix B [K, N]
     * @param C Output matrix [M, N]
     * @param M, K, N Dimensions
     * @param use_tensor_cores Try to use Tensor Cores if available
     * @return 0 on success, -1 on errorr
     */
    virtual int tensor_core_matmul(
        const float* A, const float* B, float* C,
        int M, int K, int N,
        bool use_tensor_cores = true
    ) = 0;

    /**
     * Batched matrix multiplication with Tensor Core acceleration.
     *
     * @param A Batch of matrices A [batch, M, K]
     * @param B Batch of matrices B [batch, K, N]
     * @param C Batch of output matrices [batch, M, N]
     * @param batch, M, K, N Dimensions
     * @return 0 on success, -1 on errorr
     */
    virtual int batched_tensor_core_matmul(
        const float* A, const float* B, float* C,
        int batch, int M, int K, int N
    ) = 0;
};

// ============================================================================
// CPU IMPLEMENTATION OF ADVANCED OPERATIONS
// ============================================================================

/**
 * CPU implementation of advanced operations.
 * Used as fallback when GPU backends are not available.
 */
class DEVICE_EXPORT CPUAdvancedOperations : public AdvancedOperations {
public:
    CPUAdvancedOperations() = default;

    int flash_attention(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) override;

    int flash_attention_v2(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) override;

    int paged_attention(
        const float* Q, const float* K_cache, const float* V_cache,
        const int* block_table, float* O,
        int B, int H, int S, int D,
        int block_size,
        bool causal = false
    ) override;

    int deltanet_recurrence(
        const float* x, const float* k, const float* v,
        const float* beta, float* state, float* out,
        int B, int S, int D
    ) override;

    int bf16_to_float32(
        const uint16_t* input, float* output, int size
    ) override;

    int float32_to_bf16(
        const float* input, uint16_t* output, int size
    ) override;

    int tensor_core_matmul(
        const float* A, const float* B, float* C,
        int M, int K, int N,
        bool use_tensor_cores = true
    ) override;

    int batched_tensor_core_matmul(
        const float* A, const float* B, float* C,
        int batch, int M, int K, int N
    ) override;
};

// ============================================================================
// CUDA IMPLEMENTATION OF ADVANCED OPERATIONS
// ============================================================================

#ifdef HAS_CUDA

/**
 * CUDA implementation of advanced operations.
 */
class DEVICE_EXPORT CUDAAdvancedOperations : public AdvancedOperations {
public:
    CUDAAdvancedOperations(int device_id = 0);
    ~CUDAAdvancedOperations() override;

    int flash_attention(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) override;

    int flash_attention_v2(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) override;

    int paged_attention(
        const float* Q, const float* K_cache, const float* V_cache,
        const int* block_table, float* O,
        int B, int H, int S, int D,
        int block_size,
        bool causal = false
    ) override;

    int deltanet_recurrence(
        const float* x, const float* k, const float* v,
        const float* beta, float* state, float* out,
        int B, int S, int D
    ) override;

    int bf16_to_float32(
        const uint16_t* input, float* output, int size
    ) override;

    int float32_to_bf16(
        const float* input, uint16_t* output, int size
    ) override;

    int tensor_core_matmul(
        const float* A, const float* B, float* C,
        int M, int K, int N,
        bool use_tensor_cores = true
    ) override;

    int batched_tensor_core_matmul(
        const float* A, const float* B, float* C,
        int batch, int M, int K, int N
    ) override;

private:
    int device_id_;
    cudaStream_t stream_;
};

#endif  // HAS_CUDA

// ============================================================================
// OPENCL IMPLEMENTATION OF ADVANCED OPERATIONS
// ============================================================================

#ifdef HAS_OPENCL

/**
 * OpenCL implementation of advanced operations.
 */
class DEVICE_EXPORT OpenCLAdvancedOperations : public AdvancedOperations {
public:
    OpenCLAdvancedOperations(cl_context context, cl_command_queue queue);
    ~OpenCLAdvancedOperations() override;

    int flash_attention(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) override;

    int flash_attention_v2(
        const float* Q, const float* K, const float* V, float* O,
        int batch, int heads, int seq_len, int head_dim,
        bool causal = false
    ) override;

    int paged_attention(
        const float* Q, const float* K_cache, const float* V_cache,
        const int* block_table, float* O,
        int B, int H, int S, int D,
        int block_size,
        bool causal = false
    ) override;

    int deltanet_recurrence(
        const float* x, const float* k, const float* v,
        const float* beta, float* state, float* out,
        int B, int S, int D
    ) override;

    int bf16_to_float32(
        const uint16_t* input, float* output, int size
    ) override;

    int float32_to_bf16(
        const float* input, uint16_t* output, int size
    ) override;

    int tensor_core_matmul(
        const float* A, const float* B, float* C,
        int M, int K, int N,
        bool use_tensor_cores = true
    ) override;

    int batched_tensor_core_matmul(
        const float* A, const float* B, float* C,
        int batch, int M, int K, int N
    ) override;

private:
    cl_context context_;
    cl_command_queue queue_;
    cl_program programs_[8];  // One per kernel type
};

#endif  // HAS_OPENCL

// ============================================================================
// FACTORY FOR ADVANCED OPERATIONS
// ============================================================================

/**
 * Factory for creating advanced operations based on available backend.
 */
class DEVICE_EXPORT AdvancedOperationsFactory {
public:
    /**
     * Create advanced operations for the specified device type.
     *
     * @param type Device type (CPU, CUDA, OpenCL)
     * @param device_id Device ID (for CUDA) or null for CPU
     * @param context OpenCL context (for OpenCL) or null
     * @param queue OpenCL command queue (for OpenCL) or null
     * @return Unique pointer to AdvancedOperations
     */
    static std::unique_ptr<AdvancedOperations> create(
        DeviceType type,
        void* device_id = nullptr,
        void* context = nullptr,
        void* queue = nullptr
    );

    /**
     * Get the best available backend.
     *
     * Priority: CUDA > OpenCL > CPU
     *
     * @return DeviceType of best available backend
     */
    static DeviceType get_best_available();
};

}  // namespace inference_pio

#endif  // DEVICE_ABSTRACTION_H
