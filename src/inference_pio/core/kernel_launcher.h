/**
 * =============================================================================
 * KERNEL LAUNCHER ABSTRACTION LAYER
 * =============================================================================
 *
 * Unified abstraction layer for launching compute kernels on CPU, CUDA, and OpenCL.
 * Provides a common interface for kernel execution across different hardware backends.
 *
 * Features:
 * - Unified kernel launch interface
 * - Automatic device selection
 * - Kernel caching and optimization
 * - Synchronization primitives
 */

#ifndef KERNEL_LAUNCHER_H
#define KERNEL_LAUNCHER_H

#include <vector>
#include <string>
#include <memory>
#include <unordered_map>
#include <functional>
#include <any>
#include <mutex>

#include "device_abstraction.h"

#ifdef _WIN32
    #define KERNEL_EXPORT __declspec(dllexport)
#else
    #define KERNEL_EXPORT __attribute__((visibility("default")))
#endif

// Forward declarations for CUDA
#ifdef HAS_CUDA
    #include <cuda_runtime.h>
#endif

// Forward declarations for OpenCL
#ifdef HAS_OPENCL
    #include <CL/cl.h>
#endif

namespace inference_pio {

// ============================================================================
// Kernel Arguments
// ============================================================================

/**
 * Kernel argument wrapper supporting multiple types.
 */
class KernelArgument {
public:
    KernelArgument() = default;
    
    template<typename T>
    explicit KernelArgument(T value) : data_(value) {}
    
    template<typename T>
    T get() const { return std::any_cast<T>(data_); }
    
    template<typename T>
    bool is() const { return data_.type() == typeid(T); }
    
    const void* data_ptr() const { 
        // For pointer types
        if (is<float*>()) return &std::any_cast<float*>(data_);
        if (is<const float*>()) return &std::any_cast<const float*>(data_);
        if (is<int>()) return &std::any_cast<int>(data_);
        if (is<size_t>()) return &std::any_cast<size_t>(data_);
        if (is<float>()) return &std::any_cast<float>(data_);
        return nullptr;
    }
    
    size_t size() const {
        if (is<int>()) return sizeof(int);
        if (is<size_t>()) return sizeof(size_t);
        if (is<float>()) return sizeof(float);
        if (is<double>()) return sizeof(double);
        return 0;
    }

private:
    std::any data_;
};

// ============================================================================
// Kernel Launcher Interface
// ============================================================================

/**
 * Abstract base class for kernel launchers.
 */
class KERNEL_EXPORT KernelLauncher {
public:
    virtual ~KernelLauncher() = default;
    
    /**
     * Launch a kernel with given arguments.
     */
    virtual void launch(const std::string& kernel_name,
                        const std::vector<KernelArgument>& args,
                        const std::vector<size_t>& global_size,
                        const std::vector<size_t>& local_size = {}) = 0;
    
    /**
     * Synchronize with kernel completion.
     */
    virtual void synchronize() = 0;
    
    /**
     * Get device type.
     */
    virtual DeviceType device_type() const = 0;
    
    /**
     * Register a kernel function (for CPU backend).
     */
    virtual void register_kernel(const std::string& name, 
                                  std::function<void(const std::vector<KernelArgument>&)> func) {
        // Default implementation does nothing
    }
};

// ============================================================================
// CPU Kernel Launcher (OpenMP)
// ============================================================================

/**
 * CPU kernel launcher using OpenMP for parallelization.
 */
class KERNEL_EXPORT CPULauncher : public KernelLauncher {
public:
    CPULauncher() = default;
    
    void launch(const std::string& kernel_name,
                const std::vector<KernelArgument>& args,
                const std::vector<size_t>& global_size,
                const std::vector<size_t>& local_size = {}) override {
        auto it = kernels_.find(kernel_name);
        if (it == kernels_.end()) {
            throw std::runtime_errorr("Kernel not found: " + kernel_name);
        }
        
        // Execute the kernel function
        it->second(args);
    }
    
    void synchronize() override {
        #ifdef _OPENMP
        #pragma omp barrier
        #endif
    }
    
    DeviceType device_type() const override { return DeviceType::CPU; }
    
    void register_kernel(const std::string& name,
                         std::function<void(const std::vector<KernelArgument>&)> func) override {
        kernels_[name] = func;
    }
    
    /**
     * Register a 1D parallel kernel.
     */
    template<typename Func>
    void register_kernel_1d(const std::string& name, Func func, size_t size) {
        kernels_[name] = [func, size](const std::vector<KernelArgument>& args) {
            #ifdef _OPENMP
            #pragma omp parallel for
            #endif
            for (size_t i = 0; i < size; ++i) {
                func(i, args);
            }
        };
    }
    
    /**
     * Register a 2D parallel kernel.
     */
    template<typename Func>
    void register_kernel_2d(const std::string& name, Func func, 
                            size_t width, size_t height) {
        kernels_[name] = [func, width, height](const std::vector<KernelArgument>& args) {
            #ifdef _OPENMP
            #pragma omp parallel for collapse(2)
            #endif
            for (size_t y = 0; y < height; ++y) {
                for (size_t x = 0; x < width; ++x) {
                    func(x, y, args);
                }
            }
        };
    }

private:
    std::unordered_map<std::string, std::function<void(const std::vector<KernelArgument>&)>> kernels_;
};

// ============================================================================
// CUDA Kernel Launcher
// ============================================================================

#ifdef HAS_CUDA

/**
 * CUDA kernel launcher.
 */
class KERNEL_EXPORT CUDALauncher : public KernelLauncher {
public:
    explicit CUDALauncher(int device_id = 0) : device_id_(device_id) {
        cudaSetDevice(device_id_);
    }
    
    ~CUDALauncher() override {
        for (auto& stream : streams_) {
            cudaStreamDestroy(stream.second);
        }
    }
    
    void launch(const std::string& kernel_name,
                const std::vector<KernelArgument>& args,
                const std::vector<size_t>& global_size,
                const std::vector<size_t>& local_size = {}) override {
        auto it = cuda_kernels_.find(kernel_name);
        if (it == cuda_kernels_.end()) {
            throw std::runtime_errorr("CUDA kernel not found: " + kernel_name);
        }
        
        cudaStream_t stream = nullptr;
        auto stream_it = streams_.find(kernel_name);
        if (stream_it != streams_.end()) {
            stream = stream_it->second;
        }
        
        // Launch using stored function pointer
        it->second(args, global_size, local_size, stream);
    }
    
    void synchronize() override {
        cudaSetDevice(device_id_);
        cudaDeviceSynchronize();
    }
    
    DeviceType device_type() const override { return DeviceType::CUDA; }
    
    /**
     * Register a CUDA kernel.
     */
    using CudaKernelFunc = std::function<void(const std::vector<KernelArgument>&,
                                               const std::vector<size_t>&,
                                               const std::vector<size_t>&,
                                               cudaStream_t)>;
    
    void register_cuda_kernel(const std::string& name, CudaKernelFunc func) {
        cuda_kernels_[name] = func;
    }
    
    /**
     * Create a stream for a specific kernel.
     */
    void create_stream_for_kernel(const std::string& kernel_name) {
        cudaSetDevice(device_id_);
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        streams_[kernel_name] = stream;
    }
    
    int device_id() const { return device_id_; }

private:
    int device_id_;
    std::unordered_map<std::string, CudaKernelFunc> cuda_kernels_;
    std::unordered_map<std::string, cudaStream_t> streams_;
};

#endif  // HAS_CUDA

// ============================================================================
// OpenCL Kernel Launcher
// ============================================================================

#ifdef HAS_OPENCL

/**
 * OpenCL kernel launcher.
 */
class KERNEL_EXPORT OpenCLLauncher : public KernelLauncher {
public:
    OpenCLLauncher(cl_context context, cl_command_queue queue, DeviceType device_type = DeviceType::OPENCL_GENERIC)
        : context_(context), queue_(queue), device_type_(device_type) {}
    
    ~OpenCLLauncher() override {
        for (auto& kernel : kernels_) {
            clReleaseKernel(kernel.second);
        }
        if (program_) {
            clReleaseProgram(program_);
        }
    }
    
    void launch(const std::string& kernel_name,
                const std::vector<KernelArgument>& args,
                const std::vector<size_t>& global_size,
                const std::vector<size_t>& local_size = {}) override {
        auto it = kernels_.find(kernel_name);
        if (it == kernels_.end()) {
            throw std::runtime_errorr("OpenCL kernel not found: " + kernel_name);
        }
        
        cl_kernel kernel = it->second;
        
        // Set kernel arguments
        for (size_t i = 0; i < args.size(); ++i) {
            const auto& arg = args[i];
            clSetKernelArg(kernel, i, arg.size(), arg.data_ptr());
        }
        
        // Launch kernel
        clEnqueueNDRangeKernel(queue_, kernel, 
                                static_cast<cl_uint>(global_size.size()),
                                nullptr,
                                global_size.data(),
                                local_size.empty() ? nullptr : local_size.data(),
                                0, nullptr, nullptr);
    }
    
    void synchronize() override {
        clFinish(queue_);
    }
    
    DeviceType device_type() const override { return device_type_; }
    
    /**
     * Load and compile OpenCL program from source.
     */
    bool load_program(const std::string& source) {
        const char* source_ptr = source.c_str();
        size_t source_len = source.size();
        
        cl_int err;
        program_ = clCreateProgramWithSource(context_, 1, &source_ptr, &source_len, &err);
        if (err != CL_SUCCESS) {
            return false;
        }
        
        // Build program
        err = clBuildProgram(program_, 0, nullptr, "-cl-fast-relaxed-math", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            // Get build log
            size_t log_size;
            clGetProgramBuildInfo(program_, nullptr, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::vector<char> log(log_size);
            clGetProgramBuildInfo(program_, nullptr, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
            return false;
        }
        
        return true;
    }
    
    /**
     * Create kernel from program.
     */
    bool create_kernel(const std::string& name) {
        if (!program_) return false;
        
        cl_int err;
        cl_kernel kernel = clCreateKernel(program_, name.c_str(), &err);
        if (err != CL_SUCCESS) {
            return false;
        }
        
        kernels_[name] = kernel;
        return true;
    }
    
    cl_context context() const { return context_; }
    cl_command_queue queue() const { return queue_; }

private:
    cl_context context_;
    cl_command_queue queue_;
    cl_program program_ = nullptr;
    std::unordered_map<std::string, cl_kernel> kernels_;
    DeviceType device_type_;
};

#endif  // HAS_OPENCL

// ============================================================================
// Unified Kernel Launcher Factory
// ============================================================================

/**
 * Factory for creating kernel launchers.
 */
class KERNEL_EXPORT KernelLauncherFactory {
public:
    /**
     * Create a kernel launcher for the specified device type.
     */
    static std::unique_ptr<KernelLauncher> create(DeviceType type, int device_id = 0) {
        switch (type) {
            case DeviceType::CPU:
                return std::make_unique<CPULauncher>();
                
#ifdef HAS_CUDA
            case DeviceType::CUDA:
                return std::make_unique<CUDALauncher>(device_id);
#endif
                
#ifdef HAS_OPENCL
            case DeviceType::OPENCL_INTEL:
            case DeviceType::OPENCL_AMD:
            case DeviceType::OPENCL_GENERIC: {
                auto& device_mgr = DeviceManager::instance();
                if (!device_mgr.has_opencl()) {
                    throw std::runtime_errorr("OpenCL not initialized");
                }
                return std::make_unique<OpenCLLauncher>(
                    device_mgr.opencl_context(),
                    device_mgr.opencl_queue(),
                    type
                );
            }
#endif
                
            default:
                throw std::invalid_argument("Unknown device type");
        }
    }
    
    /**
     * Create the best available launcher based on hardware.
     */
    static std::unique_ptr<KernelLauncher> create_best() {
        auto devices = BufferFactory::get_available_devices();
        
        // Priority: CUDA > OpenCL > CPU
#ifdef HAS_CUDA
        for (const auto& device : devices) {
            if (device == DeviceType::CUDA) {
                return create(DeviceType::CUDA);
            }
        }
#endif
        
#ifdef HAS_OPENCL
        for (const auto& device : devices) {
            if (device == DeviceType::OPENCL_INTEL || 
                device == DeviceType::OPENCL_AMD ||
                device == DeviceType::OPENCL_GENERIC) {
                return create(device);
            }
        }
#endif
        
        // Fallback to CPU
        return create(DeviceType::CPU);
    }
};

// ============================================================================
// Kernel Registry
// ============================================================================

/**
 * Global registry for kernel implementations.
 */
class KERNEL_EXPORT KernelRegistry {
public:
    static KernelRegistry& instance() {
        static KernelRegistry registry;
        return registry;
    }
    
    /**
     * Register a kernel implementation.
     */
    void register_kernel(const std::string& name, DeviceType device_type,
                         std::function<void(KernelLauncher&, const std::vector<KernelArgument>&)> impl) {
        std::lock_guard<std::mutex> lock(mutex_);
        kernels_[name][device_type] = impl;
    }
    
    /**
     * Get kernel implementation for device type.
     */
    bool has_kernel(const std::string& name, DeviceType device_type) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = kernels_.find(name);
        if (it == kernels_.end()) return false;
        return it->second.find(device_type) != it->second.end();
    }
    
    /**
     * Execute kernel on launcher.
     */
    void execute(const std::string& name, KernelLauncher& launcher,
                 const std::vector<KernelArgument>& args) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = kernels_.find(name);
        if (it == kernels_.end()) {
            throw std::runtime_errorr("Kernel not found: " + name);
        }
        
        auto device_it = it->second.find(launcher.device_type());
        if (device_it == it->second.end()) {
            throw std::runtime_errorr("Kernel not implemented for device type");
        }
        
        device_it->second(launcher, args);
    }

private:
    KernelRegistry() = default;
    
    mutable std::mutex mutex_;
    std::unordered_map<std::string, 
                       std::unordered_map<DeviceType, 
                                          std::function<void(KernelLauncher&, const std::vector<KernelArgument>&)>>> kernels_;
};

// ============================================================================
// Convenience Macros for Kernel Registration
// ============================================================================

#define REGISTER_KERNEL(name, device_type, impl) \
    namespace { \
        struct KernelRegistrar_##name { \
            KernelRegistrar_##name() { \
                KernelRegistry::instance().register_kernel(#name, device_type, impl); \
            } \
        }; \
        static KernelRegistrar_##name registrar_##name; \
    }

}  // namespace inference_pio

#endif  // KERNEL_LAUNCHER_H
