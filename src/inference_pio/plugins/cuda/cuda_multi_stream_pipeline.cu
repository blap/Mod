/**
 * CUDA Multi-Stream Pipeline for True Async Execution
 * 
 * Uses multiple CUDA streams to overlap:
 * 1. Layer N compute in stream 0
 * 2. Layer N+1 transfer in stream 1
 * 3. Layer N+2 transfer in stream 2
 * etc.
 * 
 * Author: Inference-PIO Team
 * License: MIT
 */

#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
#include <cstdint>

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Layer pipeline structure for managing per-layer async operations.
 */
struct LayerPipeline {
    cudaStream_t compute_stream;
    cudaStream_t transfer_stream;
    cudaEvent_t transfer_complete;
    cudaEvent_t compute_complete;
    void* device_buffer;
    size_t buffer_size;
    bool busy;
    int layer_idx;
    
    LayerPipeline() 
        : compute_stream(nullptr), transfer_stream(nullptr),
          transfer_complete(nullptr), compute_complete(nullptr),
          device_buffer(nullptr), buffer_size(0), busy(false), layer_idx(-1) {}
};

/**
 * CUDA Multi-Stream Pipeline class.
 * 
 * Features:
 * - Per-layer compute and transfer streams
 * - Event-based synchronization between stages
 * - Device buffer management per layer
 * - Non-blocking async operations
 */
class CudaMultiStreamPipeline {
private:
    std::vector<LayerPipeline> pipelines;
    int num_layers;
    int current_layer;
    int device_id;
    size_t default_buffer_size;
    
public:
    /**
     * Constructor - initializes pipeline with specified layers.
     * 
     * @param num_layers Number of layers in the model
     * @param layer_buffer_size Default buffer size per layer in bytes
     * @param device_id CUDA device ID (default: -1 for current device)
     */
    CudaMultiStreamPipeline(int num_layers = 32, size_t layer_buffer_size = 100 * 1024 * 1024, 
                            int device_id = -1)
        : num_layers(num_layers), current_layer(0), device_id(device_id), 
          default_buffer_size(layer_buffer_size) {
    }
    
    /**
     * Destructor - cleans up all resources.
     */
    ~CudaMultiStreamPipeline() {
        destroy();
    }
    
    /**
     * Initialize the multi-stream pipeline.
     * 
     * @param num_layers Number of layers in the model
     * @param layer_buffer_size Default buffer size per layer in bytes
     * @param device_id CUDA device ID
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t initialize(int num_layers, size_t layer_buffer_size, int device_id = -1) {
        // Set device if specified
        if (device_id >= 0) {
            cudaError_t err = cudaSetDevice(device_id);
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaSetDevice(%d) failed: %s\n", 
                        device_id, cudaGetErrorString(err));
                return err;
            }
            this->device_id = device_id;
        } else {
            cudaGetDevice(&this->device_id);
        }
        
        this->num_layers = num_layers;
        this->default_buffer_size = layer_buffer_size;
        pipelines.resize(num_layers);
        
        for (int i = 0; i < num_layers; i++) {
            auto& pipeline = pipelines[i];
            pipeline.layer_idx = i;
            
            // Create compute stream
            cudaError_t err = cudaStreamCreateWithFlags(
                &pipeline.compute_stream, cudaStreamNonBlocking
            );
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaStreamCreate failed for compute_stream %d: %s\n", 
                        i, cudaGetErrorString(err));
                destroy();
                return err;
            }
            
            // Create transfer stream
            err = cudaStreamCreateWithFlags(
                &pipeline.transfer_stream, cudaStreamNonBlocking
            );
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaStreamCreate failed for transfer_stream %d: %s\n", 
                        i, cudaGetErrorString(err));
                destroy();
                return err;
            }
            
            // Create transfer complete event
            err = cudaEventCreateWithFlags(
                &pipeline.transfer_complete, cudaEventDisableTiming
            );
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaEventCreate failed for transfer_complete %d: %s\n", 
                        i, cudaGetErrorString(err));
                destroy();
                return err;
            }
            
            // Create compute complete event
            err = cudaEventCreateWithFlags(
                &pipeline.compute_complete, cudaEventDisableTiming
            );
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaEventCreate failed for compute_complete %d: %s\n", 
                        i, cudaGetErrorString(err));
                destroy();
                return err;
            }
            
            // Allocate device buffer
            err = cudaMalloc(&pipeline.device_buffer, layer_buffer_size);
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaMalloc failed for device_buffer %d: %s\n", 
                        i, cudaGetErrorString(err));
                pipeline.device_buffer = nullptr;
                pipeline.buffer_size = 0;
            } else {
                pipeline.buffer_size = layer_buffer_size;
                fprintf(stderr, "[CUDA Pipeline] Layer %d buffer allocated: %zu MB\n", 
                        i, layer_buffer_size / (1024 * 1024));
            }
            
            pipeline.busy = false;
        }
        
        current_layer = 0;
        
        fprintf(stderr, "[CUDA Pipeline] Initialized %d layers on device %d\n", 
                num_layers, this->device_id);
        
        return cudaSuccess;
    }
    
    /**
     * Destroy all resources.
     * 
     * @return cudaSuccess on success
     */
    cudaError_t destroy() {
        for (size_t i = 0; i < pipelines.size(); i++) {
            auto& pipeline = pipelines[i];
            
            if (pipeline.compute_complete) {
                cudaEventDestroy(pipeline.compute_complete);
                pipeline.compute_complete = nullptr;
            }
            
            if (pipeline.transfer_complete) {
                cudaEventDestroy(pipeline.transfer_complete);
                pipeline.transfer_complete = nullptr;
            }
            
            if (pipeline.compute_stream) {
                cudaStreamDestroy(pipeline.compute_stream);
                pipeline.compute_stream = nullptr;
            }
            
            if (pipeline.transfer_stream) {
                cudaStreamDestroy(pipeline.transfer_stream);
                pipeline.transfer_stream = nullptr;
            }
            
            if (pipeline.device_buffer) {
                cudaFree(pipeline.device_buffer);
                pipeline.device_buffer = nullptr;
            }
            
            pipeline.buffer_size = 0;
            pipeline.busy = false;
        }
        
        pipelines.clear();
        current_layer = 0;
        
        fprintf(stderr, "[CUDA Pipeline] Destroyed\n");
        
        return cudaSuccess;
    }
    
    /**
     * Start async transfer for a layer.
     * 
     * @param layer_idx Layer index
     * @param host_data Source host data pointer
     * @param size Size in bytes
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t start_transfer(int layer_idx, void* host_data, size_t size) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return cudaErrorInvalidValue;
        }
        
        auto& pipeline = pipelines[layer_idx];
        
        if (!pipeline.transfer_stream) {
            return cudaErrorInvalidValue;
        }
        
        // If busy, wait for previous transfer to complete
        if (pipeline.busy) {
            cudaError_t err = cudaStreamSynchronize(pipeline.transfer_stream);
            if (err != cudaSuccess) {
                return err;
            }
        }
        
        // Determine destination buffer
        void* dst = pipeline.device_buffer;
        size_t available_size = pipeline.buffer_size;
        
        if (!dst || size > available_size) {
            // Allocate temporary buffer if needed
            if (size > available_size) {
                fprintf(stderr, "Warning: Transfer size %zu exceeds buffer %zu\n", 
                        size, available_size);
            }
        }
        
        // Async transfer
        cudaError_t err = cudaMemcpyAsync(
            dst,
            host_data,
            size,
            cudaMemcpyHostToDevice,
            pipeline.transfer_stream
        );
        
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaMemcpyAsync failed for layer %d: %s\n", 
                    layer_idx, cudaGetErrorString(err));
            return err;
        }
        
        // Record transfer complete event
        err = cudaEventRecord(pipeline.transfer_complete, pipeline.transfer_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaEventRecord failed for layer %d: %s\n", 
                    layer_idx, cudaGetErrorString(err));
            return err;
        }
        
        pipeline.busy = true;
        
        return cudaSuccess;
    }
    
    /**
     * Start async compute for a layer after transfer is complete.
     * 
     * @param layer_idx Layer index
     * @param kernel_func Kernel launch function (called with compute stream)
     * @param userdata User data passed to kernel function
     * @return cudaSuccess on success, error code otherwise
     */
    typedef void (*KernelLaunchFunc)(cudaStream_t stream, void* userdata);
    
    cudaError_t start_compute(int layer_idx, KernelLaunchFunc kernel_func, void* userdata) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return cudaErrorInvalidValue;
        }
        
        auto& pipeline = pipelines[layer_idx];
        
        if (!pipeline.compute_stream || !pipeline.transfer_complete) {
            return cudaErrorInvalidValue;
        }
        
        // Wait for transfer to complete before starting compute
        cudaError_t err = cudaStreamWaitEvent(
            pipeline.compute_stream, 
            pipeline.transfer_complete, 
            0
        );
        
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaStreamWaitEvent failed for layer %d: %s\n", 
                    layer_idx, cudaGetErrorString(err));
            return err;
        }
        
        // Launch compute kernel via callback
        if (kernel_func) {
            kernel_func(pipeline.compute_stream, userdata);
        }
        
        // Record compute complete event
        err = cudaEventRecord(pipeline.compute_complete, pipeline.compute_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaEventRecord failed for layer %d: %s\n", 
                    layer_idx, cudaGetErrorString(err));
            return err;
        }
        
        return cudaSuccess;
    }
    
    /**
     * Get device buffer for a layer.
     * 
     * @param layer_idx Layer index
     * @return Device buffer pointer, or NULL if not available
     */
    void* get_device_buffer(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return nullptr;
        }
        return pipelines[layer_idx].device_buffer;
    }
    
    /**
     * Get buffer size for a layer.
     * 
     * @param layer_idx Layer index
     * @return Buffer size in bytes
     */
    size_t get_buffer_size(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return 0;
        }
        return pipelines[layer_idx].buffer_size;
    }
    
    /**
     * Wait for layer compute to complete.
     * 
     * @param layer_idx Layer index
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t wait_for_layer(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return cudaErrorInvalidValue;
        }
        
        auto& pipeline = pipelines[layer_idx];
        
        if (!pipeline.compute_complete) {
            return cudaErrorInvalidValue;
        }
        
        return cudaEventSynchronize(pipeline.compute_complete);
    }
    
    /**
     * Check if layer is ready (non-blocking).
     * 
     * @param layer_idx Layer index
     * @return cudaSuccess if ready, cudaErrorrNotReady otherwise
     */
    cudaError_t check_layer_ready(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return cudaErrorInvalidValue;
        }
        
        auto& pipeline = pipelines[layer_idx];
        
        if (!pipeline.compute_complete) {
            return cudaErrorInvalidValue;
        }
        
        return cudaEventQuery(pipeline.compute_complete);
    }
    
    /**
     * Get compute stream for a layer.
     * 
     * @param layer_idx Layer index
     * @return CUDA stream handle
     */
    cudaStream_t get_compute_stream(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return nullptr;
        }
        return pipelines[layer_idx].compute_stream;
    }
    
    /**
     * Get transfer stream for a layer.
     * 
     * @param layer_idx Layer index
     * @return CUDA stream handle
     */
    cudaStream_t get_transfer_stream(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return nullptr;
        }
        return pipelines[layer_idx].transfer_stream;
    }
    
    /**
     * Get compute complete event for a layer.
     * 
     * @param layer_idx Layer index
     * @return CUDA event handle
     */
    cudaEvent_t get_compute_event(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return nullptr;
        }
        return pipelines[layer_idx].compute_complete;
    }
    
    /**
     * Get transfer complete event for a layer.
     * 
     * @param layer_idx Layer index
     * @return CUDA event handle
     */
    cudaEvent_t get_transfer_event(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers) {
            return nullptr;
        }
        return pipelines[layer_idx].transfer_complete;
    }
    
    /**
     * Get current layer index (round-robin).
     * 
     * @return Current layer index
     */
    int get_current_layer() const {
        return current_layer;
    }
    
    /**
     * Get next layer index (round-robin).
     * 
     * @return Next layer index
     */
    int get_next_layer() {
        int layer = current_layer;
        current_layer = (current_layer + 1) % num_layers;
        return layer;
    }
    
    /**
     * Get number of layers.
     * 
     * @return Number of layers
     */
    int get_num_layers() const {
        return num_layers;
    }
    
    /**
     * Get device ID.
     * 
     * @return Device ID
     */
    int get_device_id() const {
        return device_id;
    }
    
    /**
     * Check if pipeline is initialized.
     * 
     * @return true if initialized
     */
    bool is_initialized() const {
        return !pipelines.empty() && pipelines[0].compute_stream != nullptr;
    }
};

// ============================================================================
// Global pipeline instance
// ============================================================================
static CudaMultiStreamPipeline* g_pipeline = nullptr;

// ============================================================================
// C API Functions
// ============================================================================

/**
 * Initialize global multi-stream pipeline.
 * 
 * @param num_layers Number of layers in the model
 * @param layer_buffer_size Buffer size per layer in bytes
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_pipeline_init(int num_layers, size_t layer_buffer_size) {
    if (g_pipeline) {
        delete g_pipeline;
    }
    g_pipeline = new CudaMultiStreamPipeline(num_layers, layer_buffer_size);
    return g_pipeline->initialize(num_layers, layer_buffer_size);
}

/**
 * Initialize global multi-stream pipeline with device specification.
 * 
 * @param num_layers Number of layers in the model
 * @param layer_buffer_size Buffer size per layer in bytes
 * @param device_id CUDA device ID
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_pipeline_init_with_device(
    int num_layers, size_t layer_buffer_size, int device_id
) {
    if (g_pipeline) {
        delete g_pipeline;
    }
    g_pipeline = new CudaMultiStreamPipeline(num_layers, layer_buffer_size, device_id);
    return g_pipeline->initialize(num_layers, layer_buffer_size, device_id);
}

/**
 * Start async transfer for a layer.
 * 
 * @param layer_idx Layer index
 * @param host_data Source host data pointer
 * @param size Size in bytes
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_pipeline_transfer(int layer_idx, void* host_data, size_t size) {
    if (!g_pipeline) {
        return cudaErrorInvalidValue;
    }
    return g_pipeline->start_transfer(layer_idx, host_data, size);
}

/**
 * Start async compute for a layer.
 * 
 * @param layer_idx Layer index
 * @param kernel_func Kernel launch function
 * @param userdata User data
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_pipeline_compute(
    int layer_idx, 
    CudaMultiStreamPipeline::KernelLaunchFunc kernel_func,
    void* userdata
) {
    if (!g_pipeline) {
        return cudaErrorInvalidValue;
    }
    return g_pipeline->start_compute(layer_idx, kernel_func, userdata);
}

/**
 * Get device buffer for a layer.
 * 
 * @param layer_idx Layer index
 * @return Device buffer pointer, or NULL if not available
 */
EXPORT void* cuda_pipeline_get_buffer(int layer_idx) {
    if (!g_pipeline) {
        return nullptr;
    }
    return g_pipeline->get_device_buffer(layer_idx);
}

/**
 * Get buffer size for a layer.
 * 
 * @param layer_idx Layer index
 * @return Buffer size in bytes
 */
EXPORT size_t cuda_pipeline_get_buffer_size(int layer_idx) {
    if (!g_pipeline) {
        return 0;
    }
    return g_pipeline->get_buffer_size(layer_idx);
}

/**
 * Wait for layer compute to complete.
 * 
 * @param layer_idx Layer index
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_pipeline_wait(int layer_idx) {
    if (!g_pipeline) {
        return cudaErrorInvalidValue;
    }
    return g_pipeline->wait_for_layer(layer_idx);
}

/**
 * Check if layer is ready (non-blocking).
 * 
 * @param layer_idx Layer index
 * @return cudaSuccess if ready, cudaErrorrNotReady otherwise
 */
EXPORT cudaError_t cuda_pipeline_check_ready(int layer_idx) {
    if (!g_pipeline) {
        return cudaErrorInvalidValue;
    }
    return g_pipeline->check_layer_ready(layer_idx);
}

/**
 * Get compute stream for a layer.
 * 
 * @param layer_idx Layer index
 * @return CUDA stream handle
 */
EXPORT cudaStream_t cuda_pipeline_get_compute_stream(int layer_idx) {
    if (!g_pipeline) {
        return nullptr;
    }
    return g_pipeline->get_compute_stream(layer_idx);
}

/**
 * Get transfer stream for a layer.
 * 
 * @param layer_idx Layer index
 * @return CUDA stream handle
 */
EXPORT cudaStream_t cuda_pipeline_get_transfer_stream(int layer_idx) {
    if (!g_pipeline) {
        return nullptr;
    }
    return g_pipeline->get_transfer_stream(layer_idx);
}

/**
 * Get compute complete event for a layer.
 * 
 * @param layer_idx Layer index
 * @return CUDA event handle
 */
EXPORT cudaEvent_t cuda_pipeline_get_compute_event(int layer_idx) {
    if (!g_pipeline) {
        return nullptr;
    }
    return g_pipeline->get_compute_event(layer_idx);
}

/**
 * Get transfer complete event for a layer.
 * 
 * @param layer_idx Layer index
 * @return CUDA event handle
 */
EXPORT cudaEvent_t cuda_pipeline_get_transfer_event(int layer_idx) {
    if (!g_pipeline) {
        return nullptr;
    }
    return g_pipeline->get_transfer_event(layer_idx);
}

/**
 * Get current layer index.
 * 
 * @return Current layer index
 */
EXPORT int cuda_pipeline_get_current_layer() {
    if (!g_pipeline) {
        return 0;
    }
    return g_pipeline->get_current_layer();
}

/**
 * Get next layer index (round-robin).
 * 
 * @return Next layer index
 */
EXPORT int cuda_pipeline_get_next_layer() {
    if (!g_pipeline) {
        return 0;
    }
    return g_pipeline->get_next_layer();
}

/**
 * Get number of layers.
 * 
 * @return Number of layers
 */
EXPORT int cuda_pipeline_get_num_layers() {
    if (!g_pipeline) {
        return 0;
    }
    return g_pipeline->get_num_layers();
}

/**
 * Check if pipeline is initialized.
 * 
 * @return 1 if initialized, 0 otherwise
 */
EXPORT int cuda_pipeline_is_initialized() {
    return g_pipeline ? (g_pipeline->is_initialized() ? 1 : 0) : 0;
}

/**
 * Destroy global pipeline.
 * 
 * @return cudaSuccess on success
 */
EXPORT cudaError_t cuda_pipeline_destroy() {
    if (g_pipeline) {
        g_pipeline->destroy();
        delete g_pipeline;
        g_pipeline = nullptr;
    }
    return cudaSuccess;
}

/**
 * Simple kernel launcher for testing.
 */
static void test_kernel_launcher(cudaStream_t stream, void* userdata) {
    // This is a placeholder - actual kernels would be launched here
    (void)stream;
    (void)userdata;
}

/**
 * Launch test kernel on pipeline.
 * 
 * @param layer_idx Layer index
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_pipeline_launch_test_kernel(int layer_idx) {
    if (!g_pipeline) {
        return cudaErrorInvalidValue;
    }
    return g_pipeline->start_compute(layer_idx, test_kernel_launcher, nullptr);
}

#ifdef __cplusplus
}
#endif
