/**
 * CUDA Async Prefetch Manager
 * 
 * Overlaps CPU->GPU transfers with GPU compute using:
 * 1. Pinned memory for fast transfers
 * 2. Async memcpy in separate stream
 * 3. Double buffering
 * 
 * Author: Inference-PIO Team
 * License: MIT
 */

#include <cuda_runtime.h>
#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Prefetch task structure for async operations.
 */
struct PrefetchTask {
    void* host_ptr;
    void* device_ptr;
    size_t size;
    cudaStream_t stream;
    cudaEvent_t event;
    bool completed;
    int task_id;
    
    PrefetchTask() 
        : host_ptr(nullptr), device_ptr(nullptr), size(0), 
          stream(nullptr), event(nullptr), completed(false), task_id(0) {}
};

/**
 * CUDA Async Prefetch Manager class.
 * 
 * Features:
 * - Pinned memory allocation for fast transfers
 * - Double buffering for overlapping compute/transfer
 * - Worker thread for async prefetch queue processing
 * - Task completion tracking via CUDA events
 */
class CudaAsyncPrefetch {
private:
    std::queue<PrefetchTask> prefetch_queue;
    std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::thread worker_thread;
    bool running;
    int next_task_id;
    
    // Double buffers
    void* buffer_a;
    void* buffer_b;
    size_t buffer_size;
    bool using_buffer_a;
    cudaStream_t stream_a;
    cudaStream_t stream_b;
    cudaEvent_t event_a;
    cudaEvent_t event_b;
    
    int device_id;
    
public:
    /**
     * Constructor - initializes prefetch manager.
     * 
     * @param max_buffer_size Maximum buffer size in bytes (default: 100MB)
     * @param device_id CUDA device ID (default: -1 for current device)
     */
    CudaAsyncPrefetch(size_t max_buffer_size = 100 * 1024 * 1024, int device_id = -1)
        : buffer_size(max_buffer_size), using_buffer_a(true), running(true), 
          next_task_id(1), device_id(device_id) {
        
        buffer_a = nullptr;
        buffer_b = nullptr;
        stream_a = nullptr;
        stream_b = nullptr;
        event_a = nullptr;
        event_b = nullptr;
        
        initialize(max_buffer_size, device_id);
    }
    
    /**
     * Destructor - cleans up all resources.
     */
    ~CudaAsyncPrefetch() {
        destroy();
    }
    
    /**
     * Initialize the prefetch manager.
     * 
     * @param max_buffer_size Maximum buffer size in bytes
     * @param device_id CUDA device ID
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t initialize(size_t max_buffer_size, int device_id = -1) {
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
        
        // Allocate pinned memory for fast transfers
        cudaError_t err = cudaMallocHost(&buffer_a, buffer_size);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaMallocHost failed for buffer_a: %s\n", 
                    cudaGetErrorString(err));
            buffer_a = nullptr;
        } else {
            fprintf(stderr, "[CUDA Prefetch] Pinned buffer_a allocated: %zu MB\n", 
                    buffer_size / (1024 * 1024));
        }
        
        err = cudaMallocHost(&buffer_b, buffer_size);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaMallocHost failed for buffer_b: %s\n", 
                    cudaGetErrorString(err));
            buffer_b = nullptr;
        } else {
            fprintf(stderr, "[CUDA Prefetch] Pinned buffer_b allocated: %zu MB\n", 
                    buffer_size / (1024 * 1024));
        }
        
        // Create streams for double buffering
        err = cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaStreamCreate failed for stream_a: %s\n", 
                    cudaGetErrorString(err));
        }
        
        err = cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaStreamCreate failed for stream_b: %s\n", 
                    cudaGetErrorString(err));
        }
        
        // Create events
        err = cudaEventCreateWithFlags(&event_a, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaEventCreate failed for event_a: %s\n", 
                    cudaGetErrorString(err));
        }
        
        err = cudaEventCreateWithFlags(&event_b, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaEventCreate failed for event_b: %s\n", 
                    cudaGetErrorString(err));
        }
        
        // Start worker thread
        running = true;
        worker_thread = std::thread(&CudaAsyncPrefetch::worker_loop, this);
        
        fprintf(stderr, "[CUDA Prefetch] Initialized on device %d\n", this->device_id);
        
        return cudaSuccess;
    }
    
    /**
     * Destroy all resources.
     * 
     * @return cudaSuccess on success
     */
    cudaError_t destroy() {
        // Stop worker thread
        running = false;
        queue_cv.notify_one();
        
        if (worker_thread.joinable()) {
            worker_thread.join();
        }
        
        // Destroy events
        if (event_a) cudaEventDestroy(event_a);
        if (event_b) cudaEventDestroy(event_b);
        
        // Destroy streams
        if (stream_a) cudaStreamDestroy(stream_a);
        if (stream_b) cudaStreamDestroy(stream_b);
        
        // Free pinned buffers
        if (buffer_a) cudaFreeHost(buffer_a);
        if (buffer_b) cudaFreeHost(buffer_b);
        
        buffer_a = nullptr;
        buffer_b = nullptr;
        stream_a = nullptr;
        stream_b = nullptr;
        event_a = nullptr;
        event_b = nullptr;
        
        fprintf(stderr, "[CUDA Prefetch] Destroyed\n");
        
        return cudaSuccess;
    }
    
    /**
     * Worker thread loop for processing prefetch tasks.
     */
    void worker_loop() {
        while (running) {
            PrefetchTask task;
            
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                queue_cv.wait(lock, [this] {
                    return !prefetch_queue.empty() || !running;
                });
                
                if (!running && prefetch_queue.empty()) {
                    break;
                }
                
                if (prefetch_queue.empty()) {
                    continue;
                }
                
                task = prefetch_queue.front();
                prefetch_queue.pop();
            }
            
            // Async memcpy
            if (task.host_ptr && task.device_ptr && task.size > 0) {
                cudaError_t err = cudaMemcpyAsync(
                    task.device_ptr,
                    task.host_ptr,
                    task.size,
                    cudaMemcpyHostToDevice,
                    task.stream
                );
                
                if (err != cudaSuccess) {
                    fprintf(stderr, "cudaMemcpyAsync failed: %s\n", 
                            cudaGetErrorString(err));
                }
                
                // Record event for completion tracking
                err = cudaEventRecord(task.event, task.stream);
                if (err != cudaSuccess) {
                    fprintf(stderr, "cudaEventRecord failed: %s\n", 
                            cudaGetErrorString(err));
                }
            }
            
            {
                std::lock_guard<std::mutex> lock(queue_mutex);
                task.completed = true;
            }
        }
    }
    
    /**
     * Queue a prefetch task.
     * 
     * @param host_ptr Source host pointer
     * @param device_ptr Destination device pointer
     * @param size Size in bytes
     * @param stream CUDA stream to use (nullptr for default)
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t prefetch(void* host_ptr, void* device_ptr, size_t size, 
                         cudaStream_t stream = nullptr) {
        if (!host_ptr || !device_ptr || size == 0) {
            return cudaErrorInvalidValue;
        }
        
        PrefetchTask task;
        task.host_ptr = host_ptr;
        task.device_ptr = device_ptr;
        task.size = size;
        task.stream = stream ? stream : stream_a;
        task.task_id = next_task_id++;
        task.completed = false;
        
        // Create event for this task
        cudaError_t err = cudaEventCreateWithFlags(&task.event, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaEventCreate failed for task: %s\n", 
                    cudaGetErrorString(err));
            return err;
        }
        
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            prefetch_queue.push(task);
        }
        
        queue_cv.notify_one();
        
        return cudaSuccess;
    }
    
    /**
     * Queue prefetch using internal pinned buffer.
     * 
     * @param host_ptr Source host pointer
     * @param device_ptr Destination device pointer
     * @param size Size in bytes
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t prefetch_via_buffer(void* host_ptr, void* device_ptr, size_t size) {
        if (!host_ptr || !device_ptr || size == 0) {
            return cudaErrorInvalidValue;
        }
        
        if (size > buffer_size) {
            fprintf(stderr, "Prefetch size %zu exceeds buffer size %zu\n", 
                    size, buffer_size);
            return cudaErrorInvalidValue;
        }
        
        // Get active buffer
        void* active_buffer = using_buffer_a ? buffer_a : buffer_b;
        cudaStream_t active_stream = using_buffer_a ? stream_a : stream_b;
        cudaEvent_t active_event = using_buffer_a ? event_a : event_b;
        
        if (!active_buffer) {
            fprintf(stderr, "Active buffer not available\n");
            return cudaErrorInvalidValue;
        }
        
        // Copy to pinned buffer
        memcpy(active_buffer, host_ptr, size);
        
        // Async copy to device
        cudaError_t err = cudaMemcpyAsync(
            device_ptr,
            active_buffer,
            size,
            cudaMemcpyHostToDevice,
            active_stream
        );
        
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaMemcpyAsync failed: %s\n", 
                    cudaGetErrorString(err));
            return err;
        }
        
        // Record event
        err = cudaEventRecord(active_event, active_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaEventRecord failed: %s\n", 
                    cudaGetErrorString(err));
            return err;
        }
        
        return cudaSuccess;
    }
    
    /**
     * Wait for a specific prefetch task to complete.
     * 
     * @param task_id Task ID to wait for
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t wait_for_task(int task_id) {
        // This is a simplified implementation
        // In production, you'd track tasks by ID
        return cudaDeviceSynchronize();
    }
    
    /**
     * Get active buffer for double buffering.
     * 
     * @return Pointer to active pinned buffer
     */
    void* get_active_buffer() {
        return using_buffer_a ? buffer_a : buffer_b;
    }
    
    /**
     * Get active stream for double buffering.
     * 
     * @return CUDA stream handle
     */
    cudaStream_t get_active_stream() {
        return using_buffer_a ? stream_a : stream_b;
    }
    
    /**
     * Get active event for double buffering.
     * 
     * @return CUDA event handle
     */
    cudaEvent_t get_active_event() {
        return using_buffer_a ? event_a : event_b;
    }
    
    /**
     * Swap buffers for double buffering.
     */
    void swap_buffers() {
        using_buffer_a = !using_buffer_a;
    }
    
    /**
     * Check if buffer A is active.
     * 
     * @return true if buffer A is active
     */
    bool is_buffer_a_active() const {
        return using_buffer_a;
    }
    
    /**
     * Get buffer size.
     * 
     * @return Buffer size in bytes
     */
    size_t get_buffer_size() const {
        return buffer_size;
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
     * Check if manager is running.
     * 
     * @return true if running
     */
    bool is_running() const {
        return running;
    }
};

// ============================================================================
// Global prefetch manager instance
// ============================================================================
static CudaAsyncPrefetch* g_prefetch_manager = nullptr;

// ============================================================================
// C API Functions
// ============================================================================

/**
 * Initialize global prefetch manager.
 * 
 * @param max_buffer_size Maximum buffer size in bytes (default: 100MB)
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_prefetch_init(size_t max_buffer_size) {
    if (g_prefetch_manager) {
        delete g_prefetch_manager;
    }
    g_prefetch_manager = new CudaAsyncPrefetch(max_buffer_size);
    return cudaSuccess;
}

/**
 * Initialize global prefetch manager with device specification.
 * 
 * @param max_buffer_size Maximum buffer size in bytes
 * @param device_id CUDA device ID
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_prefetch_init_with_device(size_t max_buffer_size, int device_id) {
    if (g_prefetch_manager) {
        delete g_prefetch_manager;
    }
    g_prefetch_manager = new CudaAsyncPrefetch(max_buffer_size, device_id);
    return cudaSuccess;
}

/**
 * Queue async prefetch.
 * 
 * @param host_ptr Source host pointer
 * @param device_ptr Destination device pointer
 * @param size Size in bytes
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_prefetch_async(void* host_ptr, void* device_ptr, size_t size) {
    if (!g_prefetch_manager) {
        return cudaErrorInvalidValue;
    }
    return g_prefetch_manager->prefetch(host_ptr, device_ptr, size);
}

/**
 * Queue async prefetch with stream.
 * 
 * @param host_ptr Source host pointer
 * @param device_ptr Destination device pointer
 * @param size Size in bytes
 * @param stream CUDA stream to use
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_prefetch_async_with_stream(
    void* host_ptr, void* device_ptr, size_t size, cudaStream_t stream
) {
    if (!g_prefetch_manager) {
        return cudaErrorInvalidValue;
    }
    return g_prefetch_manager->prefetch(host_ptr, device_ptr, size, stream);
}

/**
 * Queue async prefetch using internal pinned buffer.
 * 
 * @param host_ptr Source host pointer
 * @param device_ptr Destination device pointer
 * @param size Size in bytes
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_prefetch_via_buffer(void* host_ptr, void* device_ptr, size_t size) {
    if (!g_prefetch_manager) {
        return cudaErrorInvalidValue;
    }
    return g_prefetch_manager->prefetch_via_buffer(host_ptr, device_ptr, size);
}

/**
 * Get active pinned buffer.
 * 
 * @return Pointer to active pinned buffer, or NULL if not initialized
 */
EXPORT void* cuda_prefetch_get_active_buffer() {
    if (!g_prefetch_manager) {
        return nullptr;
    }
    return g_prefetch_manager->get_active_buffer();
}

/**
 * Get active stream.
 * 
 * @return CUDA stream handle, or NULL if not initialized
 */
EXPORT cudaStream_t cuda_prefetch_get_active_stream() {
    if (!g_prefetch_manager) {
        return nullptr;
    }
    return g_prefetch_manager->get_active_stream();
}

/**
 * Get active event.
 * 
 * @return CUDA event handle, or NULL if not initialized
 */
EXPORT cudaEvent_t cuda_prefetch_get_active_event() {
    if (!g_prefetch_manager) {
        return nullptr;
    }
    return g_prefetch_manager->get_active_event();
}

/**
 * Swap buffers for double buffering.
 */
EXPORT void cuda_prefetch_swap_buffers() {
    if (g_prefetch_manager) {
        g_prefetch_manager->swap_buffers();
    }
}

/**
 * Check if buffer A is active.
 * 
 * @return 1 if buffer A is active, 0 otherwise
 */
EXPORT int cuda_prefetch_is_buffer_a_active() {
    if (!g_prefetch_manager) {
        return 0;
    }
    return g_prefetch_manager->is_buffer_a_active() ? 1 : 0;
}

/**
 * Get buffer size.
 * 
 * @return Buffer size in bytes, or 0 if not initialized
 */
EXPORT size_t cuda_prefetch_get_buffer_size() {
    if (!g_prefetch_manager) {
        return 0;
    }
    return g_prefetch_manager->get_buffer_size();
}

/**
 * Wait for prefetch task to complete.
 * 
 * @param task_id Task ID to wait for
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_prefetch_wait_for_task(int task_id) {
    if (!g_prefetch_manager) {
        return cudaErrorInvalidValue;
    }
    return g_prefetch_manager->wait_for_task(task_id);
}

/**
 * Destroy global prefetch manager.
 * 
 * @return cudaSuccess on success
 */
EXPORT cudaError_t cuda_prefetch_destroy() {
    if (g_prefetch_manager) {
        g_prefetch_manager->destroy();
        delete g_prefetch_manager;
        g_prefetch_manager = nullptr;
    }
    return cudaSuccess;
}

/**
 * Allocate pinned host memory.
 * 
 * @param size_bytes Size in bytes
 * @return Pointer to allocated memory, or NULL on error
 */
EXPORT void* cuda_malloc_pinned(size_t size_bytes) {
    void* ptr = nullptr;
    cudaError_t err = cudaMallocHost(&ptr, size_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMallocHost failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    return ptr;
}

/**
 * Free pinned host memory.
 * 
 * @param ptr Pointer to free
 * @return cudaSuccess on success
 */
EXPORT cudaError_t cuda_free_pinned(void* ptr) {
    if (ptr) {
        return cudaFreeHost(ptr);
    }
    return cudaSuccess;
}

/**
 * Async memcpy host to device.
 * 
 * @param dst Destination device pointer
 * @param src Source host pointer
 * @param size_bytes Size in bytes
 * @param stream CUDA stream
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_memcpy_async_h2d(
    void* dst, const void* src, size_t size_bytes, cudaStream_t stream
) {
    cudaError_t err;
    if (stream) {
        err = cudaMemcpyAsync(dst, src, size_bytes, cudaMemcpyHostToDevice, stream);
    } else {
        err = cudaMemcpyAsync(dst, src, size_bytes, cudaMemcpyHostToDevice, 0);
    }
    
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemcpyAsync H2D failed: %s\n", cudaGetErrorString(err));
    }
    
    return err;
}

/**
 * Async memcpy device to host.
 * 
 * @param dst Destination host pointer
 * @param src Source device pointer
 * @param size_bytes Size in bytes
 * @param stream CUDA stream
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_memcpy_async_d2h(
    void* dst, const void* src, size_t size_bytes, cudaStream_t stream
) {
    cudaError_t err;
    if (stream) {
        err = cudaMemcpyAsync(dst, src, size_bytes, cudaMemcpyDeviceToHost, stream);
    } else {
        err = cudaMemcpyAsync(dst, src, size_bytes, cudaMemcpyDeviceToHost, 0);
    }
    
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemcpyAsync D2H failed: %s\n", cudaGetErrorString(err));
    }
    
    return err;
}

#ifdef __cplusplus
}
#endif
