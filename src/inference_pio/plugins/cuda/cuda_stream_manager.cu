/**
 * CUDA Stream Manager for Optimized Synchronization
 * 
 * Reduces sync points by:
 * 1. Using non-blocking streams
 * 2. Batch operations before sync
 * 3. Async memory transfers
 * 
 * Author: Inference-PIO Team
 * License: MIT
 */

#include <cuda_runtime.h>
#include <vector>
#include <memory>
#include <cstdio>

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * CUDA Stream Manager class for managing multiple CUDA streams.
 * 
 * Features:
 * - Non-blocking streams for async operations
 * - Round-robin stream allocation
 * - Batch synchronization
 * - Event-based async sync tracking
 */
class CudaStreamManager {
private:
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> events;
    int current_stream;
    int num_streams;
    bool initialized;
    int device_id;
    
public:
    /**
     * Constructor - initializes stream manager with default 4 streams.
     */
    CudaStreamManager(int num_streams = 4) 
        : current_stream(0), num_streams(num_streams), initialized(false), device_id(-1) {
    }
    
    /**
     * Destructor - cleans up all streams and events.
     */
    ~CudaStreamManager() {
        destroy();
    }
    
    /**
     * Initialize the stream manager with specified number of streams.
     * 
     * @param num_streams Number of CUDA streams to create (default: 4)
     * @param device_id CUDA device ID (default: -1 for current device)
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t initialize(int num_streams = 4, int device_id = -1) {
        if (initialized) {
            return cudaSuccess;
        }
        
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
        
        this->num_streams = num_streams;
        streams.resize(num_streams);
        events.resize(num_streams);
        
        // Create non-blocking streams for async operations
        for (int i = 0; i < num_streams; i++) {
            cudaError_t err = cudaStreamCreateWithFlags(
                &streams[i], 
                cudaStreamNonBlocking
            );
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaStreamCreateWithFlags failed for stream %d: %s\n", 
                        i, cudaGetErrorString(err));
                destroy();
                return err;
            }
            
            // Create event for each stream
            err = cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming);
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaEventCreate failed for event %d: %s\n", 
                        i, cudaGetErrorString(err));
                destroy();
                return err;
            }
        }
        
        current_stream = 0;
        initialized = true;
        
        fprintf(stderr, "[CUDA Stream Manager] Initialized %d streams on device %d\n", 
                num_streams, this->device_id);
        
        return cudaSuccess;
    }
    
    /**
     * Destroy all streams and events.
     * 
     * @return cudaSuccess on success
     */
    cudaError_t destroy() {
        if (!initialized) {
            return cudaSuccess;
        }
        
        // Destroy all events first
        for (size_t i = 0; i < events.size(); i++) {
            if (events[i] != nullptr) {
                cudaEventDestroy(events[i]);
                events[i] = nullptr;
            }
        }
        events.clear();
        
        // Destroy all streams
        for (size_t i = 0; i < streams.size(); i++) {
            if (streams[i] != nullptr) {
                cudaStreamDestroy(streams[i]);
                streams[i] = nullptr;
            }
        }
        streams.clear();
        
        initialized = false;
        current_stream = 0;
        
        fprintf(stderr, "[CUDA Stream Manager] Destroyed\n");
        
        return cudaSuccess;
    }
    
    /**
     * Get next stream using round-robin allocation.
     * 
     * @return CUDA stream handle
     */
    cudaStream_t get_next_stream() {
        if (!initialized || streams.empty()) {
            return 0;
        }
        
        cudaStream_t stream = streams[current_stream];
        current_stream = (current_stream + 1) % num_streams;
        return stream;
    }
    
    /**
     * Get stream by index.
     * 
     * @param index Stream index
     * @return CUDA stream handle
     */
    cudaStream_t get_stream(int index) {
        if (!initialized || streams.empty()) {
            return 0;
        }
        return streams[index % num_streams];
    }
    
    /**
     * Get event by index.
     * 
     * @param index Event index
     * @return CUDA event handle
     */
    cudaEvent_t get_event(int index) {
        if (!initialized || events.empty()) {
            return 0;
        }
        return events[index % num_streams];
    }
    
    /**
     * Batch sync - synchronize all streams at once.
     * 
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t sync_all() {
        if (!initialized) {
            return cudaErrorInvalidValue;
        }
        
        for (size_t i = 0; i < streams.size(); i++) {
            cudaError_t err = cudaStreamSynchronize(streams[i]);
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaStreamSynchronize failed for stream %zu: %s\n", 
                        i, cudaGetErrorString(err));
                return err;
            }
        }
        
        return cudaSuccess;
    }
    
    /**
     * Async sync - record event without blocking.
     * 
     * @param event Output event handle
     * @param stream_index Stream index to record event on
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t async_sync(cudaEvent_t& event, int stream_index = -1) {
        if (!initialized) {
            return cudaErrorInvalidValue;
        }
        
        cudaStream_t stream;
        if (stream_index >= 0) {
            stream = get_stream(stream_index);
        } else {
            stream = get_next_stream();
        }
        
        if (stream == nullptr) {
            return cudaErrorInvalidValue;
        }
        
        // Use existing event
        event = events[current_stream];
        
        cudaError_t err = cudaEventRecord(event, stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaEventRecord failed: %s\n", cudaGetErrorString(err));
        }
        
        return err;
    }
    
    /**
     * Check if sync is complete (non-blocking).
     * 
     * @param event Event to check
     * @return cudaSuccess if complete, cudaErrorrNotReady otherwise
     */
    cudaError_t check_sync(cudaEvent_t event) {
        if (event == nullptr) {
            return cudaErrorInvalidValue;
        }
        return cudaEventQuery(event);
    }
    
    /**
     * Wait for event to complete (blocking).
     * 
     * @param event Event to wait for
     * @return cudaSuccess on success, error code otherwise
     */
    cudaError_t wait_for_event(cudaEvent_t event) {
        if (event == nullptr) {
            return cudaErrorInvalidValue;
        }
        return cudaEventSynchronize(event);
    }
    
    /**
     * Get number of streams.
     * 
     * @return Number of streams
     */
    int get_num_streams() const {
        return num_streams;
    }
    
    /**
     * Check if manager is initialized.
     * 
     * @return true if initialized
     */
    bool is_initialized() const {
        return initialized;
    }
    
    /**
     * Get current device ID.
     * 
     * @return Device ID
     */
    int get_device_id() const {
        return device_id;
    }
};

// ============================================================================
// Global stream manager instance
// ============================================================================
static CudaStreamManager* g_stream_manager = nullptr;

// ============================================================================
// C API Functions
// ============================================================================

/**
 * Initialize global stream manager.
 * 
 * @param num_streams Number of streams to create (default: 4)
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_stream_manager_init(int num_streams) {
    if (g_stream_manager) {
        delete g_stream_manager;
    }
    g_stream_manager = new CudaStreamManager(num_streams);
    
    cudaError_t err = g_stream_manager->initialize(num_streams);
    if (err != cudaSuccess) {
        delete g_stream_manager;
        g_stream_manager = nullptr;
    }
    
    return err;
}

/**
 * Initialize global stream manager with device specification.
 * 
 * @param num_streams Number of streams to create
 * @param device_id CUDA device ID
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_stream_manager_init_with_device(int num_streams, int device_id) {
    if (g_stream_manager) {
        delete g_stream_manager;
    }
    g_stream_manager = new CudaStreamManager(num_streams);
    
    cudaError_t err = g_stream_manager->initialize(num_streams, device_id);
    if (err != cudaSuccess) {
        delete g_stream_manager;
        g_stream_manager = nullptr;
    }
    
    return err;
}

/**
 * Get next CUDA stream (round-robin).
 * 
 * @return CUDA stream handle, or NULL if not initialized
 */
EXPORT cudaStream_t cuda_get_next_stream() {
    if (!g_stream_manager) {
        return 0;
    }
    return g_stream_manager->get_next_stream();
}

/**
 * Get CUDA stream by index.
 * 
 * @param index Stream index
 * @return CUDA stream handle, or NULL if not initialized
 */
EXPORT cudaStream_t cuda_get_stream(int index) {
    if (!g_stream_manager) {
        return 0;
    }
    return g_stream_manager->get_stream(index);
}

/**
 * Get CUDA event by index.
 * 
 * @param index Event index
 * @return CUDA event handle, or NULL if not initialized
 */
EXPORT cudaEvent_t cuda_get_event(int index) {
    if (!g_stream_manager) {
        return 0;
    }
    return g_stream_manager->get_event(index);
}

/**
 * Batch sync all streams.
 * 
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_sync_all_streams() {
    if (!g_stream_manager) {
        return cudaErrorInvalidValue;
    }
    return g_stream_manager->sync_all();
}

/**
 * Async sync - record event without blocking.
 * 
 * @param stream_index Stream index (-1 for next available)
 * @return CUDA event handle, or NULL on error
 */
EXPORT cudaEvent_t cuda_async_sync(int stream_index) {
    if (!g_stream_manager) {
        return nullptr;
    }
    
    cudaEvent_t event;
    cudaError_t err = g_stream_manager->async_sync(event, stream_index);
    if (err != cudaSuccess) {
        return nullptr;
    }
    
    return event;
}

/**
 * Check if sync is complete (non-blocking).
 *
 * @param event Event to check
 * @return cudaSuccess if complete, cudaErrorrNotReady otherwise
 */
EXPORT cudaError_t cuda_check_sync(cudaEvent_t event) {
    if (!g_stream_manager) {
        return cudaErrorInvalidValue;
    }
    return g_stream_manager->check_sync(event);
}

/**
 * Wait for event to complete (blocking).
 *
 * @param event Event to wait for
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_wait_for_event(cudaEvent_t event) {
    if (!g_stream_manager) {
        return cudaErrorInvalidValue;
    }
    return g_stream_manager->wait_for_event(event);
}

/**
 * Get number of streams.
 * 
 * @return Number of streams, or 0 if not initialized
 */
EXPORT int cuda_get_num_streams() {
    if (!g_stream_manager) {
        return 0;
    }
    return g_stream_manager->get_num_streams();
}

/**
 * Check if stream manager is initialized.
 * 
 * @return 1 if initialized, 0 otherwise
 */
EXPORT int cuda_is_stream_manager_initialized() {
    return g_stream_manager ? g_stream_manager->is_initialized() : 0;
}

/**
 * Get current device ID.
 * 
 * @return Device ID, or -1 if not initialized
 */
EXPORT int cuda_get_device_id() {
    if (!g_stream_manager) {
        return -1;
    }
    return g_stream_manager->get_device_id();
}

/**
 * Destroy global stream manager.
 * 
 * @return cudaSuccess on success
 */
EXPORT cudaError_t cuda_stream_manager_destroy() {
    if (g_stream_manager) {
        g_stream_manager->destroy();
        delete g_stream_manager;
        g_stream_manager = nullptr;
    }
    return cudaSuccess;
}

/**
 * Create a standalone CUDA stream (not managed by stream manager).
 * 
 * @param non_blocking If 1, create non-blocking stream
 * @return CUDA stream handle, or NULL on error
 */
EXPORT cudaStream_t cuda_create_standalone_stream(int non_blocking) {
    cudaStream_t stream;
    cudaError_t err;
    
    if (non_blocking) {
        err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    } else {
        err = cudaStreamCreate(&stream);
    }
    
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaStreamCreate failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    
    return stream;
}

/**
 * Destroy a standalone CUDA stream.
 * 
 * @param stream Stream to destroy
 * @return cudaSuccess on success
 */
EXPORT cudaError_t cuda_destroy_standalone_stream(cudaStream_t stream) {
    if (stream) {
        return cudaStreamDestroy(stream);
    }
    return cudaSuccess;
}

/**
 * Synchronize a standalone CUDA stream.
 * 
 * @param stream Stream to synchronize
 * @return cudaSuccess on success, error code otherwise
 */
EXPORT cudaError_t cuda_synchronize_stream(cudaStream_t stream) {
    if (!stream) {
        return cudaDeviceSynchronize();
    }
    return cudaStreamSynchronize(stream);
}

#ifdef __cplusplus
}
#endif
