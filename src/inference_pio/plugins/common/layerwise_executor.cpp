/**
 * =============================================================================
 * LAYERWISE_EXECUTOR.CPP - Execução Layer-by-Layer para Economia de Memória
 * =============================================================================
 *
 * Implementação do executor layer-by-layer com cache em disco.
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#include "layerwise_executor.h"
#include "tensor.h"
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <queue>

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#include <setupapi.h>
#include <ntddstor.h>
#include <direct.h>
#pragma comment(lib, "setupapi.lib")
#define PATH_SEPARATOR "\\"
#define MKDIR(path) _mkdir(path)
#else
  #include <sys/stat.h>
  #include <sys/mman.h>
  #include <fcntl.h>
  #include <unistd.h>
  #define PATH_SEPARATOR "/"
  #define MKDIR(path) mkdir(path, 0755)
#endif

/* ============================================================================
 * INTERNAL STRUCTURES
 * ============================================================================ */

/**
 * Cached layer data.
 */
struct CachedLayer {
    int layer_idx;
    std::vector<float> weights;
    std::vector<float> bias;
    std::vector<int> weight_shape;
    size_t memory_bytes;
    std::chrono::steady_clock::time_point last_access;
};

/**
 * Layer configuration implementation.
 */
struct LayerConfig {
    int layer_idx;
    std::vector<float> weights;
    std::vector<float> bias;
    std::vector<int> weight_shape;
    LayerFunction layer_fn;
    void* user_data;
};

/**
 * Layerwise Executor implementation.
 */
struct LayerwiseExecutor {
    std::string cache_directory;
    std::unordered_map<int, CachedLayer> cache;
    std::vector<int> lru_order;  // LRU: front = least recently used
    int max_cached_layers;
    ExecutorStats stats;
    std::mutex mtx;

    // Async prefetch fields
    std::thread prefetch_thread;
    std::atomic<int> next_layer_to_prefetch;
    std::atomic<bool> prefetch_active;
    std::mutex prefetch_mutex;
    std::condition_variable prefetch_cv;
    std::unordered_map<int, CachedLayer*> prefetch_buffer;
    AsyncPrefetchConfig prefetch_config;
    bool async_prefetch_initialized;

    LayerwiseExecutor(const char* cache_dir)
        : cache_directory(cache_dir), max_cached_layers(2),
          next_layer_to_prefetch(0), prefetch_active(false),
          async_prefetch_initialized(false) {
        std::memset(&stats, 0, sizeof(ExecutorStats));

        // Initialize prefetch config with defaults
        prefetch_config.prefetch_buffer_size = 2;
        prefetch_config.prefetch_ahead = 1;
        prefetch_config.use_async_prefetch = true;
        prefetch_config.max_prefetch_memory = 512 * 1024 * 1024;  // 512MB

        // Create cache directory if it doesn't exist
        create_cache_directory();
    }

    void create_cache_directory() {
#ifdef _WIN32
        MKDIR(cache_directory.c_str());
#else
        MKDIR(cache_directory.c_str());
#endif
    }

    std::string get_layer_path(int layer_idx) {
        std::ostringstream oss;
        oss << cache_directory << PATH_SEPARATOR << "layer_" 
            << std::setfill('0') << std::setw(4) << layer_idx << ".bin";
        return oss.str();
    }
};

/* ============================================================================
 * LAYER CONFIG API IMPLEMENTATION
 * ============================================================================ */

EXPORT LayerConfig* layer_config_create(void) {
    return new LayerConfig();
}

EXPORT void layer_config_destroy(LayerConfig* config) {
    delete config;
}

EXPORT int layer_config_set_weights(
    LayerConfig* config,
    float* weight_data,
    int* weight_shape,
    int weight_ndim,
    float* bias_data,
    int bias_size
) {
    if (!config || !weight_data || !weight_shape || weight_ndim <= 0) {
        return -1;
    }

    size_t weight_size = 1;
    for (int i = 0; i < weight_ndim; i++) {
        weight_size *= weight_shape[i];
    }

    config->weights = std::vector<float>(weight_data, weight_data + weight_size);
    config->weight_shape = std::vector<int>(weight_shape, weight_shape + weight_ndim);

    if (bias_data && bias_size > 0) {
        config->bias = std::vector<float>(bias_data, bias_data + bias_size);
    }

    return 0;
}

EXPORT int layer_config_set_function(
    LayerConfig* config,
    LayerFunction fn,
    void* user_data
) {
    if (!config || !fn) {
        return -1;
    }

    config->layer_fn = fn;
    config->user_data = user_data;
    return 0;
}

EXPORT void layer_config_set_index(LayerConfig* config, int layer_idx) {
    if (config) {
        config->layer_idx = layer_idx;
    }
}

EXPORT int layer_config_get_index(LayerConfig* config) {
    if (!config) {
        return -1;
    }
    return config->layer_idx;
}

/* ============================================================================
 * CORE API IMPLEMENTATION
 * ============================================================================ */

EXPORT LayerwiseExecutor* layerwise_executor_create(const char* cache_directory) {
    if (!cache_directory) {
        return nullptr;
    }
    return new LayerwiseExecutor(cache_directory);
}

EXPORT void layerwise_executor_destroy(LayerwiseExecutor* executor) {
    delete executor;
}

EXPORT Tensor* layerwise_executor_execute_layer(
    LayerwiseExecutor* executor,
    int layer_idx,
    Tensor* input,
    LayerConfig* config
) {
    if (!executor || !input || !config) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);

    auto start = std::chrono::high_resolution_clock::now();

    // Update LRU
    auto it = executor->cache.find(layer_idx);
    if (it != executor->cache.end()) {
        // Move to back (most recently used)
        executor->lru_order.erase(
            std::find(executor->lru_order.begin(), executor->lru_order.end(), layer_idx)
        );
        executor->lru_order.push_back(layer_idx);
        it->second.last_access = std::chrono::steady_clock::now();
        executor->stats.cache_hits++;
    } else {
        executor->stats.cache_misses++;
    }

    // Execute layer function if provided
    if (config->layer_fn) {
        Tensor* output = config->layer_fn(config->user_data, input);
        
        auto end = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
        
        executor->stats.total_layers_executed++;
        
        // Update average time
        double total_time = executor->stats.avg_layer_time_ms * (executor->stats.total_layers_executed - 1);
        executor->stats.avg_layer_time_ms = (total_time + elapsed_ms) / executor->stats.total_layers_executed;
        
        return output;
    }

    // Fallback: simple linear transformation if weights are available
    if (config->weights.empty()) {
        return nullptr;  // No function or weights available
    }

    // Simple matrix multiplication fallback
    // Input: [batch, in_features]
    // Weight: [out_features, in_features]
    // Output: [batch, out_features]

    int batch = input->shape[0];
    int in_features = input->size / batch;
    int out_features = config->weights.size() / in_features;

    // Create output tensor with new shape
    int output_shape[2] = {batch, out_features};
    Tensor* output = create_tensor(output_shape, 2, -1);  // CPU tensor
    if (!output) {
        return nullptr;
    }

    // Matrix multiplication: output = input @ weight^T + bias
    std::fill(output->data, output->data + output->size, 0.0f);

    for (int b = 0; b < batch; b++) {
        for (int out = 0; out < out_features; out++) {
            float sum = config->bias.empty() ? 0.0f : config->bias[out];
            for (int in = 0; in < in_features; in++) {
                sum += input->data[b * in_features + in] * 
                       config->weights[out * in_features + in];
            }
            output->data[b * out_features + out] = sum;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    executor->stats.total_layers_executed++;
    
    double total_time = executor->stats.avg_layer_time_ms * (executor->stats.total_layers_executed - 1);
    executor->stats.avg_layer_time_ms = (total_time + elapsed_ms) / executor->stats.total_layers_executed;

    return output;
}

EXPORT int layerwise_executor_load_layer_from_disk(
    LayerwiseExecutor* executor,
    int layer_idx,
    LayerConfig* config
) {
    if (!executor || !config) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);

    std::string path = executor->get_layer_path(layer_idx);
    
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return -1;  // File not found
    }

    // Read header
    int ndim, bias_size;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(int));
    file.read(reinterpret_cast<char*>(&bias_size), sizeof(int));

    std::vector<int> shape(ndim);
    file.read(reinterpret_cast<char*>(shape.data()), ndim * sizeof(int));

    size_t weight_size = 1;
    for (int i = 0; i < ndim; i++) {
        weight_size *= shape[i];
    }

    // Read weights
    std::vector<float> weights(weight_size);
    file.read(reinterpret_cast<char*>(weights.data()), weight_size * sizeof(float));

    // Read bias if present
    std::vector<float> bias;
    if (bias_size > 0) {
        bias.resize(bias_size);
        file.read(reinterpret_cast<char*>(bias.data()), bias_size * sizeof(float));
    }

    file.close();

    // Set config
    config->weights = weights;
    config->bias = bias;
    config->weight_shape = shape;
    config->layer_idx = layer_idx;

    executor->stats.disk_loads++;

    return 0;
}

EXPORT int layerwise_executor_save_layer_to_disk(
    LayerwiseExecutor* executor,
    int layer_idx,
    LayerConfig* config
) {
    if (!executor || !config) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);

    std::string path = executor->get_layer_path(layer_idx);
    
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return -1;
    }

    // Write header
    int ndim = static_cast<int>(config->weight_shape.size());
    int bias_size = static_cast<int>(config->bias.size());
    
    file.write(reinterpret_cast<const char*>(&ndim), sizeof(int));
    file.write(reinterpret_cast<const char*>(&bias_size), sizeof(int));
    file.write(reinterpret_cast<const char*>(config->weight_shape.data()), ndim * sizeof(int));

    // Write weights
    file.write(reinterpret_cast<const char*>(config->weights.data()), 
               config->weights.size() * sizeof(float));

    // Write bias if present
    if (!config->bias.empty()) {
        file.write(reinterpret_cast<const char*>(config->bias.data()), 
                   config->bias.size() * sizeof(float));
    }

    file.close();

    executor->stats.disk_saves++;

    return 0;
}

EXPORT Tensor* layerwise_executor_execute_layerwise(
    LayerwiseExecutor* executor,
    Tensor* input_ids,
    LayerConfig** layers,
    int num_layers
) {
    if (!executor || !input_ids || !layers || num_layers <= 0) {
        return nullptr;
    }

    Tensor* current = input_ids;
    Tensor* next = nullptr;

    for (int i = 0; i < num_layers; i++) {
        // Prefetch next layer if available
        if (i + 1 < num_layers) {
            layerwise_executor_prefetch_layer(executor, i + 1);
        }

        // Execute current layer
        next = layerwise_executor_execute_layer(executor, i, current, layers[i]);
        
        if (!next) {
            return nullptr;  // Error in layer execution
        }

        // Free previous tensor if not input
        if (current != input_ids) {
            free_tensor(current);
        }

        current = next;
    }

    return current;
}

EXPORT bool layerwise_executor_is_layer_cached(
    LayerwiseExecutor* executor,
    int layer_idx
) {
    if (!executor) {
        return false;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);
    return executor->cache.find(layer_idx) != executor->cache.end();
}

EXPORT int layerwise_executor_evict_layer(
    LayerwiseExecutor* executor,
    int layer_idx
) {
    if (!executor) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);

    auto it = executor->cache.find(layer_idx);
    if (it == executor->cache.end()) {
        return -1;  // Not found
    }

    executor->lru_order.erase(
        std::find(executor->lru_order.begin(), executor->lru_order.end(), layer_idx)
    );
    
    executor->stats.total_memory_bytes -= it->second.memory_bytes;
    executor->cache.erase(it);

    return 0;
}

EXPORT void layerwise_executor_clear_cache(LayerwiseExecutor* executor) {
    if (!executor) {
        return;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);
    executor->cache.clear();
    executor->lru_order.clear();
    executor->stats.total_memory_bytes = 0;
}

EXPORT ExecutorStats layerwise_executor_get_stats(LayerwiseExecutor* executor) {
    if (!executor) {
        ExecutorStats empty;
        std::memset(&empty, 0, sizeof(ExecutorStats));
        return empty;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);
    executor->stats.current_cached_layers = executor->cache.size();
    return executor->stats;
}

EXPORT void layerwise_executor_set_max_cached_layers(
    LayerwiseExecutor* executor,
    int max_layers
) {
    if (!executor || max_layers <= 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(executor->mtx);

    executor->max_cached_layers = max_layers;

    // Evict layers if necessary
    while (static_cast<int>(executor->cache.size()) > max_layers) {
        if (executor->lru_order.empty()) {
            break;
        }

        int lru_idx = executor->lru_order.front();
        executor->lru_order.erase(executor->lru_order.begin());

        auto it = executor->cache.find(lru_idx);
        if (it != executor->cache.end()) {
            executor->stats.total_memory_bytes -= it->second.memory_bytes;
            executor->cache.erase(it);
        }
    }
}

EXPORT int layerwise_executor_prefetch_layer(
    LayerwiseExecutor* executor,
    int layer_idx
) {
    if (!executor) {
        return -1;
    }

    // For now, just check if layer is cached
    // In a real implementation, this would load asynchronously
    std::lock_guard<std::mutex> lock(executor->mtx);
    
    if (executor->cache.find(layer_idx) != executor->cache.end()) {
        return 0;  // Already cached
    }

    // Check if file exists
    std::string path = executor->get_layer_path(layer_idx);
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return -1;  // File doesn't exist
    }

    // File exists, could be loaded here in async implementation
    file.close();
    return 0;
}

/* ============================================================================
 * ASYNC PREFETCH IMPLEMENTATIONS
 * ============================================================================ */

/**
 * Internal function to load layer from disk.
 */
static CachedLayer* load_layer_from_disk_internal(LayerwiseExecutor* executor, int layer_idx) {
    if (!executor) {
        return nullptr;
    }

    std::string path = executor->get_layer_path(layer_idx);
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return nullptr;
    }

    // Read header
    int ndim, bias_size;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(int));
    file.read(reinterpret_cast<char*>(&bias_size), sizeof(int));

    std::vector<int> shape(ndim);
    file.read(reinterpret_cast<char*>(shape.data()), ndim * sizeof(int));

    size_t weight_size = 1;
    for (int i = 0; i < ndim; i++) {
        weight_size *= shape[i];
    }

    // Read weights
    std::vector<float> weights(weight_size);
    file.read(reinterpret_cast<char*>(weights.data()), weight_size * sizeof(float));

    // Read bias if present
    std::vector<float> bias;
    if (bias_size > 0) {
        bias.resize(bias_size);
        file.read(reinterpret_cast<char*>(bias.data()), bias_size * sizeof(float));
    }

    file.close();

    // Create cached layer
    CachedLayer* cached = new CachedLayer();
    cached->layer_idx = layer_idx;
    cached->weights = weights;
    cached->bias = bias;
    cached->weight_shape = shape;
    cached->memory_bytes = weights.size() * sizeof(float) + bias.size() * sizeof(float);
    cached->last_access = std::chrono::steady_clock::now();

    return cached;
}

/**
 * Start async prefetch thread.
 */
EXPORT int layerwise_executor_start_async_prefetch(
    LayerwiseExecutor* executor,
    AsyncPrefetchConfig* config
) {
    if (!executor) {
        return -1;
    }

    // Stop existing prefetch if running
    if (executor->prefetch_active) {
        layerwise_executor_stop_async_prefetch(executor);
    }

    // Update config if provided
    if (config) {
        executor->prefetch_config = *config;
    }

    // Start prefetch thread
    executor->prefetch_active = true;
    executor->next_layer_to_prefetch = 0;
    executor->async_prefetch_initialized = true;

    executor->prefetch_thread = std::thread([executor]() {
        while (executor->prefetch_active) {
            int layer_to_fetch = executor->next_layer_to_prefetch.load();

            // Check if already in prefetch buffer or cache
            bool in_buffer = false;
            {
                std::lock_guard<std::mutex> lock(executor->prefetch_mutex);
                in_buffer = (executor->prefetch_buffer.find(layer_to_fetch) != 
                            executor->prefetch_buffer.end());
            }

            if (!in_buffer) {
                auto start = std::chrono::high_resolution_clock::now();

                // Load layer from disk
                CachedLayer* layer_data = load_layer_from_disk_internal(executor, layer_to_fetch);

                if (layer_data) {
                    std::lock_guard<std::mutex> lock(executor->prefetch_mutex);

                    // Evict oldest if buffer is full
                    if (executor->prefetch_buffer.size() >= 
                        static_cast<size_t>(executor->prefetch_config.prefetch_buffer_size)) {
                        
                        // Simple FIFO eviction
                        auto it = executor->prefetch_buffer.begin();
                        delete it->second;
                        executor->prefetch_buffer.erase(it);
                    }

                    executor->prefetch_buffer[layer_to_fetch] = layer_data;
                    executor->stats.prefetch_hits++;
                } else {
                    executor->stats.prefetch_misses++;
                }

                auto end = std::chrono::high_resolution_clock::now();
                double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

                // Update average prefetch time
                double total_time = executor->stats.avg_prefetch_time_ms * 
                                   (executor->stats.prefetch_hits + executor->stats.prefetch_misses - 1);
                executor->stats.avg_prefetch_time_ms = (total_time + elapsed_ms) / 
                                                      (executor->stats.prefetch_hits + executor->stats.prefetch_misses);
            }

            // Wait for next layer request
            std::unique_lock<std::mutex> lock(executor->prefetch_mutex);
            executor->prefetch_cv.wait_for(lock, std::chrono::milliseconds(10));
        }

        // Cleanup: delete all prefetched layers
        for (auto& pair : executor->prefetch_buffer) {
            delete pair.second;
        }
        executor->prefetch_buffer.clear();
    });

    executor->stats.prefetch_active = 1;
    return 0;
}

/**
 * Stop async prefetch thread.
 */
EXPORT int layerwise_executor_stop_async_prefetch(LayerwiseExecutor* executor) {
    if (!executor || !executor->prefetch_active) {
        return -1;
    }

    // Signal thread to stop
    executor->prefetch_active = false;
    executor->prefetch_cv.notify_all();

    // Join thread
    if (executor->prefetch_thread.joinable()) {
        executor->prefetch_thread.join();
    }

    executor->stats.prefetch_active = 0;
    executor->async_prefetch_initialized = false;
    return 0;
}

/**
 * Set prefetch buffer size.
 */
EXPORT void layerwise_executor_set_prefetch_buffer_size(
    LayerwiseExecutor* executor,
    int buffer_size
) {
    if (!executor || buffer_size <= 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(executor->prefetch_mutex);
    executor->prefetch_config.prefetch_buffer_size = buffer_size;

    // Evict layers if necessary
    while (static_cast<int>(executor->prefetch_buffer.size()) > buffer_size) {
        auto it = executor->prefetch_buffer.begin();
        delete it->second;
        executor->prefetch_buffer.erase(it);
    }
}

/**
 * Get prefetch statistics.
 */
EXPORT ExecutorStats layerwise_executor_get_prefetch_stats(LayerwiseExecutor* executor) {
    if (!executor) {
        ExecutorStats empty;
        std::memset(&empty, 0, sizeof(ExecutorStats));
        return empty;
    }

    std::lock_guard<std::mutex> lock(executor->prefetch_mutex);
    
    ExecutorStats stats;
    std::memset(&stats, 0, sizeof(ExecutorStats));
    
    stats.prefetch_hits = executor->stats.prefetch_hits;
    stats.prefetch_misses = executor->stats.prefetch_misses;
    stats.prefetch_active = executor->stats.prefetch_active;
    stats.avg_prefetch_time_ms = executor->stats.avg_prefetch_time_ms;
    stats.current_cached_layers = executor->prefetch_buffer.size();
    
    return stats;
}

/**
 * Check if layer is in prefetch buffer.
 */
EXPORT bool layerwise_executor_is_layer_in_prefetch_buffer(
    LayerwiseExecutor* executor,
    int layer_idx
) {
    if (!executor) {
        return false;
    }

    std::lock_guard<std::mutex> lock(executor->prefetch_mutex);
    return executor->prefetch_buffer.find(layer_idx) != executor->prefetch_buffer.end();
}

/* ============================================================================
 * SSD DETECTION IMPLEMENTATIONS
 * ============================================================================ */

#ifdef _WIN32

/**
 * Check if directory is on SSD.
 */
static bool is_ssd_directory_internal(const std::string& path) {
    // Extract drive letter
    char drive_letter = path[0];
    if (drive_letter < 'A' || drive_letter > 'Z') {
        drive_letter = static_cast<char>(toupper(drive_letter));
    }

    std::string device_path = "\\\\.\\" + std::string(1, drive_letter) + ":";
    HANDLE hDevice = CreateFileA(
        device_path.c_str(),
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_EXISTING,
        0,
        NULL
    );

    if (hDevice == INVALID_HANDLE_VALUE) {
        // Fallback: check path name
        return path.find("nvme") != std::string::npos ||
               path.find("ssd") != std::string::npos;
    }

    STORAGE_PROPERTY_QUERY query = {};
    query.PropertyId = StorageDeviceProperty;
    query.QueryType = PropertyStandardQuery;

    STORAGE_DEVICE_DESCRIPTOR descriptor;
    DWORD bytesReturned;

    BOOL result = DeviceIoControl(
        hDevice,
        IOCTL_STORAGE_QUERY_PROPERTY,
        &query,
        sizeof(query),
        &descriptor,
        sizeof(descriptor),
        &bytesReturned,
        NULL
    );

    CloseHandle(hDevice);

    if (result) {
        // RemovableMedia == false typically indicates SSD (simplified check)
        // MediaRotationalRate field may not be available in all Windows versions
        return !descriptor.RemovableMedia;
    }

    // Fallback
    return path.find("nvme") != std::string::npos ||
           path.find("ssd") != std::string::npos;
}

#else

/**
 * Check if directory is on SSD (Linux).
 */
static bool is_ssd_directory_internal(const std::string& path) {
    // Fallback: check path name
    return path.find("nvme") != std::string::npos ||
           path.find("ssd") != std::string::npos;
}

#endif

/**
 * Get optimal cache directory.
 */
EXPORT int layerwise_executor_get_optimal_cache_dir(char* buffer, int buffer_size) {
    if (!buffer || buffer_size < 260) {
        return -1;
    }

    // Candidate directories in priority order
    std::vector<std::string> candidates = {
        "./layer_cache_nvme",      // NVMe (if exists)
        "./layer_cache_ssd",       // SSD
        "./layer_cache",           // Default
        "./cache/layers"           // Alternative
    };

    for (const auto& dir : candidates) {
        if (is_ssd_directory_internal(dir)) {
            if (static_cast<int>(dir.size()) < buffer_size) {
                std::strcpy(buffer, dir.c_str());
                return 0;
            }
        }
    }

    // Fallback
    const char* fallback = "./layer_cache_ssd";
    if (std::strlen(fallback) < static_cast<size_t>(buffer_size)) {
        std::strcpy(buffer, fallback);
        return 0;
    }

    return -1;
}
