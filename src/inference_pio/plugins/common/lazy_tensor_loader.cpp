/**
 * Lazy Tensor Loader - C++ Implementation
 *
 * On-demand tensor loading with LRU eviction:
 * - Load tensors only when accessed
 * - Automatic memory management with LRU eviction
 * - Configurable memory limits
 * - Thread-safe access
 *
 * Features:
 * - Lazy loading (load on first access)
 * - LRU cache eviction
 * - Memory limit enforcement
 * - Statistics tracking
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o liblazy_tensor_loader.dll lazy_tensor_loader.cpp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o liblazy_tensor_loader.so lazy_tensor_loader.cpp -std=c++17
 *
 * Usage from Python:
 *   from inference_pio.plugins.common import lazy_tensor_loader
 *   loader = lazy_tensor_loader.create_lazy_loader(reader, 512)  # 512MB limit
 *   tensor = lazy_tensor_loader.get_tensor(loader, "layer.0.weight")
 */

#include "exports.h"
#include <new>  // for std::nothrow
#ifndef _WIN32
#include <sys/time.h>
#include <sys/stat.h>
#endif

// Forward declarations
extern "C" {
    typedef struct SafetensorsReader SafetensorsReader;
    EXPORT const uint8_t* safetensors_get_tensor_data(SafetensorsReader* reader, const char* name, size_t* size);
    EXPORT int safetensors_get_tensor_info(SafetensorsReader* reader, const char* name, int** shape, int* ndim, char* dtype, size_t* data_size);
}

// ============================================================================
// Configuration
// ============================================================================

#define DEFAULT_MAX_MEMORY_MB 512
#define MIN_MAX_MEMORY_MB 64
#define MAX_MAX_MEMORY_MB 8192

// ============================================================================
// Data Structures
// ============================================================================

/**
 * Loaded tensor data with metadata.
 */
typedef struct {
    char* name;           // Tensor name
    uint8_t* data;        // Tensor data
    size_t data_size;     // Size in bytes
    int* shape;           // Shape array
    int ndim;             // Number of dimensions
    char dtype[16];       // Data type
    size_t access_time;   // Last access time (for LRU)
} LoadedTensor;

/**
 * Lazy tensor loader context.
 */
typedef struct {
    // Configuration
    size_t max_memory_bytes;
    size_t current_memory_bytes;

    // Loaded tensors
    std::unordered_map<std::string, LoadedTensor*>* loaded_tensors;

    // LRU list (most recently used at back)
    std::list<std::string>* lru_list;

    // Reader reference
    SafetensorsReader* reader;

    // Thread safety
    std::mutex* lock;

    // Statistics
    int load_count;
    int cache_hits;
    int evictions;

} LazyTensorLoader;

// ============================================================================
// Internal Helper Functions
// ============================================================================

/**
 * Get current time in milliseconds (for LRU tracking).
 */
static size_t get_current_time_ms() {
#ifdef _WIN32
    return GetTickCount64();
#else
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return (size_t)(tv.tv_sec * 1000 + tv.tv_usec / 1000);
#endif
}

/**
 * Load a single tensor from reader.
 */
static LoadedTensor* load_tensor_internal(
    const char* name,
    SafetensorsReader* reader
) {
    LoadedTensor* tensor = new LoadedTensor();
    memset(tensor, 0, sizeof(LoadedTensor));

    // Copy name
    tensor->name = (char*)malloc(strlen(name) + 1);
    if (tensor->name) {
        strcpy(tensor->name, name);
    }

    // Get tensor data
    size_t data_size = 0;
    const uint8_t* data = safetensors_get_tensor_data(reader, name, &data_size);

    if (!data || data_size == 0) {
        delete tensor;
        return nullptr;
    }

    // Allocate and copy data
    tensor->data = (uint8_t*)malloc(data_size);
    if (!tensor->data) {
        free(tensor->name);
        delete tensor;
        return nullptr;
    }
    memcpy(tensor->data, data, data_size);
    tensor->data_size = data_size;

    // Get tensor info
    int* shape = nullptr;
    int ndim = 0;
    char dtype[16] = {0};
    size_t tensor_data_size = 0;

    int result = safetensors_get_tensor_info(reader, name, &shape, &ndim, dtype, &tensor_data_size);

    if (result == 0) {
        tensor->ndim = ndim;
        tensor->shape = (int*)malloc(ndim * sizeof(int));
        if (tensor->shape) {
            memcpy(tensor->shape, shape, ndim * sizeof(int));
        }
        strncpy(tensor->dtype, dtype, sizeof(tensor->dtype) - 1);
        free(shape);
    }

    tensor->access_time = get_current_time_ms();

    return tensor;
}

/**
 * Free a loaded tensor.
 */
static void free_loaded_tensor(LoadedTensor* tensor) {
    if (!tensor) return;

    if (tensor->name) free(tensor->name);
    if (tensor->data) free(tensor->data);
    if (tensor->shape) free(tensor->shape);
    delete tensor;
}

/**
 * Evict least recently uifd tensor.
 */
static void evict_lru(LazyTensorLoader* loader) {
    if (!loader || loader->lru_list->empty()) return;

    // Get least recently uifd (front of list)
    std::string lru_key = loader->lru_list->front();
    loader->lru_list->pop_front();

    auto it = loader->loaded_tensors->find(lru_key);
    if (it != loader->loaded_tensors->end()) {
        LoadedTensor* tensor = it->second;
        loader->current_memory_bytes -= tensor->data_size;
        loader->evictions++;

        free_loaded_tensor(tensor);
        loader->loaded_tensors->erase(it);
    }
}

/**
 * Move key to back of LRU list (most recently uifd).
 */
static void touch_lru(LazyTensorLoader* loader, const std::string& key) {
    // Removes from current position
    for (auto it = loader->lru_list->begin(); it != loader->lru_list->end(); ++it) {
        if (*it == key) {
            loader->lru_list->erase(it);
            break;
        }
    }

    // Add to back (most recently uifd)
    loader->lru_list->push_back(key);
}

// ============================================================================
// C API - LazyTensorLoader Functions
// ============================================================================

extern "C" {

/**
 * Create a new lazy tensor loader.
 *
 * @param reader Pointer to SafetensorsReader
 * @param max_memory_mb Maximum memory to use in MB (recommended: 256-1024)
 * @return Pointer to loader context, or NULL on failure
 * 
 * CRASH FIX: Fixed memcpy->memset bug and added exception handling.
 */
EXPORT LazyTensorLoader* create_lazy_loader(
    SafetensorsReader* reader,
    int max_memory_mb
) {
    // CRASH FIX: Validate input
    if (!reader) return nullptr;

    if (max_memory_mb <= 0) max_memory_mb = DEFAULT_MAX_MEMORY_MB;
    if (max_memory_mb < MIN_MAX_MEMORY_MB) max_memory_mb = MIN_MAX_MEMORY_MB;
    if (max_memory_mb > MAX_MAX_MEMORY_MB) max_memory_mb = MAX_MAX_MEMORY_MB;

    LazyTensorLoader* loader = nullptr;
    
    try {
        // CRASH FIX: Use new with std::nothrow
        loader = new (std::nothrow) LazyTensorLoader();
        if (!loader) return nullptr;

        // CRASH FIX: Use memset (not memcpy!) to zero-initialize
        memset(loader, 0, sizeof(LazyTensorLoader));

        loader->max_memory_bytes = (size_t)max_memory_mb * 1024 * 1024;
        loader->current_memory_bytes = 0;
        loader->reader = reader;

        // CRASH FIX: Use new with std::nothrow for containers
        loader->loaded_tensors = new (std::nothrow) std::unordered_map<std::string, LoadedTensor*>();
        if (!loader->loaded_tensors) {
            delete loader;
            return nullptr;
        }
        
        loader->lru_list = new (std::nothrow) std::list<std::string>();
        if (!loader->lru_list) {
            delete loader->loaded_tensors;
            delete loader;
            return nullptr;
        }
        
        loader->lock = new (std::nothrow) std::mutex();
        if (!loader->lock) {
            delete loader->lru_list;
            delete loader->loaded_tensors;
            delete loader;
            return nullptr;
        }

        loader->load_count = 0;
        loader->cache_hits = 0;
        loader->evictions = 0;

        return loader;
        
    } catch (...) {
        // CRASH FIX: Cleanup on exception
        if (loader) {
            if (loader->loaded_tensors) delete loader->loaded_tensors;
            if (loader->lru_list) delete loader->lru_list;
            if (loader->lock) delete loader->lock;
            delete loader;
        }
        return nullptr;
    }
}

/**
 * Free a lazy tensor loader.
 *
 * @param loader Pointer to loader context
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT void free_lazy_loader(LazyTensorLoader* loader) {
    if (!loader) return;

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);

        // Free all loaded tensors
        for (auto& pair : *loader->loaded_tensors) {
            free_loaded_tensor(pair.second);
        }

        delete loader->loaded_tensors;
        delete loader->lru_list;
        delete loader->lock;
        delete loader;
    } catch (...) {
        // Ignore exceptions in destructor
    }
}

/**
 * Get a tensor (loads on demand if not cached).
 *
 * @param loader Pointer to loader context
 * @param name Tensor name
 * @param data Output: tensor data (do not free, valid while loader exists)
 * @param data_size Output: size of data in bytes
 * @param shape Output: tensor shape (do not free)
 * @param ndim Output: number of dimensions
 * @param dtype Output: data type string
 * @return 1 on success, 0 on failure
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT int lazy_get_tensor(
    LazyTensorLoader* loader,
    const char* name,
    const uint8_t** data,
    size_t* data_size,
    int** shape,
    int* ndim,
    char* dtype
) {
    // CRASH FIX: Validate inputs
    if (!loader || !name || !loader->lock || !loader->loaded_tensors) {
        return 0;
    }

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);

        std::string key(name);

        // Check if already loaded
        auto it = loader->loaded_tensors->find(key);
        if (it != loader->loaded_tensors->end()) {
            LoadedTensor* tensor = it->second;

            // Update LRU
            touch_lru(loader, key);
            tensor->access_time = get_current_time_ms();

            loader->cache_hits++;

            if (data) *data = tensor->data;
            if (data_size) *data_size = tensor->data_size;
            if (shape) *shape = tensor->shape;
            if (ndim) *ndim = tensor->ndim;
            if (dtype) strncpy(dtype, tensor->dtype, 16);

            return 1;
        }

        // Load on demand
        LoadedTensor* tensor = load_tensor_internal(name, loader->reader);
        if (!tensor) {
            return 0;
        }

        // Check memory limit and evict if necessary
        while (loader->current_memory_bytes + tensor->data_size > loader->max_memory_bytes &&
               !loader->lru_list->empty()) {
            evict_lru(loader);
        }

        // Add to cache
        loader->loaded_tensors->insert({key, tensor});
        loader->lru_list->push_back(key);
        loader->current_memory_bytes += tensor->data_size;
        loader->load_count++;

        if (data) *data = tensor->data;
        if (data_size) *data_size = tensor->data_size;
        if (shape) *shape = tensor->shape;
        if (ndim) *ndim = tensor->ndim;
        if (dtype) strncpy(dtype, tensor->dtype, 16);

        return 1;
    } catch (...) {
        return 0;
    }
}

/**
 * Check if a tensor is already loaded.
 *
 * @param loader Pointer to loader context
 * @param name Tensor name
 * @return 1 if loaded, 0 otherwise
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT int lazy_is_loaded(LazyTensorLoader* loader, const char* name) {
    if (!loader || !name || !loader->loaded_tensors) return 0;

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);
        return loader->loaded_tensors->count(name) > 0 ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

/**
 * Preload a tensor (force load without waiting for access).
 *
 * @param loader Pointer to loader context
 * @param name Tensor name
 * @return 1 on success, 0 on failure
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT int lazy_preload(LazyTensorLoader* loader, const char* name) {
    if (!loader || !name || !loader->loaded_tensors || !loader->lru_list) return 0;

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);

        std::string key(name);

        // Check if already loaded
        if (loader->loaded_tensors->count(key) > 0) {
            return 1;
        }

        // Load tensor
        LoadedTensor* tensor = load_tensor_internal(name, loader->reader);
        if (!tensor) {
            return 0;
        }

        // Check memory limit
        while (loader->current_memory_bytes + tensor->data_size > loader->max_memory_bytes &&
               !loader->lru_list->empty()) {
            evict_lru(loader);
        }

        // Add to cache
        loader->loaded_tensors->insert({key, tensor});
        loader->lru_list->push_back(key);
        loader->current_memory_bytes += tensor->data_size;
        loader->load_count++;

        return 1;
    } catch (...) {
        return 0;
    }
}

/**
 * Unload a specific tensor.
 *
 * @param loader Pointer to loader context
 * @param name Tensor name
 * @return 1 if unloaded, 0 if not found
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT int lazy_unload(LazyTensorLoader* loader, const char* name) {
    if (!loader || !name || !loader->loaded_tensors || !loader->lru_list) return 0;

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);

        std::string key(name);
        auto it = loader->loaded_tensors->find(key);

        if (it == loader->loaded_tensors->end()) {
            return 0;
        }

        LoadedTensor* tensor = it->second;
        loader->current_memory_bytes -= tensor->data_size;

        // Removes from LRU list
        for (auto lit = loader->lru_list->begin(); lit != loader->lru_list->end(); ++lit) {
            if (*lit == key) {
                loader->lru_list->erase(lit);
                break;
            }
        }

        free_loaded_tensor(tensor);
        loader->loaded_tensors->erase(it);

        return 1;
    } catch (...) {
        return 0;
    }
}

/**
 * Unload all tensors.
 *
 * @param loader Pointer to loader context
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT void lazy_unload_all(LazyTensorLoader* loader) {
    if (!loader) return;

    try {
        if (!loader->loaded_tensors || !loader->lru_list) return;
        
        std::lock_guard<std::mutex> lock(*loader->lock);

        for (auto& pair : *loader->loaded_tensors) {
            free_loaded_tensor(pair.second);
        }

        loader->loaded_tensors->clear();
        loader->lru_list->clear();
        loader->current_memory_bytes = 0;
    } catch (...) {
        // Ignore exceptions
    }
}

/**
 * Get loader statistics.
 *
 * @param loader Pointer to loader context
 * @param load_count Output: number of tensors loaded
 * @param cache_hits Output: number of cache hits
 * @param evictions Output: number of evictions
 * @param current_memory Output: current memory usage in bytes
 * @param max_memory Output: max memory limit in bytes
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT void get_lazy_loader_stats(
    LazyTensorLoader* loader,
    int* load_count,
    int* cache_hits,
    int* evictions,
    size_t* current_memory,
    size_t* max_memory
) {
    if (!loader) return;

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);

        if (load_count) *load_count = loader->load_count;
        if (cache_hits) *cache_hits = loader->cache_hits;
        if (evictions) *evictions = loader->evictions;
        if (current_memory) *current_memory = loader->current_memory_bytes;
        if (max_memory) *max_memory = loader->max_memory_bytes;
    } catch (...) {
        // Ignore exceptions
    }
}

/**
 * Get number of loaded tensors.
 *
 * @param loader Pointer to loader context
 * @return Number of loaded tensors
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT int get_loaded_tensor_count(LazyTensorLoader* loader) {
    if (!loader || !loader->loaded_tensors) return 0;

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);
        return (int)loader->loaded_tensors->size();
    } catch (...) {
        return 0;
    }
}

/**
 * Reset loader statistics.
 *
 * @param loader Pointer to loader context
 * 
 * CRASH FIX: Added null checks and exception handling.
 */
EXPORT void reset_lazy_loader_stats(LazyTensorLoader* loader) {
    if (!loader) return;

    try {
        std::lock_guard<std::mutex> lock(*loader->lock);

        loader->load_count = 0;
        loader->cache_hits = 0;
        loader->evictions = 0;
    } catch (...) {
        // Ignore exceptions
    }
}

/**
 * Get library version.
 *
 * @return Version string
 */
EXPORT const char* get_lazy_loader_version() {
    return "1.0.0";
}

}  // extern "C"
