/**
 * =============================================================================
 * CPU_OFFLOAD_MANAGER.CPP - Gerenciamento de Memória CPU↔GPU
 * =============================================================================
 *
 * Implementação do gerenciador de offloading de tensores entre GPU e CPU.
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#include "cpu_offload_manager.h"
#include "tensor.h"
#include <cstring>
#include <unordered_map>
#include <list>
#include <mutex>
#include <chrono>
#include <vector>

#ifdef _WIN32
  #include <windows.h>
#else
  #include <sys/mman.h>
#endif

/* ============================================================================
 * INTERNAL STRUCTURES
 * ============================================================================ */

/**
 * Cached tensor entry.
 */
struct CachedTensor {
    std::string id;
    float* data;
    std::vector<int> shape;
    size_t size;
    size_t memory_bytes;
    std::list<std::string>::iterator lru_iter;
};

/**
 * Tensor Cache (LRU) implementation.
 */
struct TensorCache {
    std::unordered_map<std::string, CachedTensor> cache;
    std::list<std::string> lru_order;  // LRU: front = least recently used
    size_t max_memory;
    size_t current_memory;
    size_t hits;
    size_t misses;
    size_t evictions;
    std::mutex mtx;

    TensorCache(size_t max_mem) 
        : max_memory(max_mem), current_memory(0), hits(0), misses(0), evictions(0) {}
};

/**
 * CPU Offload Manager implementation.
 */
struct CpuOffloadManager {
    TensorCache* cache;
    size_t max_cpu_memory;
    size_t current_cpu_memory;
    OffloadStats stats;
    std::mutex mtx;

    CpuOffloadManager(size_t max_mem) : max_cpu_memory(max_mem), current_cpu_memory(0) {
        cache = new TensorCache(max_mem);
        std::memset(&stats, 0, sizeof(OffloadStats));
        stats.max_cpu_memory = max_mem;
    }

    ~CpuOffloadManager() {
        delete cache;
    }
};

/* ============================================================================
 * CUDA HELPER (Dynamic Loading)
 * ============================================================================ */

#ifdef _WIN32
typedef enum {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
} cudaMemcpyKind;

typedef int cudaError_t;
#define cudaSuccess 0

// Function pointer types for CUDA
typedef cudaError_t (*cudaMemcpy_t)(void*, const void*, size_t, cudaMemcpyKind);
typedef cudaError_t (*cudaMemcpyAsync_t)(void*, const void*, size_t, cudaMemcpyKind, void*);
typedef cudaError_t (*cudaDeviceSynchronize_t)(void);

static HMODULE cuda_dll = nullptr;
static cudaMemcpy_t cuda_memcpy = nullptr;
static cudaMemcpyAsync_t cuda_memcpy_async = nullptr;
static cudaDeviceSynchronize_t cuda_synchronize = nullptr;

static bool load_cuda_functions() {
    if (cuda_dll != nullptr) return true;

    cuda_dll = LoadLibraryA("cudart64_12.dll");
    if (!cuda_dll) {
        cuda_dll = LoadLibraryA("cudart64_11.dll");
    }
    if (!cuda_dll) {
        cuda_dll = LoadLibraryA("cudart64_10.dll");
    }
    if (!cuda_dll) {
        return false;
    }

    cuda_memcpy = (cudaMemcpy_t)GetProcAddress(cuda_dll, "cudaMemcpy");
    cuda_memcpy_async = (cudaMemcpyAsync_t)GetProcAddress(cuda_dll, "cudaMemcpyAsync");
    cuda_synchronize = (cudaDeviceSynchronize_t)GetProcAddress(cuda_dll, "cudaDeviceSynchronize");

    return cuda_memcpy != nullptr;
}
#else
// Linux implementation would use dlopen/dlsym
static bool load_cuda_functions() {
    return false;  // Simplified for now
}
#endif

/* ============================================================================
 * CORE API IMPLEMENTATION
 * ============================================================================ */

EXPORT CpuOffloadManager* cpu_offload_manager_create(size_t max_cpu_memory_bytes) {
    return new CpuOffloadManager(max_cpu_memory_bytes);
}

EXPORT void cpu_offload_manager_destroy(CpuOffloadManager* manager) {
    if (manager) {
        delete manager;
    }
}

EXPORT int cpu_offload_manager_offload_to_cpu(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    Tensor* cpu_tensor
) {
    if (!manager || !gpu_tensor || !cpu_tensor) {
        return -1;
    }

    // Validate tensors
    if (gpu_tensor->ndim != cpu_tensor->ndim) {
        return -1;
    }

    for (int i = 0; i < gpu_tensor->ndim; i++) {
        if (gpu_tensor->shape[i] != cpu_tensor->shape[i]) {
            return -1;
        }
    }

    // Validate devices
    if (gpu_tensor->device_id < 0) {
        return -1;  // gpu_tensor must be on GPU
    }
    if (cpu_tensor->device_id != -1) {
        return -1;  // cpu_tensor must be on CPU
    }

    std::lock_guard<std::mutex> lock(manager->mtx);

    auto start = std::chrono::high_resolution_clock::now();

    // Load CUDA functions if needed
    bool has_cuda = load_cuda_functions();

    size_t bytes = gpu_tensor->size * sizeof(float);

    if (has_cuda && cuda_memcpy_async) {
        // Use CUDA async copy
        cudaError_t err = cuda_memcpy_async(cpu_tensor->data, gpu_tensor->data, bytes, cudaMemcpyDeviceToHost, 0);
        if (err != cudaSuccess) {
            return -1;
        }
        cuda_synchronize();
    } else {
        // Fallback: direct copy (works if GPU memory is mapped)
        std::memcpy(cpu_tensor->data, gpu_tensor->data, bytes);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // Update statistics
    manager->stats.total_transfers++;
    manager->stats.gpu_to_cpu_count++;
    manager->stats.total_bytes_transferred += bytes;
    
    // Update average transfer time
    double total_time = manager->stats.avg_transfer_time_ms * (manager->stats.total_transfers - 1);
    manager->stats.avg_transfer_time_ms = (total_time + elapsed_ms) / manager->stats.total_transfers;

    return 0;
}

EXPORT int cpu_offload_manager_load_to_gpu(
    CpuOffloadManager* manager,
    Tensor* cpu_tensor,
    Tensor* gpu_tensor
) {
    if (!manager || !cpu_tensor || !gpu_tensor) {
        return -1;
    }

    // Validate tensors
    if (cpu_tensor->ndim != gpu_tensor->ndim) {
        return -1;
    }

    for (int i = 0; i < cpu_tensor->ndim; i++) {
        if (cpu_tensor->shape[i] != gpu_tensor->shape[i]) {
            return -1;
        }
    }

    // Validate devices
    if (cpu_tensor->device_id != -1) {
        return -1;  // cpu_tensor must be on CPU
    }
    if (gpu_tensor->device_id < 0) {
        return -1;  // gpu_tensor must be on GPU
    }

    std::lock_guard<std::mutex> lock(manager->mtx);

    auto start = std::chrono::high_resolution_clock::now();

    // Load CUDA functions if needed
    bool has_cuda = load_cuda_functions();

    size_t bytes = cpu_tensor->size * sizeof(float);

    if (has_cuda && cuda_memcpy_async) {
        // Use CUDA async copy
        cudaError_t err = cuda_memcpy_async(gpu_tensor->data, cpu_tensor->data, bytes, cudaMemcpyHostToDevice, 0);
        if (err != cudaSuccess) {
            return -1;
        }
        cuda_synchronize();
    } else {
        // Fallback: direct copy
        std::memcpy(gpu_tensor->data, cpu_tensor->data, bytes);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // Update statistics
    manager->stats.total_transfers++;
    manager->stats.cpu_to_gpu_count++;
    manager->stats.total_bytes_transferred += bytes;
    
    // Update average transfer time
    double total_time = manager->stats.avg_transfer_time_ms * (manager->stats.total_transfers - 1);
    manager->stats.avg_transfer_time_ms = (total_time + elapsed_ms) / manager->stats.total_transfers;

    return 0;
}

EXPORT int cpu_offload_manager_cache_tensor(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    const char* tensor_id
) {
    if (!manager || !gpu_tensor || !tensor_id) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);

    size_t bytes = gpu_tensor->size * sizeof(float);

    // Check if we need to evict tensors
    while (manager->cache->current_memory + bytes > manager->cache->max_memory) {
        if (manager->cache->lru_order.empty()) {
            // Cache is empty but still not enough space
            return -1;
        }

        // Evict least recently used tensor
        std::string lru_id = manager->cache->lru_order.front();
        manager->cache->lru_order.pop_front();

        auto it = manager->cache->cache.find(lru_id);
        if (it != manager->cache->cache.end()) {
            manager->cache->current_memory -= it->second.memory_bytes;
            std::free(it->second.data);
            manager->cache->cache.erase(it);
            manager->cache->evictions++;
            manager->stats.cache_evictions++;
        }
    }

    // Allocate CPU memory
    float* cpu_data = (float*)std::malloc(bytes);
    if (!cpu_data) {
        return -1;
    }

    // Copy data from GPU to CPU
    bool has_cuda = load_cuda_functions();
    if (has_cuda && cuda_memcpy_async) {
        cudaError_t err = cuda_memcpy_async(cpu_data, gpu_tensor->data, bytes, cudaMemcpyDeviceToHost, 0);
        if (err != cudaSuccess) {
            std::free(cpu_data);
            return -1;
        }
        cuda_synchronize();
    } else {
        std::memcpy(cpu_data, gpu_tensor->data, bytes);
    }

    // Create cache entry
    CachedTensor entry;
    entry.id = std::string(tensor_id);
    entry.data = cpu_data;
    entry.shape = std::vector<int>(gpu_tensor->shape, gpu_tensor->shape + gpu_tensor->ndim);
    entry.size = gpu_tensor->size;
    entry.memory_bytes = bytes;

    // Add to LRU list (back = most recently used)
    manager->cache->lru_order.push_back(tensor_id);
    entry.lru_iter = std::prev(manager->cache->lru_order.end());

    // Add to cache
    manager->cache->cache[tensor_id] = entry;
    manager->cache->current_memory += bytes;

    // Update manager stats
    manager->current_cpu_memory = manager->cache->current_memory;
    manager->stats.current_cpu_memory = manager->cache->current_memory;

    return 0;
}

EXPORT int cpu_offload_manager_load_from_cache(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    const char* tensor_id
) {
    if (!manager || !gpu_tensor || !tensor_id) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);

    auto it = manager->cache->cache.find(tensor_id);
    if (it == manager->cache->cache.end()) {
        manager->cache->misses++;
        manager->stats.cache_misses++;
        return -1;  // Not found
    }

    // Found in cache
    manager->cache->hits++;
    manager->stats.cache_hits++;

    CachedTensor& entry = it->second;

    // Move to back of LRU list (most recently used)
    manager->cache->lru_order.erase(entry.lru_iter);
    manager->cache->lru_order.push_back(tensor_id);
    entry.lru_iter = std::prev(manager->cache->lru_order.end());

    // Copy data from CPU to GPU
    size_t bytes = entry.size * sizeof(float);
    bool has_cuda = load_cuda_functions();
    if (has_cuda && cuda_memcpy_async) {
        cudaError_t err = cuda_memcpy_async(gpu_tensor->data, entry.data, bytes, cudaMemcpyHostToDevice, 0);
        if (err != cudaSuccess) {
            return -1;
        }
        cuda_synchronize();
    } else {
        std::memcpy(gpu_tensor->data, entry.data, bytes);
    }

    // Update statistics
    manager->stats.total_transfers++;
    manager->stats.cpu_to_gpu_count++;
    manager->stats.total_bytes_transferred += bytes;

    return 0;
}

EXPORT bool cpu_offload_manager_is_cached(
    CpuOffloadManager* manager,
    const char* tensor_id
) {
    if (!manager || !tensor_id) {
        return false;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);
    return manager->cache->cache.find(tensor_id) != manager->cache->cache.end();
}

EXPORT int cpu_offload_manager_remove_from_cache(
    CpuOffloadManager* manager,
    const char* tensor_id
) {
    if (!manager || !tensor_id) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);

    auto it = manager->cache->cache.find(tensor_id);
    if (it == manager->cache->cache.end()) {
        return -1;  // Not found
    }

    CachedTensor& entry = it->second;
    manager->cache->lru_order.erase(entry.lru_iter);
    manager->cache->current_memory -= entry.memory_bytes;
    std::free(entry.data);
    manager->cache->cache.erase(it);

    manager->current_cpu_memory = manager->cache->current_memory;

    return 0;
}

EXPORT void cpu_offload_manager_clear_cache(CpuOffloadManager* manager) {
    if (!manager) {
        return;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);

    for (auto& pair : manager->cache->cache) {
        std::free(pair.second.data);
    }

    manager->cache->cache.clear();
    manager->cache->lru_order.clear();
    manager->cache->current_memory = 0;
    manager->current_cpu_memory = 0;
}

EXPORT OffloadStats cpu_offload_manager_get_stats(CpuOffloadManager* manager) {
    if (!manager) {
        OffloadStats empty;
        std::memset(&empty, 0, sizeof(OffloadStats));
        return empty;
    }

    std::lock_guard<std::mutex> lock(manager->mtx);
    
    manager->stats.current_cpu_memory = manager->cache->current_memory;
    manager->stats.max_cpu_memory = manager->cache->max_memory;
    manager->stats.cache_hits = manager->cache->hits;
    manager->stats.cache_misses = manager->cache->misses;
    manager->stats.cache_evictions = manager->cache->evictions;
    
    return manager->stats;
}

EXPORT void cpu_offload_manager_set_max_memory(
    CpuOffloadManager* manager,
    size_t max_memory_bytes
) {
    if (!manager) {
        return;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);

    manager->cache->max_memory = max_memory_bytes;
    manager->max_cpu_memory = max_memory_bytes;
    manager->stats.max_cpu_memory = max_memory_bytes;

    // Evict tensors if necessary
    while (manager->cache->current_memory > max_memory_bytes) {
        if (manager->cache->lru_order.empty()) {
            break;
        }

        std::string lru_id = manager->cache->lru_order.front();
        manager->cache->lru_order.pop_front();

        auto it = manager->cache->cache.find(lru_id);
        if (it != manager->cache->cache.end()) {
            manager->cache->current_memory -= it->second.memory_bytes;
            std::free(it->second.data);
            manager->cache->cache.erase(it);
            manager->cache->evictions++;
        }
    }
}

EXPORT size_t cpu_offload_manager_get_current_memory(CpuOffloadManager* manager) {
    if (!manager) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);
    return manager->cache->current_memory;
}

EXPORT size_t cpu_offload_manager_get_cache_size(CpuOffloadManager* manager) {
    if (!manager) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(manager->cache->mtx);
    return manager->cache->cache.size();
}
