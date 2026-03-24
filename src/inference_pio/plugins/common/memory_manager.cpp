/**
 * =============================================================================
 * MEMORY_MANAGER.CPP - Gerenciamento Dinâmico de Memória
 * =============================================================================
 *
 * Implementação do gerenciador dinâmico de memória.
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#include "memory_manager.h"
#include "tensor.h"
#include <cstring>
#include <unordered_map>
#include <vector>
#include <mutex>
#include <chrono>
#include <algorithm>

#ifdef _WIN32
  #include <windows.h>
  #include <psapi.h>
#else
  #include <sys/sysinfo.h>
  #include <unistd.h>
  #include <fstream>
#endif

/* ============================================================================
 * INTERNAL STRUCTURES
 * ============================================================================ */

/**
 * Dynamic Memory Manager implementation.
 */
struct DynamicMemoryManager {
    size_t max_ram_bytes;
    size_t max_gpu_bytes;
    size_t current_ram_bytes;
    size_t current_gpu_bytes;
    
    std::unordered_map<Tensor*, TensorInfo> allocations;
    MemoryStats stats;
    
    std::mutex mtx;
    
    // System memory info (updated periodically)
    size_t system_ram_total;
    size_t system_ram_available;
    std::chrono::steady_clock::time_point last_system_update;

    DynamicMemoryManager(size_t max_ram, size_t max_gpu)
        : max_ram_bytes(max_ram), max_gpu_bytes(max_gpu),
          current_ram_bytes(0), current_gpu_bytes(0) {
        std::memset(&stats, 0, sizeof(MemoryStats));
        stats.ram_max = max_ram;
        stats.gpu_max = max_gpu;
        
        // Initialize system memory info
        update_system_memory();
    }

    void update_system_memory() {
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
            now - last_system_update
        ).count();
        
        // Update every 5 seconds
        if (elapsed < 5) {
            return;
        }
        
        last_system_update = now;
        
#ifdef _WIN32
        MEMORYSTATUSEX status;
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status)) {
            system_ram_total = status.ullTotalPhys;
            system_ram_available = status.ullAvailPhys;
        }
#else
        std::ifstream meminfo("/proc/meminfo");
        if (meminfo.is_open()) {
            std::string line;
            size_t mem_total = 0, mem_available = 0;
            
            while (std::getline(meminfo, line)) {
                if (line.find("MemTotal:") == 0) {
                    std::sscanf(line.c_str(), "MemTotal: %zu kB", &mem_total);
                } else if (line.find("MemAvailable:") == 0) {
                    std::sscanf(line.c_str(), "MemAvailable: %zu kB", &mem_available);
                }
            }
            
            system_ram_total = mem_total * 1024;
            system_ram_available = mem_available * 1024;
        }
#endif
        
        stats.ram_total = system_ram_total;
        stats.ram_available = system_ram_available;
    }
};

/* ============================================================================
 * HELPER FUNCTIONS
 * ============================================================================ */

/**
 * Get current timestamp in milliseconds.
 */
static uint64_t get_timestamp_ms() {
    auto now = std::chrono::steady_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();
}

/**
 * Calculate memory pressure from usage percentage.
 */
static MemoryPressure calculate_pressure(double usage_percent) {
    if (usage_percent < 80.0) {
        return MEMORY_PRESSURE_NORMAL;
    } else if (usage_percent < 90.0) {
        return MEMORY_PRESSURE_HIGH;
    } else if (usage_percent < 95.0) {
        return MEMORY_PRESSURE_CRITICAL;
    } else {
        return MEMORY_PRESSURE_SEVERE;
    }
}

/* ============================================================================
 * CORE API IMPLEMENTATION
 * ============================================================================ */

EXPORT DynamicMemoryManager* memory_manager_create(
    size_t max_ram_bytes,
    size_t max_gpu_bytes
) {
    if (max_ram_bytes == 0 || max_gpu_bytes == 0) {
        return nullptr;
    }
    
    return new DynamicMemoryManager(max_ram_bytes, max_gpu_bytes);
}

EXPORT void memory_manager_destroy(DynamicMemoryManager* manager) {
    if (!manager) {
        return;
    }
    
    // Free all allocations first
    memory_manager_clear(manager);
    
    delete manager;
}

EXPORT MemoryPressure memory_manager_check_pressure(DynamicMemoryManager* manager) {
    if (!manager) {
        return MEMORY_PRESSURE_NORMAL;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    manager->update_system_memory();
    
    // Calculate RAM usage percentage
    double ram_usage = 0.0;
    if (manager->max_ram_bytes > 0) {
        ram_usage = (static_cast<double>(manager->current_ram_bytes) / 
                     manager->max_ram_bytes) * 100.0;
    }
    
    // Calculate GPU usage percentage
    double gpu_usage = 0.0;
    if (manager->max_gpu_bytes > 0) {
        gpu_usage = (static_cast<double>(manager->current_gpu_bytes) / 
                     manager->max_gpu_bytes) * 100.0;
    }
    
    // Use the higher pressure
    double max_usage = std::max(ram_usage, gpu_usage);
    MemoryPressure pressure = calculate_pressure(max_usage);
    
    manager->stats.current_pressure = pressure;
    manager->stats.ram_usage_percent = ram_usage;
    manager->stats.gpu_usage_percent = gpu_usage;
    
    return pressure;
}

EXPORT Tensor* memory_manager_allocate_tensor(
    DynamicMemoryManager* manager,
    int* shape,
    int ndim,
    AllocationPriority priority,
    int device_id
) {
    if (!manager || !shape || ndim <= 0) {
        return nullptr;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    // Calculate tensor size
    size_t element_count = 1;
    for (int i = 0; i < ndim; i++) {
        element_count *= shape[i];
    }
    size_t bytes_needed = element_count * sizeof(float);
    
    // Determine if this is GPU or RAM allocation
    bool is_gpu = (device_id >= 0);
    size_t& current_bytes = is_gpu ? manager->current_gpu_bytes : manager->current_ram_bytes;
    size_t max_bytes = is_gpu ? manager->max_gpu_bytes : manager->max_ram_bytes;
    
    // Check if we need to free memory
    while (current_bytes + bytes_needed > max_bytes) {
        // Try to free low priority tensors
        size_t freed = 0;

        // Find lowest priority tensor that's not locked
        Tensor* to_free = nullptr;
        AllocationPriority lowest_priority = static_cast<AllocationPriority>(ALLOCATION_PRIORITY_CRITICAL + 1);

        for (auto& pair : manager->allocations) {
            TensorInfo& info = pair.second;
            if (!info.is_locked && info.priority < lowest_priority) {
                // Only free tensors on the same device type
                bool tensor_is_gpu = (info.tensor->device_id >= 0);
                if (tensor_is_gpu == is_gpu) {
                    to_free = info.tensor;
                    lowest_priority = info.priority;
                }
            }
        }
        
        if (!to_free) {
            // No more tensors to free
            return nullptr;  // Out of memory
        }
        
        // Free the tensor
        auto it = manager->allocations.find(to_free);
        if (it != manager->allocations.end()) {
            freed = it->second.memory_bytes;
            free_tensor(to_free);
            manager->allocations.erase(it);
            manager->stats.evictions++;
            
            if (is_gpu) {
                manager->current_gpu_bytes -= freed;
            } else {
                manager->current_ram_bytes -= freed;
            }
        }
    }
    
    // Allocate tensor
    Tensor* tensor = create_tensor(shape, ndim, device_id);
    if (!tensor) {
        return nullptr;
    }
    
    // Track allocation
    TensorInfo info;
    info.tensor = tensor;
    info.memory_bytes = bytes_needed;
    info.priority = priority;
    info.allocation_time = get_timestamp_ms();
    info.is_locked = false;
    
    manager->allocations[tensor] = info;
    current_bytes += bytes_needed;
    
    // Update statistics
    manager->stats.total_allocations++;
    manager->stats.active_allocations++;
    
    if (is_gpu) {
        if (manager->current_gpu_bytes > manager->stats.peak_gpu_usage) {
            manager->stats.peak_gpu_usage = manager->current_gpu_bytes;
        }
    } else {
        if (manager->current_ram_bytes > manager->stats.peak_ram_usage) {
            manager->stats.peak_ram_usage = manager->current_ram_bytes;
        }
    }
    
    return tensor;
}

EXPORT int memory_manager_free_tensor(
    DynamicMemoryManager* manager,
    Tensor* tensor
) {
    if (!manager || !tensor) {
        return -1;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    auto it = manager->allocations.find(tensor);
    if (it == manager->allocations.end()) {
        // Tensor not tracked, just free it
        free_tensor(tensor);
        return 0;
    }
    
    TensorInfo& info = it->second;
    
    // Update memory usage
    bool is_gpu = (tensor->device_id >= 0);
    if (is_gpu) {
        manager->current_gpu_bytes -= info.memory_bytes;
    } else {
        manager->current_ram_bytes -= info.memory_bytes;
    }
    
    // Free tensor
    free_tensor(tensor);
    manager->allocations.erase(it);
    
    // Update statistics
    manager->stats.total_frees++;
    manager->stats.active_allocations--;
    
    return 0;
}

EXPORT void memory_manager_set_limits(
    DynamicMemoryManager* manager,
    size_t max_ram_bytes,
    size_t max_gpu_bytes
) {
    if (!manager) {
        return;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    manager->max_ram_bytes = max_ram_bytes;
    manager->max_gpu_bytes = max_gpu_bytes;
    manager->stats.ram_max = max_ram_bytes;
    manager->stats.gpu_max = max_gpu_bytes;
}

EXPORT MemoryStats memory_manager_get_stats(DynamicMemoryManager* manager) {
    if (!manager) {
        MemoryStats empty;
        std::memset(&empty, 0, sizeof(MemoryStats));
        return empty;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    manager->update_system_memory();
    
    manager->stats.ram_used = manager->current_ram_bytes;
    manager->stats.gpu_used = manager->current_gpu_bytes;
    
    if (manager->max_ram_bytes > 0) {
        manager->stats.ram_usage_percent = 
            (static_cast<double>(manager->current_ram_bytes) / manager->max_ram_bytes) * 100.0;
    }
    
    if (manager->max_gpu_bytes > 0) {
        manager->stats.gpu_usage_percent = 
            (static_cast<double>(manager->current_gpu_bytes) / manager->max_gpu_bytes) * 100.0;
    }
    
    return manager->stats;
}

EXPORT size_t memory_manager_free_low_priority(
    DynamicMemoryManager* manager,
    size_t target_bytes
) {
    if (!manager) {
        return 0;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    size_t freed_total = 0;
    size_t count = 0;
    
    // Sort tensors by priority (lowest first)
    std::vector<std::pair<Tensor*, TensorInfo*>> sorted;
    for (auto& pair : manager->allocations) {
        if (!pair.second.is_locked) {
            sorted.push_back({pair.first, &pair.second});
        }
    }
    
    std::sort(sorted.begin(), sorted.end(),
        [](const auto& a, const auto& b) {
            return a.second->priority < b.second->priority;
        });
    
    // Free low priority tensors
    for (auto& item : sorted) {
        if (target_bytes > 0 && freed_total >= target_bytes) {
            break;
        }
        
        Tensor* tensor = item.first;
        TensorInfo* info = item.second;
        
        size_t freed = info->memory_bytes;
        
        // Update memory usage
        bool is_gpu = (tensor->device_id >= 0);
        if (is_gpu) {
            manager->current_gpu_bytes -= freed;
        } else {
            manager->current_ram_bytes -= freed;
        }
        
        // Free tensor
        free_tensor(tensor);
        manager->allocations.erase(tensor);
        
        freed_total += freed;
        count++;
        manager->stats.evictions++;
        manager->stats.total_frees++;
        manager->stats.active_allocations--;
    }
    
    return count;
}

EXPORT int memory_manager_lock_tensor(
    DynamicMemoryManager* manager,
    Tensor* tensor
) {
    if (!manager || !tensor) {
        return -1;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    auto it = manager->allocations.find(tensor);
    if (it == manager->allocations.end()) {
        return -1;  // Tensor not tracked
    }
    
    it->second.is_locked = true;
    return 0;
}

EXPORT int memory_manager_unlock_tensor(
    DynamicMemoryManager* manager,
    Tensor* tensor
) {
    if (!manager || !tensor) {
        return -1;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    auto it = manager->allocations.find(tensor);
    if (it == manager->allocations.end()) {
        return -1;  // Tensor not tracked
    }
    
    it->second.is_locked = false;
    return 0;
}

EXPORT int memory_manager_get_system_ram(
    size_t* total_bytes,
    size_t* available_bytes
) {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        return -1;
    }
    
    if (total_bytes) {
        *total_bytes = status.ullTotalPhys;
    }
    if (available_bytes) {
        *available_bytes = status.ullAvailPhys;
    }
    return 0;
#else
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo.is_open()) {
        return -1;
    }
    
    std::string line;
    size_t mem_total = 0, mem_available = 0;
    
    while (std::getline(meminfo, line)) {
        if (line.find("MemTotal:") == 0) {
            std::sscanf(line.c_str(), "MemTotal: %zu kB", &mem_total);
        } else if (line.find("MemAvailable:") == 0) {
            std::sscanf(line.c_str(), "MemAvailable: %zu kB", &mem_available);
        }
    }
    
    if (total_bytes) {
        *total_bytes = mem_total * 1024;
    }
    if (available_bytes) {
        *available_bytes = mem_available * 1024;
    }
    return 0;
#endif
}

EXPORT size_t memory_manager_get_ram_usage(DynamicMemoryManager* manager) {
    if (!manager) {
        return 0;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    return manager->current_ram_bytes;
}

EXPORT size_t memory_manager_get_gpu_usage(DynamicMemoryManager* manager) {
    if (!manager) {
        return 0;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    return manager->current_gpu_bytes;
}

EXPORT size_t memory_manager_get_allocation_count(DynamicMemoryManager* manager) {
    if (!manager) {
        return 0;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    return manager->stats.active_allocations;
}

EXPORT void memory_manager_clear(DynamicMemoryManager* manager) {
    if (!manager) {
        return;
    }
    
    std::lock_guard<std::mutex> lock(manager->mtx);
    
    for (auto& pair : manager->allocations) {
        if (!pair.second.is_locked) {
            free_tensor(pair.first);
            manager->stats.total_frees++;
        }
    }
    
    // Remove all non-locked allocations
    auto it = manager->allocations.begin();
    while (it != manager->allocations.end()) {
        if (!it->second.is_locked) {
            it = manager->allocations.erase(it);
        } else {
            ++it;
        }
    }
    
    manager->current_ram_bytes = 0;
    manager->current_gpu_bytes = 0;
    manager->stats.active_allocations = manager->allocations.size();
}

/* ============================================================================
 * AUTO-CONFIGURE IMPLEMENTATIONS
 * ============================================================================ */

EXPORT void memory_manager_auto_configure(DynamicMemoryManager* manager) {
    if (!manager) {
        return;
    }

    std::lock_guard<std::mutex> lock(manager->mtx);

    // Obter memória total
    size_t total_ram = 0, available_ram = 0;
    memory_manager_get_system_ram(&total_ram, &available_ram);

    // Obter número de CPUs
    int num_cpus = std::thread::hardware_concurrency();
    if (num_cpus == 0) {
        num_cpus = 2;  // Fallback
    }

    // Configurar baseado em RAM total
    if (total_ram <= 4ULL * 1024 * 1024 * 1024) {  // 4GB
        // Máquina com pouca RAM
        manager->max_ram_bytes = 3ULL * 1024 * 1024 * 1024;  // 3GB
        manager->max_gpu_bytes = 1ULL * 1024 * 1024 * 1024;  // 1GB
    } else if (total_ram <= 8ULL * 1024 * 1024 * 1024) {  // 8GB
        // Máquina média
        manager->max_ram_bytes = 6ULL * 1024 * 1024 * 1024;  // 6GB
        manager->max_gpu_bytes = 2ULL * 1024 * 1024 * 1024;  // 2GB
    } else if (total_ram <= 16ULL * 1024 * 1024 * 1024) {  // 16GB
        // Máquina boa
        manager->max_ram_bytes = 12ULL * 1024 * 1024 * 1024;  // 12GB
        manager->max_gpu_bytes = 4ULL * 1024 * 1024 * 1024;   // 4GB
    } else {
        // Máquina excelente
        manager->max_ram_bytes = total_ram * 75 / 100;  // 75%
        manager->max_gpu_bytes = 8ULL * 1024 * 1024 * 1024;  // 8GB
    }

    // Ajustar para dual-core
    if (num_cpus <= 2) {
        manager->max_ram_bytes = manager->max_ram_bytes * 80 / 100;
    }

    // Atualizar stats
    manager->stats.ram_max = manager->max_ram_bytes;
    manager->stats.gpu_max = manager->max_gpu_bytes;
    manager->stats.ram_available = manager->system_ram_available;

    // Atualizar memória disponível (dentro do lock)
    manager->system_ram_available = available_ram;
}

EXPORT size_t memory_manager_calculate_optimal_cache_size(DynamicMemoryManager* manager) {
    if (!manager) {
        return 512 * 1024 * 1024;  // Fallback 512MB
    }

    std::lock_guard<std::mutex> lock(manager->mtx);

    // 25% da RAM disponível no sistema
    size_t optimal_cache = manager->system_ram_available * 25 / 100;

    // Limites
    size_t min_cache = 512 * 1024 * 1024;   // 512MB
    size_t max_cache = 4096 * 1024 * 1024;  // 4GB

    if (optimal_cache < min_cache) {
        return min_cache;
    } else if (optimal_cache > max_cache) {
        return max_cache;
    } else {
        return optimal_cache;
    }
}
