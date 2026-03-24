/**
 * =============================================================================
 * MEMORY GUARDIAN HEADER - Include em todos os arquivos C++
 * =============================================================================
 *
 * Uso: #include "memory_guardian.h" no inicio de cada arquivo C++
 *
 * Fornece:
 * - is_allocation_safe(size_bytes) - Verifica se alocacao e segura
 * - safe_malloc(size) - Malloc com verificacao de memoria
 * - print_memory_status() - Imprime status de memoria
 * - get_process_memory_mb() - Uso atual de memoria em MB
 * - get_total_system_ram_mb() - RAM total do sistema
 * - get_available_ram_mb() - RAM disponível atual
 * - get_hardware_class() - Classificacao de hardware (0=baixo, 1=medio, 2=alto)
 * - get_memory_limit_mb() - Limite dinamico baseado em hardware
 * - get_adaptive_batch_size() - Batch size ajustado em tempo real
 * =============================================================================
 */

#ifndef MEMORY_GUARDIAN_H
#define MEMORY_GUARDIAN_H

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// Hardware classification constants
#define HW_CLASS_LOW 0    // 2-4GB RAM
#define HW_CLASS_MEDIUM 1 // 4-8GB RAM
#define HW_CLASS_HIGH 2   // 8GB+ RAM

// Memory percentage thresholds based on hardware class
#define LOW_HW_PERCENT 30
#define MEDIUM_HW_PERCENT 50
#define HIGH_HW_PERCENT 70

// Dynamic memory limit (calculated at runtime)
static uint64_t _dynamic_memory_limit_mb = 0;

/**
 * Get total system RAM in MB.
 * Windows: GlobalMemoryStatusEx
 * Linux: /proc/meminfo
 * macOS: sysctl
 */
static inline uint64_t get_total_system_ram_mb() {
#ifdef _WIN32
    MEMORYSTATUSEX mem_status;
    mem_status.dwLength = sizeof(MEMORYSTATUSEX);
    
    if (GlobalMemoryStatusEx(&mem_status)) {
        return (uint64_t)(mem_status.ullTotalPhys / (1024 * 1024));
    }
    return 0;
    
#elif defined(__linux__)
    FILE* fp = fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    
    uint64_t total_kb = 0;
    char line[256];
    
    while (fgets(line, sizeof(line), fp)) {
        if (sscanf(line, "MemTotal: %lu kB", &total_kb) == 1) {
            fclose(fp);
            return total_kb / 1024;
        }
    }
    
    fclose(fp);
    return 0;
    
#elif defined(__APPLE__)
    #include <sys/sysctl.h>
    uint64_t total_ram = 0;
    size_t len = sizeof(total_ram);
    
    if (sysctlbyname("hw.memsize", &total_ram, &len, NULL, 0) == 0) {
        return total_ram / (1024 * 1024);
    }
    return 0;
#else
    return 0;
#endif
}

/**
 * Get available RAM in MB (currently free).
 * Windows: GlobalMemoryStatusEx
 * Linux: /proc/meminfo (MemAvailable)
 * macOS: vm_statistics
 */
static inline uint64_t get_available_ram_mb() {
#ifdef _WIN32
    MEMORYSTATUSEX mem_status;
    mem_status.dwLength = sizeof(MEMORYSTATUSEX);
    
    if (GlobalMemoryStatusEx(&mem_status)) {
        return (uint64_t)(mem_status.ullAvailPhys / (1024 * 1024));
    }
    return 0;
    
#elif defined(__linux__)
    FILE* fp = fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    
    uint64_t available_kb = 0;
    char line[256];
    
    while (fgets(line, sizeof(line), fp)) {
        if (sscanf(line, "MemAvailable: %lu kB", &available_kb) == 1) {
            fclose(fp);
            return available_kb / 1024;
        }
    }
    
    // Fallback: MemFree + Buffers + Cached
    uint64_t free_kb = 0, buffers_kb = 0, cached_kb = 0;
    rewind(fp);
    
    while (fgets(line, sizeof(line), fp)) {
        sscanf(line, "MemFree: %lu kB", &free_kb);
        sscanf(line, "Buffers: %lu kB", &buffers_kb);
        sscanf(line, "Cached: %lu kB", &cached_kb);
    }
    
    fclose(fp);
    return (free_kb + buffers_kb + cached_kb) / 1024;
    
#elif defined(__APPLE__)
    #include <mach/mach.h>
    #include <unistd.h>
    
    vm_statistics64_data_t vm_stats;
    mach_msg_type_number_t count = sizeof(vm_stats) / sizeof(integer_t);
    
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, 
                          (host_info64_t)&vm_stats, &count) == KERN_SUCCESS) {
        uint64_t free_pages = vm_stats.free_count + vm_stats.inactive_count;
        uint64_t page_size = getpagesize();
        return (free_pages * page_size) / (1024 * 1024);
    }
    return 0;
#else
    return 0;
#endif
}

/**
 * Classify hardware based on total RAM.
 * Returns:
 *   0 = baixo (2-4GB)
 *   1 = médio (4-8GB)
 *   2 = alto (8GB+)
 */
static inline int get_hardware_class() {
    uint64_t total_ram_mb = get_total_system_ram_mb();
    
    if (total_ram_mb == 0) {
        // Fallback seguro: assumir medio
        return HW_CLASS_MEDIUM;
    }
    
    if (total_ram_mb < 4096) {
        return HW_CLASS_LOW;    // 2-4GB
    } else if (total_ram_mb < 8192) {
        return HW_CLASS_MEDIUM; // 4-8GB
    } else {
        return HW_CLASS_HIGH;   // 8GB+
    }
}

/**
 * Get dynamic memory limit based on hardware class.
 * Returns limit in MB.
 */
static inline uint64_t get_memory_limit_mb() {
    int hw_class = get_hardware_class();
    uint64_t total_ram = get_total_system_ram_mb();
    
    if (total_ram == 0) {
        return 1500;  // Fallback para limite fixo
    }
    
    switch(hw_class) {
        case HW_CLASS_LOW:
            return total_ram * LOW_HW_PERCENT / 100;   // 30%
        case HW_CLASS_MEDIUM:
            return total_ram * MEDIUM_HW_PERCENT / 100; // 50%
        case HW_CLASS_HIGH:
            return total_ram * HIGH_HW_PERCENT / 100;   // 70%
        default:
            return 1500;  // Fallback
    }
}

/**
 * Initialize dynamic memory limit (call once at startup).
 */
static inline void initialize_memory_guardian() {
    _dynamic_memory_limit_mb = get_memory_limit_mb();
    int hw_class = get_hardware_class();
    uint64_t total_ram = get_total_system_ram_mb();
    
    printf("\n=== MEMORY GUARDIAN INITIALIZED ===\n");
    printf("Total RAM: %I64u MB\n", (uint64_t)total_ram);
    printf("Hardware Class: %s\n", 
           hw_class == HW_CLASS_LOW ? "LOW (2-4GB)" :
           hw_class == HW_CLASS_MEDIUM ? "MEDIUM (4-8GB)" : "HIGH (8GB+)");
    printf("Memory Limit: %I64u MB (%d%% of total)\n", 
           (uint64_t)_dynamic_memory_limit_mb,
           hw_class == HW_CLASS_LOW ? LOW_HW_PERCENT :
           hw_class == HW_CLASS_MEDIUM ? MEDIUM_HW_PERCENT : HIGH_HW_PERCENT);
    printf("====================================\n\n");
}

/**
 * Get current process memory usage in MB.
 */
static inline uint64_t get_process_memory_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (uint64_t)(pmc.WorkingSetSize / (1024 * 1024));
    }
#endif
    return 0;
}

/**
 * Get adaptive batch size based on available memory.
 * Adjusts in real-time based on current memory pressure.
 */
static inline int get_adaptive_batch_size(int base_size) {
    uint64_t available = get_available_ram_mb();
    uint64_t limit = get_memory_limit_mb();
    
    if (limit == 0) {
        return base_size;  // Fallback
    }
    
    // Check critical: less than 10% available
    if (available < limit * 10 / 100) {
        return 1;  // Crítico: batch 1
    }
    
    // Check low: less than 30% available
    if (available < limit * 30 / 100) {
        int reduced = base_size / 4;
        return (reduced < 1) ? 1 : reduced;  // Baixo: reduzir
    }
    
    // Check medium: less than 50% available
    if (available < limit * 50 / 100) {
        int reduced = base_size / 2;
        return (reduced < 1) ? 1 : reduced;  // Médio: manter metade
    }
    
    return base_size;  // Alto: batch completo
}

/**
 * Check if memory usage is critical (>90% of limit).
 */
static inline int is_memory_critical() {
    uint64_t current_mb = get_process_memory_mb();
    uint64_t limit = get_memory_limit_mb();
    
    if (limit == 0) {
        return 0;  // Fallback
    }
    
    return (current_mb > limit * 9 / 10);
}

/**
 * Check if allocation is safe.
 * Returns 1 if safe, 0 if would exceed limit.
 */
static inline int is_allocation_safe(uint64_t requested_bytes) {
    uint64_t current_mb = get_process_memory_mb();
    uint64_t requested_mb = requested_bytes / (1024 * 1024);
    uint64_t limit = get_memory_limit_mb();
    uint64_t projected = current_mb + requested_mb;

    // Add safety margin (10% of limit)
    uint64_t safety_margin = limit / 10;
    
    if (projected + safety_margin > limit) {
        printf("[MEM GUARD] Allocation denied: projected %I64uMB > limit %I64uMB\n",
               (uint64_t)projected, (uint64_t)(limit - safety_margin));
        return 0;
    }

    // Warning if approaching limit (>70%)
    if (projected > limit * 7 / 10) {
        printf("[MEM GUARD WARNING] High memory: %I64uMB (limit: %I64uMB, %.1f%%)\n",
               (uint64_t)projected, (uint64_t)limit,
               (double)projected / (double)limit * 100.0);
    }

    return 1;
}

/**
 * Safe malloc with memory check.
 * Returns NULL if allocation would exceed limit.
 */
static inline void* safe_malloc(uint64_t size) {
    if (!is_allocation_safe(size)) {
        return NULL;
    }
    return malloc(size);
}

/**
 * Print hardware and memory status to stdout.
 */
static inline void print_hardware_info() {
    uint64_t total_ram = get_total_system_ram_mb();
    uint64_t available_ram = get_available_ram_mb();
    uint64_t current_usage = get_process_memory_mb();
    uint64_t limit = get_memory_limit_mb();
    int hw_class = get_hardware_class();
    
    printf("\n");
    printf("=== HARDWARE AND MEMORY STATUS ===\n");
    printf("Total System RAM: %I64u MB (%.1f GB)\n", 
           (uint64_t)total_ram, (double)total_ram / 1024.0);
    printf("Available RAM: %I64u MB (%.1f GB)\n", 
           (uint64_t)available_ram, (double)available_ram / 1024.0);
    printf("Current Process Usage: %I64u MB\n", (uint64_t)current_usage);
    printf("Hardware Class: %s\n", 
           hw_class == HW_CLASS_LOW ? "LOW (2-4GB)" :
           hw_class == HW_CLASS_MEDIUM ? "MEDIUM (4-8GB)" : "HIGH (8GB+)");
    printf("Memory Limit: %I64u MB (%d%% of total)\n", 
           (uint64_t)limit,
           hw_class == HW_CLASS_LOW ? LOW_HW_PERCENT :
           hw_class == HW_CLASS_MEDIUM ? MEDIUM_HW_PERCENT : HIGH_HW_PERCENT);
    printf("Usage: %.1f%% of limit\n", 
           (double)current_usage / (double)limit * 100.0);
    printf("Status: %s\n", is_memory_critical() ? "CRITICAL" : "OK");
    printf("===================================\n");
    printf("\n");
}

/**
 * Print memory status to stdout.
 */
static inline void print_memory_status() {
    print_hardware_info();
}

/**
 * Raise memory error and terminate program.
 * DO NOT RETURN - forces program exit.
 */
static inline void raise_memory_error(const char* context) {
    fprintf(stderr, "\n");
    fprintf(stderr, "==========================================================\n");
    fprintf(stderr, "=== MEMORY ERROR - CRITICAL FAILURE                     ===\n");
    fprintf(stderr, "==========================================================\n");
    fprintf(stderr, "\n");
    if (context) {
        fprintf(stderr, "Context: %s\n", context);
        fprintf(stderr, "\n");
    }
    
    uint64_t current_mb = get_process_memory_mb();
    uint64_t limit = get_memory_limit_mb();
    
    fprintf(stderr, "Current memory usage: %I64u MB\n", (uint64_t)current_mb);
    fprintf(stderr, "Memory limit: %I64u MB\n", (uint64_t)limit);
    fprintf(stderr, "Usage: %.1f%% of limit\n", 
            (double)current_mb / (double)limit * 100.0);
    fprintf(stderr, "\n");
    fprintf(stderr, "Cannot continue without required optimizations.\n");
    fprintf(stderr, "Please ensure all DLLs are properly installed.\n");
    fprintf(stderr, "\n");
    print_hardware_info();
    fprintf(stderr, "==========================================================\n");
    fprintf(stderr, "=== PROGRAM TERMINATED DUE TO MEMORY ERROR              ===\n");
    fprintf(stderr, "==========================================================\n");
    exit(1);  // Force termination - NO FALLBACK
}

#endif // MEMORY_GUARDIAN_H
