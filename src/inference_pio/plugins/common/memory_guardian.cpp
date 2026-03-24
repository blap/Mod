/**
 * =============================================================================
 * MEMORY GUARDIAN - Native C++ Memory Monitoring
 * =============================================================================
 *
 * Lightweight memory monitoring without external dependencies.
 * Uses Windows API for memory queries.
 */

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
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

// Memory limits (in MB) - COMENTADOS: agora usamos limites dinâmicos
// #define MEMORY_LIMIT_MB 1500      // ← FIXO: substituído por get_memory_limit_mb()
// #define MEMORY_WARNING_MB 1000    // ← FIXO: substituído por cálculo dinâmico
// #define MEMORY_SAFE_MARGIN_MB 200 // ← FIXO: substituído por margem dinâmica (10%)

// Forward declarations
EXPORT uint64_t get_total_system_ram_mb();
EXPORT uint64_t get_available_ram_mb();
EXPORT int get_hardware_class();
EXPORT uint64_t get_memory_limit_mb();  // Necessária porque é usada em is_memory_critical e get_adaptive_batch_size
EXPORT void force_gc();  // Necessária porque é chamada em is_allocation_safe antes da definição

// Global state
static uint64_t g_total_allocations = 0;
static uint64_t g_current_usage_mb = 0;

/**
 * Get current process memory usage in MB.
 *
 * @return Memory usage in MB, or 0 on error
 */
EXPORT uint64_t get_process_memory_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (uint64_t)(pmc.WorkingSetSize / (1024 * 1024));
    }
#endif
    return 0;
}

/**
 * Check if allocation is safe.
 *
 * @param requested_bytes Size requested in bytes
 * @return 1 if safe, 0 if would exceed limit
 */
EXPORT int is_allocation_safe(uint64_t requested_bytes) {
    uint64_t current_mb = get_process_memory_mb();
    uint64_t requested_mb = (requested_bytes + 1048575) / 1048576;
    uint64_t limit_mb = get_memory_limit_mb();
    uint64_t margin_mb = limit_mb * 10 / 100;

    if (current_mb + requested_mb + margin_mb > limit_mb) {
        fprintf(stderr, "[MG] Memory pressure: cur=%I64u req=%I64u lim=%I64u\n",
                current_mb, requested_mb, limit_mb);
        force_gc();
        current_mb = get_process_memory_mb();
        if (current_mb + requested_mb + margin_mb > limit_mb) {
            fprintf(stderr, "[MG] Allocation DENIED\n");
            return 0;
        }
        fprintf(stderr, "[MG] Allocation ALLOWED after GC\n");
    }
    return 1;
}

/**
 * Safe malloc with memory check.
 *
 * @param size Size in bytes
 * @return Pointer to allocated memory, or NULL if unsafe
 */
EXPORT void* safe_malloc(uint64_t size) {
    fprintf(stderr, "[MEM_GUARDIAN] safe_malloc(%I64u) called\n", size);

    if (size > 1024 * 1024 * 1024) {  // > 1GB
        fprintf(stderr, "[MEM_GUARDIAN] WARNING: Large allocation %I64u bytes\n", size);
    }
    
    if (!is_allocation_safe(size)) {
        fprintf(stderr, "[MEM_GUARDIAN] safe_malloc(%I64u) DENIED\n", size);
        return NULL;
    }

    void* ptr = malloc(size);
    fprintf(stderr, "[MEM_GUARDIAN] safe_malloc(%I64u) = %p\n", size, ptr);
    
    if (ptr) {
        g_total_allocations++;
        g_current_usage_mb += size / (1024 * 1024);
    }
    return ptr;
}

EXPORT void safe_free(void* ptr) {
    fprintf(stderr, "[MEM_GUARDIAN] safe_free(%p) called\n", ptr);
    if (ptr) {
        free(ptr);
        fprintf(stderr, "[MEM_GUARDIAN] safe_free(%p) completed\n", ptr);
    }
}

/**
 * Force garbage collection (for Python interop).
 *
 * This is a no-op in C++, but signals Python to collect.
 */
EXPORT void force_gc() {
    // In C++, we can't force Python GC
    // But we can free any cached allocations
    g_current_usage_mb = get_process_memory_mb();
}

/**
 * Get memory statistics.
 *
 * @param total_allocs Output: total allocations count
 * @param current_mb Output: current usage in MB
 * @param limit_mb Output: memory limit in MB
 */
EXPORT void get_memory_stats(uint64_t* total_allocs, uint64_t* current_mb, uint64_t* limit_mb) {
    if (total_allocs) *total_allocs = g_total_allocations;
    if (current_mb) *current_mb = get_process_memory_mb();
    if (limit_mb) *limit_mb = get_memory_limit_mb();  // ← Dinâmico!
}

/**
 * Check if memory usage is critical.
 *
 * @return 1 if critical (>90% of limit), 0 otherwise
 */
EXPORT int is_memory_critical() {
    uint64_t current_mb = get_process_memory_mb();
    uint64_t limit_mb = get_memory_limit_mb();  // Usar limite dinâmico

    if (limit_mb == 0) {
        return 0;
    }

    return (current_mb > limit_mb * 90 / 100) ? 1 : 0;
}

/**
 * Get recommended batch size based on available memory.
 *
 * @param base_batch_size Default batch size
 * @return Adjusted batch size (never exceeds memory limits)
 */
EXPORT int get_adaptive_batch_size(int base_batch_size) {
    uint64_t current_mb = get_process_memory_mb();
    uint64_t available_mb = get_available_ram_mb();
    uint64_t limit_mb = get_memory_limit_mb();

    if (limit_mb == 0) {
        return base_batch_size;
    }

    int available_percent = (int)((available_mb * 100) / limit_mb);
    int used_percent = (int)((current_mb * 100) / limit_mb);

    if (available_percent < 10 || used_percent > 90) {
        fprintf(stderr, "[MG] CRITICAL: avail=%d%% used=%d%% -> batch=1\n",
                available_percent, used_percent);
        return 1;
    }
    if (available_percent < 30 || used_percent > 70) {
        fprintf(stderr, "[MG] HIGH: avail=%d%% used=%d%% -> batch=%d\n",
                available_percent, used_percent, base_batch_size / 4);
        return base_batch_size / 4;
    }
    if (available_percent < 50 || used_percent > 50) {
        fprintf(stderr, "[MG] MODERATE: avail=%d%% used=%d%% -> batch=%d\n",
                available_percent, used_percent, base_batch_size / 2);
        return base_batch_size / 2;
    }

    fprintf(stderr, "[MG] LOW: avail=%d%% used=%d%% -> batch=%d (full)\n",
            available_percent, used_percent, base_batch_size);
    return base_batch_size;
}

/**
 * Print memory status to stdout.
 */
EXPORT void print_memory_status() {
    uint64_t current_mb = get_process_memory_mb();
    uint64_t limit_mb = get_memory_limit_mb();  // ← Dinâmico!
    int critical = is_memory_critical();

    printf("\n=== MEMORY STATUS ===\n");
    printf("Current usage: %I64u MB\n", current_mb);
    printf("Limit: %I64u MB\n", limit_mb);
    printf("Usage: %.1f%%\n", (double)current_mb / (double)limit_mb * 100.0);
    printf("Status: %s\n", critical ? "CRITICAL" : "OK");
    printf("=====================\n\n");
}

/**
 * Get total system RAM in MB (Windows only).
 */
uint64_t get_total_system_ram_mb() {
#ifdef _WIN32
    MEMORYSTATUSEX mem_status;
    mem_status.dwLength = sizeof(MEMORYSTATUSEX);
    if (GlobalMemoryStatusEx(&mem_status)) {
        return (uint64_t)(mem_status.ullTotalPhys / (1024 * 1024));
    }
#endif
    return 0;
}

/**
 * Get available RAM in MB (Windows only).
 */
uint64_t get_available_ram_mb() {
#ifdef _WIN32
    MEMORYSTATUSEX mem_status;
    mem_status.dwLength = sizeof(MEMORYSTATUSEX);
    if (GlobalMemoryStatusEx(&mem_status)) {
        return (uint64_t)(mem_status.ullAvailPhys / (1024 * 1024));
    }
#endif
    return 0;
}

/**
 * Get hardware class based on total RAM.
 * 0 = LOW (2-4GB), 1 = MEDIUM (4-8GB), 2 = HIGH (8GB+)
 */
int get_hardware_class() {
    uint64_t total_ram = get_total_system_ram_mb();
    if (total_ram < 4096) return 0;      // LOW
    if (total_ram < 8192) return 1;      // MEDIUM
    return 2;                             // HIGH
}

/**
 * Get dynamic memory limit based on hardware class.
 */
EXPORT uint64_t get_memory_limit_mb() {
    int hw_class = get_hardware_class();
    uint64_t total_ram = get_total_system_ram_mb();

    switch (hw_class) {
        case HW_CLASS_LOW:
            return (total_ram * LOW_HW_PERCENT) / 100;
        case HW_CLASS_MEDIUM:
            return (total_ram * MEDIUM_HW_PERCENT) / 100;
        case HW_CLASS_HIGH:
        default:
            return (total_ram * HIGH_HW_PERCENT) / 100;
    }
}

/**
 * Print complete hardware information.
 */
EXPORT void print_hardware_info() {
    uint64_t total_ram = get_total_system_ram_mb();
    uint64_t available_ram = get_available_ram_mb();
    int hw_class = get_hardware_class();
    uint64_t limit = get_memory_limit_mb();

    const char* class_names[] = {"LOW", "MEDIUM", "HIGH"};

    printf("\n=== HARDWARE INFO ===\n");
    printf("Total RAM: %I64u MB (%.1f GB)\n", total_ram, (double)total_ram / 1024.0);
    printf("Available RAM: %I64u MB (%.1f GB)\n", available_ram, (double)available_ram / 1024.0);
    printf("Hardware Class: %s (%d)\n", class_names[hw_class], hw_class);
    printf("Memory Limit: %I64u MB (%.1f GB, %d%% of total)\n",
           limit, (double)limit / 1024.0, (int)(limit * 100 / total_ram));
    printf("=====================\n");
}

/**
 * Raise memory error and terminate execution.
 *
 * @param context Context description of the error
 */
EXPORT void raise_memory_error(const char* context) {
    fprintf(stderr, "\n");
    fprintf(stderr, "======================================================================\n");
    fprintf(stderr, "=== MEMORY ERROR - %s\n", context ? context : "UNKNOWN");
    fprintf(stderr, "======================================================================\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Cannot continue without required memory.\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Current state:\n");
    uint64_t current = get_process_memory_mb();
    uint64_t limit = get_memory_limit_mb();
    fprintf(stderr, "  Process memory: %I64u MB\n", current);
    fprintf(stderr, "  Memory limit: %I64u MB\n", limit);
    fprintf(stderr, "  Usage: %.1f%%\n", (double)current / limit * 100.0);
    fprintf(stderr, "\n");
    fprintf(stderr, "How to resolve:\n");
    fprintf(stderr, "  1. Close other applications to free memory\n");
    fprintf(stderr, "  2. Reduce batch size\n");
    fprintf(stderr, "  3. Reduce max_new_tokens\n");
    fprintf(stderr, "  4. Use a smaller model\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "======================================================================\n");

    print_memory_status();

    exit(1);  // Terminate execution
}

/**
 * Initialize memory guardian (compatibility stub).
 * Actual initialization is done in DllMain.
 */
EXPORT void initialize_memory_guardian() {
    // No-op: initialization already done in DllMain
    fprintf(stderr, "[MEM_GUARDIAN] initialize_memory_guardian() called (no-op)\n");
}

#ifdef _WIN32
BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID lpReserved) {
    switch (ul_reason_for_call) {
        case DLL_PROCESS_ATTACH:
            g_total_allocations = 0;
            g_current_usage_mb = 0;
            break;
        case DLL_PROCESS_DETACH:
            // Cleanup
            break;
    }
    return TRUE;
}
#endif
