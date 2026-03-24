/**
 * Test file for memory_guardian.h
 * Compile: cl.exe memory_guardian_test.cpp /link /OUT:memory_guardian_test.exe
 */

#include "memory_guardian.h"

int main() {
    printf("=== Memory Guardian Test ===\n\n");
    
    // Initialize
    initialize_memory_guardian();
    
    // Test functions
    printf("Testing functions:\n");
    
    uint64_t total_ram = get_total_system_ram_mb();
    printf("  Total RAM: %I64u MB (%.1f GB)\n", total_ram, (double)total_ram / 1024.0);
    
    uint64_t available_ram = get_available_ram_mb();
    printf("  Available RAM: %I64u MB (%.1f GB)\n", available_ram, (double)available_ram / 1024.0);
    
    int hw_class = get_hardware_class();
    printf("  Hardware Class: %d (0=low, 1=medium, 2=high)\n", hw_class);
    
    uint64_t limit = get_memory_limit_mb();
    printf("  Memory Limit: %I64u MB\n", limit);
    
    uint64_t current = get_process_memory_mb();
    printf("  Current Process Memory: %I64u MB\n", current);
    
    int critical = is_memory_critical();
    printf("  Is Critical: %d\n", critical);
    
    int adaptive_batch = get_adaptive_batch_size(16);
    printf("  Adaptive Batch Size (base=16): %d\n", adaptive_batch);
    
    printf("\n");
    print_hardware_info();
    
    printf("\n=== Test Complete ===\n");
    
    return 0;
}
