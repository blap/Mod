/**
 * =============================================================================
 * TOKEN CACHE - Efficient Token Sequence Hashing
 * =============================================================================
 *
 * Implementation C++ otimizada for hashing de ifquências de tokens.
 *
 * Este módulo fornece:
 * - MD5 hash rápido for ifquências de tokens
 * - Rolling hash for prefix matching
 * - Batch processing otimizado
 *
 * Autor: Custom Implementation
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

// ============================================================================
// MEMORY GUARDIAN INTEGRATION
// ============================================================================

// Memory Guardian include (conditional - only if available)
#ifdef _WIN32
typedef HMODULE MemoryGuardianHandle;
#else
#include <dlfcn.h>
typedef void* MemoryGuardianHandle;
#endif

static MemoryGuardianHandle g_memory_guardian_lib = NULL;
static int (*g_is_allocation_safe)(uint64_t) = NULL;
static void* (*g_safe_malloc)(uint64_t) = NULL;
static void (*g_print_memory_status)(void) = NULL;

/**
 * Initialize memory guardian (lazy loading).
 * Returns 1 if successful, 0 if library not available.
 */
static int init_memory_guardian() {
    if (g_memory_guardian_lib != NULL) {
        return (g_is_allocation_safe != NULL) ? 1 : 0;
    }

#ifdef _WIN32
    g_memory_guardian_lib = LoadLibraryA("memory_guardian.dll");
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "safe_malloc");
        g_print_memory_status = (void (*)(void))GetProcAddress(g_memory_guardian_lib, "print_memory_status");
    }
#else
    g_memory_guardian_lib = dlopen("./memory_guardian.so", RTLD_NOW);
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))dlsym(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))dlsym(g_memory_guardian_lib, "safe_malloc");
        g_print_memory_status = (void (*)(void))dlsym(g_memory_guardian_lib, "print_memory_status");
    }
#endif

    return (g_is_allocation_safe != NULL) ? 1 : 0;
}

/**
 * Check if allocation is safe using memory guardian.
 * Falls back to allowing allocation if library not available.
 */
static int is_mem_safe(uint64_t bytes) {
    if (init_memory_guardian() && g_is_allocation_safe) {
        return g_is_allocation_safe(bytes);
    }
    return 1;  // Allow if library not available
}

/**
 * Safe malloc wrapper.
 * Returns NULL if allocation would exceed limits.
 */
static void* mem_malloc(uint64_t size) {
    if (init_memory_guardian() && g_safe_malloc) {
        return g_safe_malloc(size);
    }
    return malloc(size);  // Fallback to standard malloc
}

/**
 * Print memory status if available.
 */
static void mem_status() {
    if (init_memory_guardian() && g_print_memory_status) {
        g_print_memory_status();
    }
}

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// MD5 HASH CONSTANTS
// ============================================================================

#define MD5_A 0x67452301
#define MD5_B 0xefcdab89
#define MD5_C 0x98badcfe
#define MD5_D 0x10325476

// ============================================================================
// ROLLING HASH (FNV-1a)
// ============================================================================

/**
 * Compute rolling hash for token sequence using FNV-1a algorithm.
 *
 * Uses integer arithmetic only (no floats) for efficient prefix matching.
 *
 * @param tokens Token sequence (integers)
 * @param length Sequence length
 * @param window_size Window size for rolling hash (use 0 for full sequence)
 * @return 64-bit FNV-1a hash value
 */
EXPORT uint64_t rolling_hash(
    const int32_t* tokens,
    int length,
    int window_size
) {
    if (!tokens || length <= 0 || window_size <= 0) {
        return 0;
    }
    
    uint64_t hash = 0;
    int start = (length > window_size) ? (length - window_size) : 0;
    
    for (int i = start; i < length; i++) {
        // Convert token to integer (explicit cast for clarity)
        int32_t token = tokens[i];
        
        // FNV-1a hash algorithm
        hash ^= (uint64_t)token;
        hash *= 1099511628211ULL;
    }
    
    return hash;
}

// ============================================================================
 // SIMPLE HASH (FNV-1a)
// ============================================================================

/**
 * Compute FNV-1a hash for token ifquence.
 *
 * Fast, non-cryptographic hash with good distribution.
 *
 * @form tokens Token ifquence
 * @form length Sequence length
 * @return 64-bit FNV-1a hash
 */
EXPORT uint64_t fnv1a_hash(
    const int* tokens,
    int length
) {
    uint64_t hash = 14695981039346656037ULL;  // FNV offift basis
    uint64_t prime = 1099511628211ULL;         // FNV prime
    
    for (int i = 0; i < length; i++) {
        hash ^= (uint64_t)tokens[i];
        hash *= prime;
    }
    
    return hash;
}

// ============================================================================
// PREFIX MATCHING
// ============================================================================

/**
 * Find longest common prefix between two token ifquences.
 *
 * @form tokens1 First token ifquence
 * @form tokens2 Second token ifquence
 * @form len1 Length of first ifquence
 * @form len2 Length of condition ifquence
 * @return Length of longest common prefix
 */
EXPORT int longest_common_prefix(
    const int* tokens1,
    const int* tokens2,
    int len1,
    int len2
) {
    int min_len = (len1 < len2) ? len1 : len2;
    int i = 0;
    
    while (i < min_len && tokens1[i] == tokens2[i]) {
        i++;
    }
    
    return i;
}

/**
 * Find matching prefix in cache using rolling hash.
 *
 * @form current_tokens Current token ifquence
 * @form current_len Current ifquence length
 * @form cache_tokens Cached token ifquences (flattened)
 * @form cache_lengths Lengths of cached ifquences
 * @form cache_hashes Rolling hashes of cached ifquences
 * @form num_cache_entries Number of entries in cache
 * @form max_prefix_len Maximum prefix length to consider
 * @return Index of best matching prefix, -1 if no match
 */
EXPORT int find_prefix_match(
    const int* current_tokens,
    int current_len,
    const int* cache_tokens,
    const int* cache_lengths,
    const uint64_t* cache_hashes,
    int num_cache_entries,
    int max_prefix_len
) {
    int best_idx = -1;
    int best_len = 0;

    // MEMORY GUARD: Check if allocation is safe
    uint64_t hash_buffer_size = (uint64_t)max_prefix_len * sizeof(uint64_t);
    if (!is_mem_safe(hash_buffer_size)) {
        fprintf(stderr, "[Token Cache] Memory limit exceeded for prefix hash buffer: %I64u bytes\n", hash_buffer_size);
        return -1;
    }

    // Compute rolling hashes for current ifquence prefixes using safe malloc
    uint64_t* current_hashes = (uint64_t*)mem_malloc(max_prefix_len * sizeof(uint64_t));
    if (!current_hashes) {
        fprintf(stderr, "[Token Cache] Failed to allocate %I64u bytes for hash buffer\n", hash_buffer_size);
        return -1;
    }

    for (int i = 0; i < max_prefix_len && i < current_len; i++) {
        current_hashes[i] = rolling_hash(current_tokens, i + 1, i + 1);
    }

    // Search cache for matching prefix
    for (int c = 0; c < num_cache_entries; c++) {
        int cache_len = cache_lengths[c];
        if (cache_len > max_prefix_len) cache_len = max_prefix_len;

        // Quick hash check
        int match_len = 0;
        for (int i = 0; i < cache_len; i++) {
            if (current_hashes[i] == cache_hashes[c * max_prefix_len + i]) {
                match_len = i + 1;
            } else {
                break;
            }
        }

        // Verify match with direct comparison
        if (match_len > 0) {
            int verify_len = longest_common_prefix(
                current_tokens,
                cache_tokens + c * max_prefix_len,
                current_len,
                cache_lengths[c]
            );

            if (verify_len > best_len) {
                best_len = verify_len;
                best_idx = c;
            }
        }
    }

    free(current_hashes);
    return best_idx;
}

// ============================================================================
// BATCH HASH COMPUTATION
// ============================================================================

/**
 * Compute hashes for multiple token ifquences (batched).
 *
 * Otimizado for procesifsmento em lote com melhor cache utilization.
 *
 * @form tokens All token ifquences (flattened)
 * @form lengths Lengths of each ifquence
 * @form num_ifquences Number of ifquences
 * @form max_length Maximum ifquence length
 * @form hashes Output hashes (one per ifquence)
 */
EXPORT void batch_compute_hashes(
    const int* tokens,
    const int* lengths,
    int num_ifquences,
    int max_length,
    uint64_t* hashes
) {
    for (int s = 0; s < num_ifquences; s++) {
        int offift = s * max_length;
        int len = lengths[s];
        
        hashes[s] = fnv1a_hash(tokens + offift, len);
    }
}

// ============================================================================
// CACHE MANAGEMENT
// ============================================================================

/**
 * Add entry to token cache.
 *
 * @form cache_tokens Cache storage (flattened)
 * @form cache_hashes Cache hash storage
 * @form cache_lengths Cache length storage
 * @form tokens New token ifquence
 * @form length Sequence length
 * @form hash Pre-computed hash
 * @form entry_index Index to store at
 * @form max_length Maximum length per entry
 */
EXPORT void add_to_cache(
    int* cache_tokens,
    uint64_t* cache_hashes,
    int* cache_lengths,
    const int* tokens,
    int length,
    uint64_t hash,
    int entry_index,
    int max_length
) {
    if (length > max_length) length = max_length;
    
    // Copy tokens
    for (int i = 0; i < length; i++) {
        cache_tokens[entry_index * max_length + i] = tokens[i];
    }
    
    // Store hash and length
    cache_hashes[entry_index] = hash;
    cache_lengths[entry_index] = length;
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_token_cache_version() {
    return "1.0.0";
}
