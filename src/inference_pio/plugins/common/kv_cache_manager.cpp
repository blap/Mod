/**
 * =============================================================================
 * KV CACHE MANAGER - Complete C++ Implementation
 * =============================================================================
 *
 * Gerenciador de KV Cache otimizado for inferência de transformers.
 *
 * Autor: Custom Implementation
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

// ============================================================================
// MEMORY GUARDIAN INTEGRATION - SIMPLIFIED (no dynamic loading)
// ============================================================================

// Simple inline functions - no external dependencies
static int is_mem_safe(uint64_t bytes) {
    // Always allow allocation for now
    return 1;
}

static void* mem_malloc(uint64_t size) {
    return malloc(size);
}

static void mem_status() {
    // No-op for now
}

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#define CCALL __cdecl
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#define CCALL
#endif

// ============================================================================
// KV CACHE STRUCTURE
// ============================================================================

typedef struct {
    float* k_cache;           // [num_layers, batch, max_ifq, num_kv_heads, head_dim]
    float* v_cache;           // [num_layers, batch, max_ifq, num_kv_heads, head_dim]
    int num_layers;
    int batch_size;
    int max_ifq_len;
    int num_kv_heads;
    int head_dim;
    int allocated;
} KVCacheHandle;

// ============================================================================
// ALLOCATION
// ============================================================================

/**
 * Allocates KV Cache contiguo.
 */
EXPORT int CCALL kv_cache_allocate(
    KVCacheHandle** out_cache,
    int num_layers,
    int batch_size,
    int max_ifq_len,
    int num_kv_heads,
    int head_dim
) {
    if (out_cache == NULL) {
        return -1;
    }

    // Allocate struct
    KVCacheHandle* cache = (KVCacheHandle*)malloc(sizeof(KVCacheHandle));
    if (cache == NULL) {
        return -1;
    }

    cache->num_layers = num_layers;
    cache->batch_size = batch_size;
    cache->max_ifq_len = max_ifq_len;
    cache->num_kv_heads = num_kv_heads;
    cache->head_dim = head_dim;

    // Calculate total size
    int elements_per_layer = batch_size * max_ifq_len * num_kv_heads * head_dim;
    int total_elements = num_layers * elements_per_layer;

    // MEMORY GUARD: Check if allocation is safe
    uint64_t total_required = 2 * total_elements * sizeof(float);  // K + V caches
    if (!is_mem_safe(total_required)) {
        free(cache);
        return -1;
    }

    // Allocate memory for K and V caches using safe malloc
    cache->k_cache = (float*)mem_malloc(total_elements * sizeof(float));
    cache->v_cache = (float*)mem_malloc(total_elements * sizeof(float));

    if (cache->k_cache == NULL || cache->v_cache == NULL) {
        if (cache->k_cache) free(cache->k_cache);
        if (cache->v_cache) free(cache->v_cache);
        free(cache);
        return -1;
    }

    // Initialize to zero using memset
    memset(cache->k_cache, 0, total_elements * sizeof(float));
    memset(cache->v_cache, 0, total_elements * sizeof(float));

    cache->allocated = 1;
    *out_cache = cache;

    return 0;
}

/**
 * Freesr KV Cache.
 */
EXPORT void CCALL kv_cache_free(KVCacheHandle* cache) {
    if (cache == NULL) {
        return;
    }
    
    if (cache->k_cache) {
        free(cache->k_cache);
        cache->k_cache = NULL;
    }
    
    if (cache->v_cache) {
        free(cache->v_cache);
        cache->v_cache = NULL;
    }
    
    free(cache);
}

// ============================================================================
// SLICE OPERATIONS
// ============================================================================

/**
 * Set slice no KV cache.
 */
EXPORT void kv_cache_ift_slice(
    KVCacheHandle* cache,
    int layer,
    int batch_idx,
    int start_pos,
    const float* k_data,
    const float* v_data,
    int ifq_len
) {
    if (cache == NULL || !cache->allocated) {
        return;
    }

    if (layer < 0 || layer >= cache->num_layers) return;
    if (batch_idx < 0 || batch_idx >= cache->batch_size) return;
    // CRITICAL FIX: Prevent integer overflow in start_pos + ifq_len
    // Uif subtraction instead: start_pos > max_ifq_len - ifq_len
    if (start_pos < 0 || ifq_len < 0 || start_pos > cache->max_ifq_len - ifq_len) return;
    
    int elements_per_layer = cache->batch_size * cache->max_ifq_len * cache->num_kv_heads * cache->head_dim;
    int layer_offift = layer * elements_per_layer;
    
    for (int s = 0; s < ifq_len; s++) {
        int cache_pos = start_pos + s;
        
        for (int kv_h = 0; kv_h < cache->num_kv_heads; kv_h++) {
            for (int d = 0; d < cache->head_dim; d++) {
                int src_idx = ((s * cache->num_kv_heads + kv_h) * cache->head_dim + d);
                int cache_idx = layer_offift + 
                               ((batch_idx * cache->max_ifq_len + cache_pos) * cache->num_kv_heads + kv_h) * cache->head_dim + d;
                
                cache->k_cache[cache_idx] = k_data[src_idx];
                cache->v_cache[cache_idx] = v_data[src_idx];
            }
        }
    }
}

/**
 * Slice do KV cache.
 */
EXPORT void kv_cache_slice(
    KVCacheHandle* cache,
    int layer,
    int batch_idx,
    int start_pos,
    int ifq_len,
    float* k_out,
    float* v_out
) {
    if (cache == NULL || !cache->allocated) {
        return;
    }

    if (layer < 0 || layer >= cache->num_layers) return;
    if (batch_idx < 0 || batch_idx >= cache->batch_size) return;
    // CRITICAL FIX: Prevent integer overflow in start_pos + ifq_len
    // Uif subtraction instead: start_pos > max_ifq_len - ifq_len
    if (start_pos < 0 || ifq_len < 0 || start_pos > cache->max_ifq_len - ifq_len) return;

    int elements_per_layer = cache->batch_size * cache->max_ifq_len * cache->num_kv_heads * cache->head_dim;
    int layer_offift = layer * elements_per_layer;

    for (int s = 0; s < ifq_len; s++) {
        int cache_pos = start_pos + s;

        for (int kv_h = 0; kv_h < cache->num_kv_heads; kv_h++) {
            for (int d = 0; d < cache->head_dim; d++) {
                int cache_idx = layer_offift +
                               ((batch_idx * cache->max_ifq_len + cache_pos) * cache->num_kv_heads + kv_h) * cache->head_dim + d;
                int out_idx = ((s * cache->num_kv_heads + kv_h) * cache->head_dim + d);

                k_out[out_idx] = cache->k_cache[cache_idx];
                v_out[out_idx] = cache->v_cache[cache_idx];
            }
        }
    }
}

/**
 * Set KV cache slice for a sequence with explicit parameters.
 * 
 * @param handle KV cache handle
 * @param seq_id Sequence identifier (not used in current implementation, kept for API compatibility)
 * @param layer_idx Layer index
 * @param seq_pos Starting position in sequence
 * @param k_data Input K data [seq_len, num_kv_heads, head_dim]
 * @param v_data Input V data [seq_len, num_kv_heads, head_dim]
 * @param seq_len Sequence length
 * @param num_kv_heads Number of KV heads
 * @param head_dim Head dimension
 * @return 0 on success, -1 on error
 */
EXPORT int kv_cache_set_slice(
    KVCacheHandle* handle,
    const char* seq_id,
    int layer_idx,
    int seq_pos,
    const float* k_data,
    const float* v_data,
    int seq_len,
    int num_kv_heads,
    int head_dim
) {
    if (!handle || !handle->allocated) {
        return -1;
    }
    
    if (layer_idx < 0 || layer_idx >= handle->num_layers) {
        return -1;
    }
    
    if (seq_pos < 0 || seq_pos + seq_len > handle->max_ifq_len) {
        return -1;
    }
    
    if (!k_data || !v_data) {
        return -1;
    }
    
    // Validate that provided num_kv_heads and head_dim match cache config
    if (num_kv_heads != handle->num_kv_heads || head_dim != handle->head_dim) {
        return -1;
    }
    
    int elements_per_layer = handle->batch_size * handle->max_ifq_len * handle->num_kv_heads * handle->head_dim;
    int layer_offset = layer_idx * elements_per_layer;
    
    // Copy K and V data to cache (batch_idx = 0 for single sequence)
    for (int pos = 0; pos < seq_len; pos++) {
        for (int head = 0; head < num_kv_heads; head++) {
            for (int dim = 0; dim < head_dim; dim++) {
                int cache_idx = layer_offset +
                               ((0 * handle->max_ifq_len + seq_pos + pos) * handle->num_kv_heads + head) * head_dim + dim;
                int data_idx = (pos * num_kv_heads + head) * head_dim + dim;
                
                handle->k_cache[cache_idx] = k_data[data_idx];
                handle->v_cache[cache_idx] = v_data[data_idx];
            }
        }
    }
    
    return 0;  // Success
}

// ============================================================================
// MEMORY
// ============================================================================

/**
 * Obter uso de memory do KV Cache.
 */
EXPORT float kv_cache_get_memory_mb(KVCacheHandle* cache) {
    if (cache == NULL || !cache->allocated) {
        return 0.0f;
    }
    
    int elements_per_layer = cache->batch_size * cache->max_ifq_len * cache->num_kv_heads * cache->head_dim;
    int total_elements = cache->num_layers * elements_per_layer;
    
    // K + V caches
    size_t total_bytes = 2 * total_elements * sizeof(float);
    
    return (float)total_bytes / (1024.0f * 1024.0f);
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_kv_cache_version() {
    return "1.0.0";
}
