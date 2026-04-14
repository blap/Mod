#ifndef KV_CACHE_H
#define KV_CACHE_H

#include "../core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Key-Value Cache for autoregressive generation.
 *
 * Stores K and V tensors for each layer to avoid recomputation.
 * Layout per layer: [max_seq_len, num_kv_heads, head_dim]
 *
 * Supports incremental updates: append new token's K/V at current position.
 */
typedef struct {
    Tensor** k_cache;  /* k_cache[layer_idx] -> [max_seq_len, num_kv_heads, head_dim] */
    Tensor** v_cache;  /* v_cache[layer_idx] -> [max_seq_len, num_kv_heads, head_dim] */
    int num_layers;
    int max_seq_len;
    int num_kv_heads;
    int head_dim;
    int current_len;   /* number of tokens currently cached */
} KVCache;

/**
 * Create a KVCache.
 */
KVCache* kv_cache_create(int num_layers, int max_seq_len, int num_kv_heads, int head_dim);

/**
 * Free KVCache.
 */
void kv_cache_free(KVCache* cache);

/**
 * Reset cache to empty (keeps allocated memory).
 */
void kv_cache_reset(KVCache* cache);

/**
 * Append K/V for a single token at the given position.
 *
 * @param cache KV cache
 * @param layer_idx Layer index
 * @param k Key data [num_kv_heads, head_dim]
 * @param v Value data [num_kv_heads, head_dim]
 * @param position Position in sequence to write to
 */
void kv_cache_append(KVCache* cache, int layer_idx, const bf16* k, const bf16* v, int position);

/**
 * Set current length (used after prefill to fix layer-counted length).
 */
void kv_cache_set_len(KVCache* cache, int len);

/**
 * Get pointer to K cache for a layer (valid entries: 0..current_len-1).
 */
const Tensor* kv_cache_get_k(const KVCache* cache, int layer_idx);

/**
 * Get pointer to V cache for a layer.
 */
const Tensor* kv_cache_get_v(const KVCache* cache, int layer_idx);

#ifdef __cplusplus
}
#endif

#endif // KV_CACHE_H
