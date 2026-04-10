#include "kv_cache.h"
#include <stdlib.h>
#include <string.h>

KVCache* kv_cache_create(int num_layers, int max_seq_len, int num_kv_heads, int head_dim) {
    KVCache* cache = (KVCache*)calloc(1, sizeof(KVCache));
    if (!cache) return NULL;

    cache->num_layers = num_layers;
    cache->max_seq_len = max_seq_len;
    cache->num_kv_heads = num_kv_heads;
    cache->head_dim = head_dim;
    cache->current_len = 0;

    cache->k_cache = (Tensor**)calloc(num_layers, sizeof(Tensor*));
    cache->v_cache = (Tensor**)calloc(num_layers, sizeof(Tensor*));
    if (!cache->k_cache || !cache->v_cache) {
        kv_cache_free(cache);
        return NULL;
    }

    int shape[] = {max_seq_len, num_kv_heads, head_dim};
    for (int i = 0; i < num_layers; i++) {
        cache->k_cache[i] = tensor_create(3, shape);
        cache->v_cache[i] = tensor_create(3, shape);
        if (!cache->k_cache[i] || !cache->v_cache[i]) {
            kv_cache_free(cache);
            return NULL;
        }
    }

    return cache;
}

void kv_cache_free(KVCache* cache) {
    if (!cache) return;
    if (cache->k_cache) {
        for (int i = 0; i < cache->num_layers; i++) {
            tensor_free(cache->k_cache[i]);
        }
        free(cache->k_cache);
    }
    if (cache->v_cache) {
        for (int i = 0; i < cache->num_layers; i++) {
            tensor_free(cache->v_cache[i]);
        }
        free(cache->v_cache);
    }
    free(cache);
}

void kv_cache_reset(KVCache* cache) {
    if (!cache) return;
    cache->current_len = 0;
    for (int i = 0; i < cache->num_layers; i++) {
        if (cache->k_cache[i]) tensor_zero(cache->k_cache[i]);
        if (cache->v_cache[i]) tensor_zero(cache->v_cache[i]);
    }
}

void kv_cache_append(KVCache* cache, int layer_idx, const bf16* k, const bf16* v) {
    if (!cache || layer_idx < 0 || layer_idx >= cache->num_layers) return;
    if (cache->current_len >= cache->max_seq_len) return;

    int pos = cache->current_len;
    int kv_size = cache->num_kv_heads * cache->head_dim;

    if (cache->k_cache[layer_idx]) {
        memcpy(&cache->k_cache[layer_idx]->data[pos * kv_size], k,
               kv_size * sizeof(bf16));
    }
    if (cache->v_cache[layer_idx]) {
        memcpy(&cache->v_cache[layer_idx]->data[pos * kv_size], v,
               kv_size * sizeof(bf16));
    }

    cache->current_len++;
}

const Tensor* kv_cache_get_k(const KVCache* cache, int layer_idx) {
    if (!cache || layer_idx < 0 || layer_idx >= cache->num_layers) return NULL;
    return cache->k_cache[layer_idx];
}

const Tensor* kv_cache_get_v(const KVCache* cache, int layer_idx) {
    if (!cache || layer_idx < 0 || layer_idx >= cache->num_layers) return NULL;
    return cache->v_cache[layer_idx];
}
