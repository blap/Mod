/**
 * Buffer Pool Implementation - Reutiliza??o de Mem?ria para Qwen3-VL-2B
 * 
 * Otimiza??o #1: Buffer Pool de Mem?ria
 * 
 * Implementa??o:
 * - Aloca??o ?nica de todos os buffers no inicializa??o
 * - Buffers alinhados a 32 bytes para AVX2
 * - Reutiliza??o entre camadas (sem malloc/free por camada)
 * 
 * Memory Layout:
 * - Attention buffers: Q, K, V projections + reshapes + scores + output
 * - MLP buffers: gate, up, down projections
 * - Normalization buffers: normed1, normed2, residual
 * 
 * Thread Safety:
 * - Buffer pool ? thread-local (um por thread se OpenMP enabled)
 * - Em modo single-thread, reutiliza??o direta
 */

#include "buffer_pool.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
#include <malloc.h>
#endif

/**
 * Aligned allocation helper (32-byte alignment for AVX2)
 */
static void* aligned_alloc_wrapper(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return aligned_alloc(alignment, size);
#endif
}

/**
 * Aligned free helper
 */
static void aligned_free_wrapper(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

/**
 * Create buffer pool with maximum sizes.
 * 
 * @param max_batch Maximum batch size (default: 1)
 * @param max_seq_len Maximum sequence length (default: 512)
 * @param hidden_size Hidden dimension (2048 for Qwen3-VL-2B)
 * @param intermediate_size MLP intermediate size (5632 for Qwen3-VL-2B)
 * @param num_heads Number of attention heads (16)
 * @param num_kv_heads Number of KV heads (8)
 * @param head_dim Head dimension (128)
 * @return Pointer to allocated BufferPool, or NULL on failure
 */
BufferPool* create_buffer_pool(
    size_t max_batch,
    size_t max_seq_len,
    size_t hidden_size,
    size_t intermediate_size,
    size_t num_heads,
    size_t num_kv_heads,
    size_t head_dim
) {
    if (max_batch == 0 || max_seq_len == 0 || hidden_size == 0) {
        fprintf(stderr, "[BufferPool] ERROR: Invalid parameters\n");
        return NULL;
    }

    // Allocate pool structure
    BufferPool* pool = (BufferPool*)calloc(1, sizeof(BufferPool));
    if (!pool) {
        fprintf(stderr, "[BufferPool] ERROR: Failed to allocate pool structure\n");
        return NULL;
    }

    // Set configuration
    pool->max_batch = max_batch;
    pool->max_seq_len = max_seq_len;
    pool->hidden_size = hidden_size;
    pool->intermediate_size = intermediate_size;
    pool->num_heads = num_heads;
    pool->num_kv_heads = num_kv_heads;
    pool->head_dim = head_dim;

    // Calculate dimensions
    size_t batch_seq = max_batch * max_seq_len;
    size_t hidden_dim = batch_seq * hidden_size;
    size_t kv_hidden_dim = batch_seq * (num_kv_heads * head_dim);  // KV heads * head_dim
    size_t intermediate_dim = batch_seq * intermediate_size;
    size_t attn_scores_dim = max_batch * num_heads * max_seq_len * max_seq_len;
    size_t qkv_reshaped_dim = max_batch * num_heads * max_seq_len * head_dim;
    size_t kv_reshaped_dim = max_batch * num_kv_heads * max_seq_len * head_dim;
    size_t attn_hidden_dim = batch_seq * (num_heads * head_dim);

    pool->total_bytes = 0;

    // Allocate all buffers (32-byte aligned for AVX2)
    // Attention buffers
    pool->q_proj = (float*)aligned_alloc_wrapper(32, hidden_dim * sizeof(float));
    pool->k_proj = (float*)aligned_alloc_wrapper(32, kv_hidden_dim * sizeof(float));
    pool->v_proj = (float*)aligned_alloc_wrapper(32, kv_hidden_dim * sizeof(float));
    
    pool->q_reshaped = (float*)aligned_alloc_wrapper(32, qkv_reshaped_dim * sizeof(float));
    pool->k_reshaped = (float*)aligned_alloc_wrapper(32, kv_reshaped_dim * sizeof(float));
    pool->v_reshaped = (float*)aligned_alloc_wrapper(32, kv_reshaped_dim * sizeof(float));
    
    pool->attn_scores = (float*)aligned_alloc_wrapper(32, attn_scores_dim * sizeof(float));
    pool->attn_out = (float*)aligned_alloc_wrapper(32, qkv_reshaped_dim * sizeof(float));
    pool->attn_reshaped = (float*)aligned_alloc_wrapper(32, attn_hidden_dim * sizeof(float));
    pool->attn_proj = (float*)aligned_alloc_wrapper(32, hidden_dim * sizeof(float));

    // MLP buffers
    pool->mlp_gate = (float*)aligned_alloc_wrapper(32, intermediate_dim * sizeof(float));
    pool->mlp_up = (float*)aligned_alloc_wrapper(32, intermediate_dim * sizeof(float));
    pool->mlp_down = (float*)aligned_alloc_wrapper(32, hidden_dim * sizeof(float));

    // Normalization buffers
    pool->normed1 = (float*)aligned_alloc_wrapper(32, hidden_dim * sizeof(float));
    pool->normed2 = (float*)aligned_alloc_wrapper(32, hidden_dim * sizeof(float));
    pool->residual = (float*)aligned_alloc_wrapper(32, hidden_dim * sizeof(float));

    // Verify all allocations
    bool all_ok = pool->q_proj && pool->k_proj && pool->v_proj &&
                  pool->q_reshaped && pool->k_reshaped && pool->v_reshaped &&
                  pool->attn_scores && pool->attn_out && pool->attn_reshaped && pool->attn_proj &&
                  pool->mlp_gate && pool->mlp_up && pool->mlp_down &&
                  pool->normed1 && pool->normed2 && pool->residual;

    if (!all_ok) {
        fprintf(stderr, "[BufferPool] ERROR: Failed to allocate one or more buffers\n");
        destroy_buffer_pool(pool);
        return NULL;
    }

    // Calculate total allocated size
    pool->total_bytes = (
        hidden_dim * 4 +           // q_proj, attn_proj, mlp_down, normed1, normed2, residual (6 buffers)
        kv_hidden_dim * 2 +        // k_proj, v_proj
        qkv_reshaped_dim * 2 +     // q_reshaped, attn_out
        kv_reshaped_dim * 2 +      // k_reshaped, v_reshaped
        attn_scores_dim +          // attn_scores
        attn_hidden_dim +          // attn_reshaped
        intermediate_dim * 2       // mlp_gate, mlp_up
    ) * sizeof(float);

    printf("[BufferPool] Created: %.2f MB allocated\n", pool->total_bytes / (1024.0 * 1024.0));
    printf("[BufferPool] Configuration:\n");
    printf("  - max_batch: %zu\n", max_batch);
    printf("  - max_seq_len: %zu\n", max_seq_len);
    printf("  - hidden_size: %zu\n", hidden_size);
    printf("  - intermediate_size: %zu\n", intermediate_size);
    printf("  - num_heads: %zu\n", num_heads);
    printf("  - num_kv_heads: %zu\n", num_kv_heads);
    printf("  - head_dim: %zu\n", head_dim);

    return pool;
}

/**
 * Destroy buffer pool and free all allocated memory.
 * 
 * @param pool Pointer to BufferPool to destroy
 */
void destroy_buffer_pool(BufferPool* pool) {
    if (!pool) return;

    // Free all buffers
    if (pool->q_proj) aligned_free_wrapper(pool->q_proj);
    if (pool->k_proj) aligned_free_wrapper(pool->k_proj);
    if (pool->v_proj) aligned_free_wrapper(pool->v_proj);
    
    if (pool->q_reshaped) aligned_free_wrapper(pool->q_reshaped);
    if (pool->k_reshaped) aligned_free_wrapper(pool->k_reshaped);
    if (pool->v_reshaped) aligned_free_wrapper(pool->v_reshaped);
    
    if (pool->attn_scores) aligned_free_wrapper(pool->attn_scores);
    if (pool->attn_out) aligned_free_wrapper(pool->attn_out);
    if (pool->attn_reshaped) aligned_free_wrapper(pool->attn_reshaped);
    if (pool->attn_proj) aligned_free_wrapper(pool->attn_proj);
    
    if (pool->mlp_gate) aligned_free_wrapper(pool->mlp_gate);
    if (pool->mlp_up) aligned_free_wrapper(pool->mlp_up);
    if (pool->mlp_down) aligned_free_wrapper(pool->mlp_down);
    
    if (pool->normed1) aligned_free_wrapper(pool->normed1);
    if (pool->normed2) aligned_free_wrapper(pool->normed2);
    if (pool->residual) aligned_free_wrapper(pool->residual);

    printf("[BufferPool] Destroyed: %.2f MB freed\n", pool->total_bytes / (1024.0 * 1024.0));

    // Free pool structure
    free(pool);
}

/**
 * Clear buffer pool (zero all buffers).
 * Optional - useful for debugging.
 * 
 * @param pool Pointer to BufferPool
 */
void clear_buffer_pool(BufferPool* pool) {
    if (!pool) return;

    // Zero all buffers
    memset(pool->q_proj, 0, pool->max_batch * pool->max_seq_len * pool->hidden_size * sizeof(float));
    memset(pool->k_proj, 0, pool->max_batch * pool->max_seq_len * pool->num_kv_heads * pool->head_dim * sizeof(float));
    memset(pool->v_proj, 0, pool->max_batch * pool->max_seq_len * pool->num_kv_heads * pool->head_dim * sizeof(float));
    
    memset(pool->q_reshaped, 0, pool->max_batch * pool->num_heads * pool->max_seq_len * pool->head_dim * sizeof(float));
    memset(pool->k_reshaped, 0, pool->max_batch * pool->num_kv_heads * pool->max_seq_len * pool->head_dim * sizeof(float));
    memset(pool->v_reshaped, 0, pool->max_batch * pool->num_kv_heads * pool->max_seq_len * pool->head_dim * sizeof(float));
    
    memset(pool->attn_scores, 0, pool->max_batch * pool->num_heads * pool->max_seq_len * pool->max_seq_len * sizeof(float));
    memset(pool->attn_out, 0, pool->max_batch * pool->num_heads * pool->max_seq_len * pool->head_dim * sizeof(float));
    memset(pool->attn_reshaped, 0, pool->max_batch * pool->max_seq_len * pool->num_heads * pool->head_dim * sizeof(float));
    memset(pool->attn_proj, 0, pool->max_batch * pool->max_seq_len * pool->hidden_size * sizeof(float));
    
    memset(pool->mlp_gate, 0, pool->max_batch * pool->max_seq_len * pool->intermediate_size * sizeof(float));
    memset(pool->mlp_up, 0, pool->max_batch * pool->max_seq_len * pool->intermediate_size * sizeof(float));
    memset(pool->mlp_down, 0, pool->max_batch * pool->max_seq_len * pool->hidden_size * sizeof(float));
    
    memset(pool->normed1, 0, pool->max_batch * pool->max_seq_len * pool->hidden_size * sizeof(float));
    memset(pool->normed2, 0, pool->max_batch * pool->max_seq_len * pool->hidden_size * sizeof(float));
    memset(pool->residual, 0, pool->max_batch * pool->max_seq_len * pool->hidden_size * sizeof(float));

    printf("[BufferPool] Cleared all buffers\n");
}

/**
 * Get total allocated size in bytes.
 * 
 * @param pool Pointer to BufferPool
 * @return Total bytes allocated
 */
size_t get_buffer_pool_size(BufferPool* pool) {
    if (!pool) return 0;
    return pool->total_bytes;
}
