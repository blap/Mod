/**
 * Buffer Pool Header - Reutiliza??o de Mem?ria para Qwen3-VL-2B
 * 
 * Otimiza??o #1: Buffer Pool de Mem?ria
 * 
 * Objetivo: Evitar aloca??es/dealoca??es repetidas durante o forward pass
 * 
 * Benef?cios:
 * - Reduz overhead de malloc/free por camada
 * - Melhora localidade de cache
 * - Permite aligned_alloc(32) para AVX2
 * 
 * Uso:
 * - Alocado uma vez no create_lazy_model_loader()
 * - Reutilizado em cada camada (sem free!)
 * - Liberado no destroy_lazy_model_loader()
 */

#ifndef BUFFER_POOL_H
#define BUFFER_POOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Buffer pool para reutiliza??o de mem?ria entre camadas
typedef struct BufferPool {
    // Attention buffers
    float* q_proj;        // [batch, seq_len, hidden_size]
    float* k_proj;        // [batch, seq_len, kv_hidden_size]
    float* v_proj;        // [batch, seq_len, kv_hidden_size]
    float* q_reshaped;    // [batch, num_heads, seq_len, head_dim]
    float* k_reshaped;    // [batch, num_kv_heads, seq_len, head_dim]
    float* v_reshaped;    // [batch, num_kv_heads, seq_len, head_dim]
    float* attn_scores;   // [batch, num_heads, seq_len, seq_len]
    float* attn_out;      // [batch, num_heads, seq_len, head_dim]
    float* attn_reshaped; // [batch, seq_len, attn_hidden_size]
    float* attn_proj;     // [batch, seq_len, hidden_size]
    
    // MLP buffers
    float* mlp_gate;      // [batch, seq_len, intermediate_size]
    float* mlp_up;        // [batch, seq_len, intermediate_size]
    float* mlp_down;      // [batch, seq_len, hidden_size]
    
    // Normalization buffers
    float* normed1;       // [batch, seq_len, hidden_size]
    float* normed2;       // [batch, seq_len, hidden_size]
    float* residual;      // [batch, seq_len, hidden_size]
    
    // Configuration
    size_t max_batch;
    size_t max_seq_len;
    size_t hidden_size;
    size_t intermediate_size;
    size_t num_heads;
    size_t num_kv_heads;
    size_t head_dim;
    
    // Total allocated size (for debugging)
    size_t total_bytes;
} BufferPool;

// Criar buffer pool com tamanhos m?ximos
BufferPool* create_buffer_pool(
    size_t max_batch,
    size_t max_seq_len,
    size_t hidden_size,
    size_t intermediate_size,
    size_t num_heads,
    size_t num_kv_heads,
    size_t head_dim
);

// Liberar buffer pool
void destroy_buffer_pool(BufferPool* pool);

// Limpar buffers (opcional, para debug)
void clear_buffer_pool(BufferPool* pool);

// Get buffer size in bytes
size_t get_buffer_pool_size(BufferPool* pool);

#ifdef __cplusplus
}
#endif

#endif // BUFFER_POOL_H
