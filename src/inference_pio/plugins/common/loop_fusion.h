/**
 * Loop Fusion Header - Opera??es Fundidas para Qwen3-VL-2B
 * 
 * Otimiza??o #4: Loop Fusion
 * 
 * Objetivo: Reduzir passes de mem?ria combinando opera??es
 * 
 * T?cnicas:
 * - fused_rmsnorm_residual: RMSNorm + residual em ?nico pass
 * - fused_silu_mul: SiLU(gate) * up em ?nico pass
 * - fused_qkv_projection: Q, K, V projections em ?nico pass
 * 
 * Benef?cios:
 * - Menos leituras/escritas de mem?ria
 * - Melhor localidade temporal
 * - Redu??o de 10-15% no tempo de forward pass
 */

#ifndef LOOP_FUSION_H
#define LOOP_FUSION_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * #4 Loop Fusion: RMSNorm + residual em um ?nico pass
 * 
 * Opera??o: output = rms_norm(hidden) * weight + residual
 * 
 * @param hidden Input hidden states [batch, seq_len, hidden_size]
 * @param weight RMSNorm weight [hidden_size]
 * @param residual Residual connection input [batch, seq_len, hidden_size]
 * @param output Output [batch, seq_len, hidden_size]
 * @param batch Batch size
 * @param seq_len Sequence length
 * @param hidden_size Hidden dimension
 * @param epsilon Epsilon for numerical stability
 */
void fused_rmsnorm_residual(
    const float* hidden,
    const float* weight,
    const float* residual,
    float* output,
    size_t batch,
    size_t seq_len,
    size_t hidden_size,
    float epsilon
);

/**
 * #4 Loop Fusion: SiLU + mul (SwiGLU gate)
 * 
 * Opera??o: output = silu(gate) * up
 * onde silu(x) = x / (1 + exp(-x))
 * 
 * @param gate Gate projection output [batch, seq_len, intermediate_size]
 * @param up Up projection output [batch, seq_len, intermediate_size]
 * @param output Output after SwiGLU [batch, seq_len, intermediate_size]
 * @param batch Batch size
 * @param seq_len Sequence length
 * @param intermediate_size MLP intermediate dimension
 */
void fused_silu_mul(
    const float* gate,
    const float* up,
    float* output,
    size_t batch,
    size_t seq_len,
    size_t intermediate_size
);

/**
 * #4 Loop Fusion: QKV projections em ?nico pass
 * 
 * Opera??o: 
 *   q_out = hidden @ W_q
 *   k_out = hidden @ W_k
 *   v_out = hidden @ W_v
 * 
 * @param hidden Input hidden states [batch * seq_len, hidden_size]
 * @param w_q Q projection weight [hidden_size, q_hidden_size]
 * @param w_k K projection weight [hidden_size, kv_hidden_size]
 * @param w_v V projection weight [hidden_size, kv_hidden_size]
 * @param q_out Q output [batch * seq_len, q_hidden_size]
 * @param k_out K output [batch * seq_len, kv_hidden_size]
 * @param v_out V output [batch * seq_len, kv_hidden_size]
 * @param batch Batch size
 * @param seq_len Sequence length
 * @param hidden_size Hidden dimension
 * @param q_hidden_size Q hidden dimension (num_heads * head_dim)
 * @param kv_hidden_size KV hidden dimension (num_kv_heads * head_dim)
 */
void fused_qkv_projection(
    const float* hidden,
    const float* w_q,
    const float* w_k,
    const float* w_v,
    float* q_out,
    float* k_out,
    float* v_out,
    size_t batch,
    size_t seq_len,
    size_t hidden_size,
    size_t q_hidden_size,
    size_t kv_hidden_size
);

#ifdef __cplusplus
}
#endif

#endif // LOOP_FUSION_H
