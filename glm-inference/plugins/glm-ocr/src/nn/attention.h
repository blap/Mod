#ifndef ATTENTION_H
#define ATTENTION_H

#include "../core/tensor.h"
#include "../math/softmax.h"
#include "../math/matmul.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Scaled Dot-Product Attention.
 *
 * attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
 *
 * @param q Query tensor [batch, heads, seq, head_dim]
 * @param k Key tensor [batch, heads, seq, head_dim]
 * @param v Value tensor [batch, heads, seq, head_dim]
 * @param output Output tensor [batch, heads, seq, head_dim] (pre-allocated)
 * @param scale Scaling factor (typically 1/sqrt(head_dim))
 * @param causal If 1, apply causal mask (for decoder); if 0, no mask (for encoder)
 */
void attention_forward(const Tensor* q, const Tensor* k, const Tensor* v,
                       Tensor* output, float scale, int causal);

/**
 * Grouped Query Attention (GQA).
 *
 * GQA uses fewer KV heads than Q heads:
 * - num_q_heads Q heads
 * - num_kv_heads KV heads (num_kv_heads < num_q_heads)
 * - Each KV head is repeated (num_q_heads / num_kv_heads) times
 *
 * GLM-OCR uses GQA with 16 Q heads and 8 KV heads (repeat factor = 2).
 *
 * @param q Query tensor [batch, num_q_heads, seq, head_dim]
 * @param k Key tensor [batch, num_kv_heads, seq, head_dim]
 * @param v Value tensor [batch, num_kv_heads, seq, head_dim]
 * @param output Output tensor [batch, num_q_heads, seq, head_dim] (pre-allocated)
 * @param num_q_heads Number of query heads
 * @param num_kv_heads Number of key/value heads
 * @param scale Scaling factor (1/sqrt(head_dim))
 * @param causal If 1, apply causal mask
 */
void gqa_forward(const Tensor* q, const Tensor* k, const Tensor* v,
                 Tensor* output, int num_q_heads, int num_kv_heads,
                 float scale, int causal);

#ifdef __cplusplus
}
#endif

#endif // ATTENTION_H
