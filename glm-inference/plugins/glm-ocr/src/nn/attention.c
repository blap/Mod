#include "attention.h"
#include <stdlib.h>
#include <float.h>
#include <string.h>

/**
 * Scaled Dot-Product Attention implementation.
 *
 * Steps:
 * 1. Compute scores = Q @ K^T / sqrt(d_k)  -> [batch, heads, seq, seq]
 * 2. Apply causal mask if needed
 * 3. Softmax over last dim
 * 4. Output = scores @ V
 */
void attention_forward(const Tensor* q, const Tensor* k, const Tensor* v,
                       Tensor* output, float scale, int causal) {
    if (!q || !k || !v || !output) return;

    int batch = q->shape[0];
    int num_heads = q->shape[1];
    int q_seq_len = q->shape[2];
    int head_dim = q->shape[3];
    int k_seq_len = k->shape[2];  /* May differ from q_seq_len in incremental mode */

    // Temporary buffers for attention scores [batch, heads, q_seq_len, k_seq_len]
    size_t score_size = (size_t)batch * num_heads * q_seq_len * k_seq_len;
    bf16* scores = (bf16*)calloc(score_size, sizeof(bf16));
    float* scores_fp32 = (float*)malloc(score_size * sizeof(float));

    if (!scores || !scores_fp32) {
        free(scores);
        free(scores_fp32);
        return;
    }

    // Step 1: Q @ K^T for each batch and head
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < num_heads; h++) {
            // Q: [q_seq_len, head_dim], K^T: [head_dim, k_seq_len] -> scores: [q_seq_len, k_seq_len]
            const bf16* q_slice = &q->data[((b * num_heads + h) * q_seq_len) * head_dim];
            const bf16* k_slice = &k->data[((b * num_heads + h) * k_seq_len) * head_dim];
            bf16* score_slice = &scores[(b * num_heads + h) * q_seq_len * k_seq_len];

            matmul_nt(score_slice, q_slice, k_slice, q_seq_len, k_seq_len, head_dim);
        }
    }

    // Step 2: Scale and apply causal mask
    for (size_t i = 0; i < score_size; i++) {
        float val = bf16_to_fp32(scores[i]) * scale;

        // Convert linear index to (b, h, i, j)
        size_t tmp = i;
        int j = tmp % k_seq_len; tmp /= k_seq_len;
        int ii = tmp % q_seq_len; tmp /= q_seq_len;
        (void)tmp;  // b and h not needed for mask logic

        // Causal mask: set future positions to -inf
        if (causal && j > ii) {
            val = -FLT_MAX;
        }

        scores_fp32[i] = val;
    }

    // Step 3: Softmax over last dimension (k_seq_len)
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int i = 0; i < q_seq_len; i++) {
                // Softmax for row i: scores[b, h, i, :]
                bf16* row = &scores[(b * num_heads + h) * q_seq_len * k_seq_len + i * k_seq_len];
                const float* row_fp32 = &scores_fp32[(b * num_heads + h) * q_seq_len * k_seq_len + i * k_seq_len];

                // Convert to bf16 after softmax
                float row_max = -FLT_MAX;
                for (int j = 0; j < k_seq_len; j++) {
                    if (row_fp32[j] > row_max) row_max = row_fp32[j];
                }

                float sum = 0.0f;
                for (int j = 0; j < k_seq_len; j++) {
                    sum += expf(row_fp32[j] - row_max);
                }

                for (int j = 0; j < k_seq_len; j++) {
                    row[j] = bf16_from_fp32(expf(row_fp32[j] - row_max) / sum);
                }
            }
        }
    }

    // Step 4: scores @ V [batch, heads, q_seq_len, k_seq_len] @ [batch, heads, k_seq_len, head_dim]
    // -> [batch, heads, q_seq_len, head_dim]
    tensor_zero(output);
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < num_heads; h++) {
            const bf16* score_slice = &scores[(b * num_heads + h) * q_seq_len * k_seq_len];
            const bf16* v_slice = &v->data[((b * num_heads + h) * k_seq_len) * head_dim];
            bf16* out_slice = &output->data[((b * num_heads + h) * q_seq_len) * head_dim];

            matmul_nn(out_slice, score_slice, v_slice, q_seq_len, head_dim, k_seq_len);
        }
    }

    free(scores);
    free(scores_fp32);
}

/**
 * Grouped Query Attention (GQA).
 *
 * Repeats KV heads to match Q heads, then applies attention.
 */
void gqa_forward(const Tensor* q, const Tensor* k, const Tensor* v,
                 Tensor* output, int num_q_heads, int num_kv_heads,
                 float scale, int causal) {
    if (!q || !k || !v || !output) return;

    int batch = q->shape[0];
    int q_seq_len = q->shape[2];
    int head_dim = q->shape[3];
    int k_seq_len = k->shape[2];  /* May differ from q_seq_len in incremental mode */
    int repeat = num_q_heads / num_kv_heads;

    // Expand KV: [batch, num_kv_heads, k_seq_len, head_dim] -> [batch, num_q_heads, k_seq_len, head_dim]
    size_t kv_expanded_size = (size_t)batch * num_q_heads * k_seq_len * head_dim;
    bf16* k_expanded = (bf16*)malloc(kv_expanded_size * sizeof(bf16));
    bf16* v_expanded = (bf16*)malloc(kv_expanded_size * sizeof(bf16));

    if (!k_expanded || !v_expanded) {
        free(k_expanded);
        free(v_expanded);
        return;
    }

    // Repeat KV heads
    for (int b = 0; b < batch; b++) {
        for (int h_q = 0; h_q < num_q_heads; h_q++) {
            int h_kv = h_q / repeat;  /* Map Q head to KV head */

            const bf16* k_src = &k->data[((b * num_kv_heads + h_kv) * k_seq_len) * head_dim];
            const bf16* v_src = &v->data[((b * num_kv_heads + h_kv) * k_seq_len) * head_dim];
            bf16* k_dst = &k_expanded[(b * num_q_heads + h_q) * k_seq_len * head_dim];
            bf16* v_dst = &v_expanded[(b * num_q_heads + h_q) * k_seq_len * head_dim];

            memcpy(k_dst, k_src, (size_t)k_seq_len * head_dim * sizeof(bf16));
            memcpy(v_dst, v_src, (size_t)k_seq_len * head_dim * sizeof(bf16));
        }
    }

    // Create temporary tensors for expanded KV
    int kv_shape[4] = {batch, num_q_heads, k_seq_len, head_dim};
    Tensor k_tensor, v_tensor;
    k_tensor.data = k_expanded;
    k_tensor.shape = kv_shape;
    k_tensor.ndim = 4;
    k_tensor.size = kv_expanded_size;
    v_tensor.data = v_expanded;
    v_tensor.shape = kv_shape;
    v_tensor.ndim = 4;
    v_tensor.size = kv_expanded_size;

    // Apply standard attention with expanded KV
    attention_forward(q, &k_tensor, &v_tensor, output, scale, causal);

    free(k_expanded);
    free(v_expanded);
}
