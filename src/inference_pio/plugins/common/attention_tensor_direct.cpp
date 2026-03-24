// attention_tensor_direct.cpp
// Attention otimizada com tensores diretos (sem conversão Python!)
// COM MEMORY GUARDIAN PARA PREVENIR ESTOURO DE MEMORIA.
// 
// SEM FALLBACK - Se memoria insuficiente, ERRO FATAL.

#include "memory_guardian.h"  // Memory protection header
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#ifdef _OPENMP
    #include <omp.h>
#endif

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

/**
 * Softmax otimizada com tensores diretos - SEM FALLBACK.
 * 
 * @param data_ptr Data pointer
 * @param n Number of elements
 */
EXPORT void softmax_tensor_direct(
    float* data_ptr,
    int n
) {
    // Validation - SEM FALLBACK
    if (!data_ptr || n <= 0) {
        fprintf(stderr, "[SOFTMAX] CRITICAL: Invalid parameters!\n");
        fprintf(stderr, "  data_ptr: %s\n", data_ptr ? "OK" : "NULL");
        fprintf(stderr, "  n: %d\n", n);
        raise_memory_error("Softmax tensor direct - invalid parameters");
        return;  // Never reached
    }

    // Find max for numerical stability
    float max_val = data_ptr[0];
    for (int i = 1; i < n; i++) {
        if (data_ptr[i] > max_val) {
            max_val = data_ptr[i];
        }
    }

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        data_ptr[i] = expf(data_ptr[i] - max_val);
        sum += data_ptr[i];
    }

    // Normalize
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < n; i++) {
        data_ptr[i] *= inv_sum;
    }
}

/**
 * Scaled Dot-Product Attention com tensores diretos - SEM FALLBACK.
 * 
 * SEM FALLBACK - Se memoria insuficiente, ERRO FATAL.
 *
 * attention(Q, K, V) = softmax(Q @ K.T / scale) @ V
 *
 * @param q_ptr Query tensor [num_heads, seq_len, head_dim]
 * @param k_ptr Key tensor [num_heads, seq_len, head_dim]
 * @param v_ptr Value tensor [num_heads, seq_len, head_dim]
 * @param out_ptr Output tensor [num_heads, seq_len, head_dim]
 * @param num_heads Number of attention heads
 * @param seq_len Sequence length
 * @param head_dim Head dimension
 * @param scale Scaling factor (1.0 / sqrt(head_dim))
 */
EXPORT void attention_tensor_direct(
    const float* q_ptr,
    const float* k_ptr,
    const float* v_ptr,
    float* out_ptr,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale
) {
    // Validation - SEM FALLBACK
    if (!q_ptr || !k_ptr || !v_ptr || !out_ptr ||
        num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        fprintf(stderr, "[ATTENTION] CRITICAL: Invalid parameters!\n");
        fprintf(stderr, "  q_ptr: %s\n", q_ptr ? "OK" : "NULL");
        fprintf(stderr, "  k_ptr: %s\n", k_ptr ? "OK" : "NULL");
        fprintf(stderr, "  v_ptr: %s\n", v_ptr ? "OK" : "NULL");
        fprintf(stderr, "  out_ptr: %s\n", out_ptr ? "OK" : "NULL");
        fprintf(stderr, "  num_heads: %d\n", num_heads);
        fprintf(stderr, "  seq_len: %d\n", seq_len);
        fprintf(stderr, "  head_dim: %d\n", head_dim);
        raise_memory_error("Attention tensor direct - invalid parameters");
        return;  // Never reached
    }

    printf("[ATTENTION] Starting attention_tensor_direct:\n");
    printf("  num_heads=%d, seq_len=%d, head_dim=%d, scale=%.4f\n",
           num_heads, seq_len, head_dim, scale);

    int total_ops = num_heads * seq_len * seq_len * head_dim;
    printf("  Total operations: %d\n", total_ops);

    // Calculate required memory for temporary buffers
    uint64_t scores_size = (uint64_t)seq_len * seq_len * sizeof(float);
    uint64_t scores_temp_size = (uint64_t)seq_len * sizeof(float);
    uint64_t total_required = scores_size + scores_temp_size;

    // MEMORY GUARD: Check if allocation is safe - SEM FALLBACK
    if (!is_allocation_safe(total_required)) {
        fprintf(stderr, "[ATTENTION] CRITICAL: Memory limit exceeded\n");
        fprintf(stderr, "  Required: %I64u bytes (%.2f MB)\n", total_required, (double)total_required / 1024.0 / 1024.0);
        fprintf(stderr, "  num_heads=%d, seq_len=%d, head_dim=%d\n", num_heads, seq_len, head_dim);
        raise_memory_error("Attention tensor direct - insufficient memory for temporary buffers");
        return;  // Never reached
    }

    // Temporary buffer for attention scores using safe malloc - SEM FALLBACK
    float* scores = (float*)safe_malloc(scores_size);
    float* scores_temp = (float*)safe_malloc(scores_temp_size);

    // Check allocation success - SEM FALLBACK
    if (!scores || !scores_temp) {
        fprintf(stderr, "[ATTENTION] CRITICAL: Memory allocation failed!\n");
        fprintf(stderr, "  scores: %s\n", scores ? "OK" : "FAILED");
        fprintf(stderr, "  scores_temp: %s\n", scores_temp ? "OK" : "FAILED");
        if (scores) free(scores);
        if (scores_temp) free(scores_temp);
        raise_memory_error("Attention tensor direct - malloc failed");
        return;  // Never reached
    }

    // For each head
    for (int h = 0; h < num_heads; h++) {
        const float* q_head = q_ptr + h * seq_len * head_dim;
        const float* k_head = k_ptr + h * seq_len * head_dim;
        const float* v_head = v_ptr + h * seq_len * head_dim;
        float* out_head = out_ptr + h * seq_len * head_dim;

        // Compute Q @ K.T (attention scores)
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < seq_len; j++) {
                float sum = 0.0f;
                const float* q_i = q_head + i * head_dim;
                const float* k_j = k_head + j * head_dim;

                // Dot product
                #ifdef _OPENMP
                // SIMD auto-vectorized
                #endif
                for (int d = 0; d < head_dim; d++) {
                    sum += q_i[d] * k_j[d];
                }

                scores[i * seq_len + j] = sum * scale;
            }
        }

        // Softmax for each row
        for (int i = 0; i < seq_len; i++) {
            // Copy row to temp buffer
            for (int j = 0; j < seq_len; j++) {
                scores_temp[j] = scores[i * seq_len + j];
            }

            // Softmax in-place
            softmax_tensor_direct(scores_temp, seq_len);

            // Copy back
            for (int j = 0; j < seq_len; j++) {
                scores[i * seq_len + j] = scores_temp[j];
            }
        }

        // Compute attention @ V
        for (int i = 0; i < seq_len; i++) {
            float* out_i = out_head + i * head_dim;

            for (int d = 0; d < head_dim; d++) {
                float sum = 0.0f;

                for (int j = 0; j < seq_len; j++) {
                    const float* v_j = v_head + j * head_dim;
                    sum += scores[i * seq_len + j] * v_j[d];
                }

                out_i[d] = sum;
            }
        }

        printf("[ATTENTION] Head %d/%d done\n", h + 1, num_heads);
    }

    // Free temporary buffers
    free(scores);
    free(scores_temp);

    printf("[ATTENTION] attention_tensor_direct COMPLETE\n");
}

/**
 * Get version
 */
EXPORT const char* get_attention_tensor_direct_version() {
    return "1.0.0 (tensor direct, no fallback)";
}
