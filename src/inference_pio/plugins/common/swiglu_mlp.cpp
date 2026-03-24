/**
 * =============================================================================
 * SWIGLU MLP - Qwen3-VL SwiGLU MLP Implementation
 * =============================================================================
 *
 * Implementation C++ otimizada for SwiGLU MLP do Qwen3-VL.
 * COM MEMORY GUARDIAN PARA PREVENIR ESTOURO DE MEMORIA.
 * 
 * SEM FALLBACK - Se memoria insuficiente, ERRO FATAL.
 */

#include "memory_guardian.h"  // Memory protection header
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

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// CONFIGURAÇÕES E CONSTANTES
// ============================================================================

#define QWEN3_HIDDEN_SIZE 2048
#define QWEN3_INTERMEDIATE_SIZE 5632
#define LAYER_NORM_EPS 1e-6

// ============================================================================
// SILU ACTIVATION
// ============================================================================

/**
 * SiLU (Sigmoid Linear Unit) activation.
 * Formula: SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
 */
static inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

/**
 * Apply SiLU activation to array.
 */
static void silu_array(float* data, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = silu(data[i]);
    }
}

// ============================================================================
// GELU ACTIVATION
// ============================================================================

/**
 * GELU (Gaussian Error Linear Unit) activation.
 * Formula: GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */
static inline float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / 3.14159f) * (x + 0.044715f * x * x * x)));
}

/**
 * Apply GELU activation to array.
 */
static void gelu_array(float* data, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = gelu(data[i]);
    }
}

// ============================================================================
// QWEN3 SWIGLU MLP FORWARD - SEM FALLBACK
// ============================================================================

/**
 * Qwen3 SwiGLU MLP forward pass.
 * 
 * SEM FALLBACK - Se memoria insuficiente, ERRO FATAL.
 *
 * Implements fused SwiGLU:
 *   gate_out = gate_proj(x)
 *   up_out = up_proj(x)
 *   mlp_out = (gate_out * SiLU(gate_out)) * up_out @ down_proj.T + bias
 *
 * @param hidden_states Input [B, S, D]
 * @param gate_weight Gate projection weight [intermediate, D]
 * @param gate_bias Gate bias [intermediate]
 * @param up_weight Up projection weight [intermediate, D]
 * @param up_bias Up bias [intermediate]
 * @param down_weight Down projection weight [D, intermediate]
 * @param down_bias Down bias [D]
 * @param output Output [B, S, D]
 * @param B, S, D Dimensões (batch, seq_len, hidden)
 * @param intermediate_size MLP intermediate dimension (5632 for Qwen3)
 */
EXPORT void qwen3_swiglu_mlp_forward(
    const float* hidden_states,
    const float* gate_weight,
    const float* gate_bias,
    const float* up_weight,
    const float* up_bias,
    const float* down_weight,
    const float* down_bias,
    float* output,
    int B, int S, int D,
    int intermediate_size
) {
    // Calculate required memory for temporary buffers
    uint64_t buffer_size = (uint64_t)B * S * intermediate_size * sizeof(float);
    uint64_t total_required = buffer_size * 3;  // 3 temporary buffers

    // MEMORY GUARD: Check if allocation is safe - SEM FALLBACK
    if (!is_allocation_safe(total_required)) {
        fprintf(stderr, "[SwiGLU MLP] CRITICAL: Memory limit exceeded\n");
        fprintf(stderr, "  Required: %I64u bytes (%.2f MB)\n", total_required, (double)total_required / 1024.0 / 1024.0);
        fprintf(stderr, "  B=%d, S=%d, D=%d, intermediate=%d\n", B, S, D, intermediate_size);
        raise_memory_error("SwiGLU MLP forward - insufficient memory for temporary buffers");
        return;  // Never reached, but prevents compiler warning
    }

    // Temporary buffers using safe malloc - SEM FALLBACK
    float* gate_out = (float*)safe_malloc(buffer_size);
    float* up_out = (float*)safe_malloc(buffer_size);
    float* swiglu_out = (float*)safe_malloc(buffer_size);

    // Check allocation success - SEM FALLBACK
    if (!gate_out || !up_out || !swiglu_out) {
        fprintf(stderr, "[SwiGLU MLP] CRITICAL: Failed to allocate %I64u bytes\n", total_required);
        fprintf(stderr, "  gate_out: %s\n", gate_out ? "OK" : "FAILED");
        fprintf(stderr, "  up_out: %s\n", up_out ? "OK" : "FAILED");
        fprintf(stderr, "  swiglu_out: %s\n", swiglu_out ? "OK" : "FAILED");
        if (gate_out) free(gate_out);
        if (up_out) free(up_out);
        if (swiglu_out) free(swiglu_out);
        raise_memory_error("SwiGLU MLP forward - malloc failed");
        return;  // Never reached
    }

    // Step 1: Gate projection
    // gate_out = hidden @ gate_weight.T + gate_bias
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int hidden_offset = (b * S + s) * D;
            int gate_offset = (b * S + s) * intermediate_size;

            for (int i = 0; i < intermediate_size; i++) {
                float sum = gate_bias ? gate_bias[i] : 0.0f;
                for (int d = 0; d < D; d++) {
                    sum += hidden_states[hidden_offset + d] * gate_weight[i * D + d];
                }
                gate_out[gate_offset + i] = sum;
            }
        }
    }

    // Step 2: Up projection
    // up_out = hidden @ up_weight.T + up_bias
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int hidden_offset = (b * S + s) * D;
            int up_offset = (b * S + s) * intermediate_size;

            for (int i = 0; i < intermediate_size; i++) {
                float sum = up_bias ? up_bias[i] : 0.0f;
                for (int d = 0; d < D; d++) {
                    sum += hidden_states[hidden_offset + d] * up_weight[i * D + d];
                }
                up_out[up_offset + i] = sum;
            }
        }
    }

    // Step 3: Apply SiLU to gate and multiply with up
    // swiglu_out = SiLU(gate_out) * up_out
    for (int i = 0; i < B * S * intermediate_size; i++) {
        float gate_silu = silu(gate_out[i]);
        swiglu_out[i] = gate_silu * up_out[i];
    }

    // Step 4: Down projection
    // output = swiglu_out @ down_weight.T + down_bias
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int swiglu_offset = (b * S + s) * intermediate_size;
            int out_offset = (b * S + s) * D;

            for (int d = 0; d < D; d++) {
                float sum = down_bias ? down_bias[d] : 0.0f;
                for (int i = 0; i < intermediate_size; i++) {
                    sum += swiglu_out[swiglu_offset + i] * down_weight[d * intermediate_size + i];
                }
                output[out_offset + d] = sum;
            }
        }
    }

    // Free temporary buffers
    free(gate_out);
    free(up_out);
    free(swiglu_out);
}

// ============================================================================
// FUSED SWIGLU MLP WITH LAYERNORM - SEM FALLBACK
// ============================================================================

/**
 * Fused SwiGLU MLP with pre-LayerNorm.
 * 
 * SEM FALLBACK - Se memoria insuficiente, ERRO FATAL.
 *
 * Combines LayerNorm + SwiGLU MLP em kernel único.
 *
 * @param hidden_states Input/Output [B, S, D]
 * @param ln_weight LayerNorm weight [D]
 * @param ln_bias LayerNorm bias [D]
 * @param gate_weight Gate projection weight [intermediate, D]
 * @param gate_bias Gate bias [intermediate]
 * @param up_weight Up projection weight [intermediate, D]
 * @param up_bias Up bias [intermediate]
 * @param down_weight Down projection weight [D, intermediate]
 * @param down_bias Down bias [D]
 * @param B, S, D Dimensões
 * @param intermediate_size MLP intermediate dimension
 * @param eps LayerNorm epsilon
 */
EXPORT void fused_swiglu_mlp_with_layernorm(
    float* hidden_states,
    const float* ln_weight,
    const float* ln_bias,
    const float* gate_weight,
    const float* gate_bias,
    const float* up_weight,
    const float* up_bias,
    const float* down_weight,
    const float* down_bias,
    int B, int S, int D,
    int intermediate_size,
    float eps
) {
    // Calculate required memory for temporary buffers
    uint64_t normalized_size = (uint64_t)B * S * D * sizeof(float);
    uint64_t buffer_size = (uint64_t)B * S * intermediate_size * sizeof(float);
    uint64_t total_required = normalized_size + buffer_size * 3 + (uint64_t)B * S * D * sizeof(float);  // 5 buffers

    // MEMORY GUARD: Check if allocation is safe - SEM FALLBACK
    if (!is_allocation_safe(total_required)) {
        fprintf(stderr, "[SwiGLU MLP Fused] CRITICAL: Memory limit exceeded\n");
        fprintf(stderr, "  Required: %I64u bytes (%.2f MB)\n", total_required, (double)total_required / 1024.0 / 1024.0);
        raise_memory_error("Fused SwiGLU MLP - insufficient memory for temporary buffers");
        return;  // Never reached
    }

    // Temporary buffers using safe malloc - SEM FALLBACK
    float* normalized = (float*)safe_malloc(normalized_size);
    float* gate_out = (float*)safe_malloc(buffer_size);
    float* up_out = (float*)safe_malloc(buffer_size);
    float* swiglu_out = (float*)safe_malloc(buffer_size);
    float* mlp_output = (float*)safe_malloc((uint64_t)B * S * D * sizeof(float));

    // Check allocation success - SEM FALLBACK
    if (!normalized || !gate_out || !up_out || !swiglu_out || !mlp_output) {
        fprintf(stderr, "[SwiGLU MLP Fused] CRITICAL: Failed to allocate %I64u bytes\n", total_required);
        if (normalized) free(normalized);
        if (gate_out) free(gate_out);
        if (up_out) free(up_out);
        if (swiglu_out) free(swiglu_out);
        if (mlp_output) free(mlp_output);
        raise_memory_error("Fused SwiGLU MLP - malloc failed");
        return;  // Never reached
    }

    // Step 1: LayerNorm (RMSNorm style)
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int offset = (b * S + s) * D;

            // Compute RMS
            float sum_sq = 0.0f;
            for (int d = 0; d < D; d++) {
                float val = hidden_states[offset + d];
                sum_sq += val * val;
            }
            float rms = sqrtf(sum_sq / D + eps);

            // Normalize and apply weight/bias
            for (int d = 0; d < D; d++) {
                normalized[offset + d] = (hidden_states[offset + d] / rms) * ln_weight[d] + ln_bias[d];
            }
        }
    }

    // Step 2: Gate projection
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int norm_offset = (b * S + s) * D;
            int gate_offset = (b * S + s) * intermediate_size;

            for (int i = 0; i < intermediate_size; i++) {
                float sum = gate_bias ? gate_bias[i] : 0.0f;
                for (int d = 0; d < D; d++) {
                    sum += normalized[norm_offset + d] * gate_weight[i * D + d];
                }
                gate_out[gate_offset + i] = sum;
            }
        }
    }

    // Step 3: Up projection
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int norm_offset = (b * S + s) * D;
            int up_offset = (b * S + s) * intermediate_size;

            for (int i = 0; i < intermediate_size; i++) {
                float sum = up_bias ? up_bias[i] : 0.0f;
                for (int d = 0; d < D; d++) {
                    sum += normalized[norm_offset + d] * up_weight[i * D + d];
                }
                up_out[up_offset + i] = sum;
            }
        }
    }

    // Step 4: Apply SiLU to gate and multiply with up
    for (int i = 0; i < B * S * intermediate_size; i++) {
        float gate_silu = silu(gate_out[i]);
        swiglu_out[i] = gate_silu * up_out[i];
    }

    // Step 5: Down projection
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            int swiglu_offset = (b * S + s) * intermediate_size;
            int out_offset = (b * S + s) * D;

            for (int d = 0; d < D; d++) {
                float sum = down_bias ? down_bias[d] : 0.0f;
                for (int i = 0; i < intermediate_size; i++) {
                    sum += swiglu_out[swiglu_offset + i] * down_weight[d * intermediate_size + i];
                }
                mlp_output[out_offset + d] = sum;
            }
        }
    }

    // Step 6: Add residual
    for (int i = 0; i < B * S * D; i++) {
        hidden_states[i] += mlp_output[i];
    }

    // Free temporary buffers
    free(normalized);
    free(gate_out);
    free(up_out);
    free(swiglu_out);
    free(mlp_output);
}

// ============================================================================
// BATCH PROCESSING OPTIMIZATION - SEM FALLBACK
// ============================================================================

/**
 * Batched SwiGLU MLP for multiple sequences.
 * 
 * SEM FALLBACK - Se memoria insuficiente, ERRO FATAL.
 *
 * Otimizado for processamento em lote com melhor cache utilization.
 *
 * @param hidden_states Input [batch * S, D]
 * @param gate_weight Gate projection weight [intermediate, D]
 * @param up_weight Up projection weight [intermediate, D]
 * @param down_weight Down projection weight [D, intermediate]
 * @param output Output [batch * S, D]
 * @param total_tokens Total tokens (batch * S)
 * @param D Hidden dimension
 * @param intermediate_size MLP intermediate dimension
 */
EXPORT void batched_swiglu_mlp(
    const float* hidden_states,
    const float* gate_weight,
    const float* up_weight,
    const float* down_weight,
    float* output,
    int total_tokens,
    int D,
    int intermediate_size
) {
    // Calculate required memory for temporary buffers
    uint64_t buffer_size = (uint64_t)total_tokens * intermediate_size * sizeof(float);
    uint64_t total_required = buffer_size * 2;  // 2 temporary buffers

    // MEMORY GUARD: Check if allocation is safe - SEM FALLBACK
    if (!is_allocation_safe(total_required)) {
        fprintf(stderr, "[Batched SwiGLU] CRITICAL: Memory limit exceeded\n");
        fprintf(stderr, "  Required: %I64u bytes (%.2f MB)\n", total_required, (double)total_required / 1024.0 / 1024.0);
        raise_memory_error("Batched SwiGLU MLP - insufficient memory for temporary buffers");
        return;  // Never reached
    }

    // Temporary buffers using safe malloc - SEM FALLBACK
    float* gate_out = (float*)safe_malloc(buffer_size);
    float* up_out = (float*)safe_malloc(buffer_size);

    // Check allocation success - SEM FALLBACK
    if (!gate_out || !up_out) {
        fprintf(stderr, "[Batched SwiGLU] CRITICAL: Failed to allocate %I64u bytes\n", total_required);
        if (gate_out) free(gate_out);
        if (up_out) free(up_out);
        raise_memory_error("Batched SwiGLU MLP - malloc failed");
        return;  // Never reached
    }

    // Step 1: Gate projection (batched)
    for (int t = 0; t < total_tokens; t++) {
        int hidden_offset = t * D;
        int gate_offset = t * intermediate_size;

        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            for (int d = 0; d < D; d++) {
                sum += hidden_states[hidden_offset + d] * gate_weight[i * D + d];
            }
            gate_out[gate_offset + i] = sum;
        }
    }

    // Step 2: Up projection (batched)
    for (int t = 0; t < total_tokens; t++) {
        int hidden_offset = t * D;
        int up_offset = t * intermediate_size;

        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            for (int d = 0; d < D; d++) {
                sum += hidden_states[hidden_offset + d] * up_weight[i * D + d];
            }
            up_out[up_offset + i] = sum;
        }
    }

    // Step 3: Down projection with fused SiLU (batched)
    for (int t = 0; t < total_tokens; t++) {
        int swiglu_offset = t * intermediate_size;
        int out_offset = t * D;

        for (int d = 0; d < D; d++) {
            float sum = 0.0f;
            for (int i = 0; i < intermediate_size; i++) {
                float gate_silu = silu(gate_out[swiglu_offset + i]);
                sum += gate_silu * up_out[swiglu_offset + i] * down_weight[d * intermediate_size + i];
            }
            output[out_offset + d] = sum;
        }
    }

    // Free temporary buffers
    free(gate_out);
    free(up_out);
}

// ============================================================================
// TENSOR DIRECT FORWARD (SEM CONVERSÃO PYTHON!) - SEM FALLBACK
// ============================================================================

/**
 * Qwen3 SwiGLU MLP forward pass com tensores diretos.
 * 
 * SEM FALLBACK - Se memoria insuficiente, ERRO FATAL.
 *
 * Esta função aceita ponteiros de dados diretamente, evitando
 * a conversão lenta Python list → C++ array.
 *
 * @param hidden_ptr Ponteiro para hidden_states [B, S, D]
 * @param gate_w_ptr Ponteiro para gate_weight [intermediate, D]
 * @param gate_b_ptr Ponteiro para gate_bias [intermediate]
 * @param up_w_ptr Ponteiro para up_weight [intermediate, D]
 * @param up_b_ptr Ponteiro para up_bias [intermediate]
 * @param down_w_ptr Ponteiro para down_weight [D, intermediate]
 * @param down_b_ptr Ponteiro para down_bias [D]
 * @param output_ptr Ponteiro para output [B, S, D]
 * @param B, S, D Dimensões do tensor
 * @param intermediate_size MLP intermediate dimension
 */
EXPORT void qwen3_swiglu_mlp_forward_tensor(
    const float* hidden_ptr,
    const float* gate_w_ptr,
    const float* gate_b_ptr,
    const float* up_w_ptr,
    const float* up_b_ptr,
    const float* down_w_ptr,
    const float* down_b_ptr,
    float* output_ptr,
    int B, int S, int D,
    int intermediate_size
) {
    // Calculate required memory for temporary buffers
    uint64_t buffer_size = (uint64_t)B * S * intermediate_size * sizeof(float);
    uint64_t total_required = buffer_size * 3;  // 3 temporary buffers

    // MEMORY GUARD: Check if allocation is safe - SEM FALLBACK
    if (!is_allocation_safe(total_required)) {
        fprintf(stderr, "[SwiGLU Tensor Direct] CRITICAL: Memory limit exceeded\n");
        fprintf(stderr, "  Required: %I64u bytes (%.2f MB)\n", total_required, (double)total_required / 1024.0 / 1024.0);
        raise_memory_error("SwiGLU Tensor Direct - insufficient memory for temporary buffers");
        return;  // Never reached
    }

    // Temporary buffers (allocated once) using safe malloc - SEM FALLBACK
    float* gate_out = (float*)safe_malloc(buffer_size);
    float* up_out = (float*)safe_malloc(buffer_size);
    float* swiglu_out = (float*)safe_malloc(buffer_size);

    // Check allocation success - SEM FALLBACK
    if (!gate_out || !up_out || !swiglu_out) {
        fprintf(stderr, "[SwiGLU Tensor Direct] CRITICAL: Failed to allocate %I64u bytes\n", total_required);
        if (gate_out) free(gate_out);
        if (up_out) free(up_out);
        if (swiglu_out) free(swiglu_out);
        raise_memory_error("SwiGLU Tensor Direct - malloc failed");
        return;  // Never reached
    }

    const int total_tokens = B * S;

    // Step 1: Gate projection + SiLU
    // gate_out = hidden @ gate_weight.T + gate_bias
    #pragma omp parallel for
    for (int t = 0; t < total_tokens; t++) {
        const float* hidden_t = hidden_ptr + t * D;
        float* gate_t = gate_out + t * intermediate_size;

        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            const float* gate_w_i = gate_w_ptr + i * D;

            // Dot product: hidden @ gate_weight.T
            // SIMD auto-vectorized
            for (int j = 0; j < D; j++) {
                sum += hidden_t[j] * gate_w_i[j];
            }

            // Add bias
            if (gate_b_ptr) sum += gate_b_ptr[i];

            // SiLU activation: x * sigmoid(x)
            if (sum < -500.0f) {;
                gate_t[i] = 0.0f;
            } else if (sum > 500.0f) {;
                gate_t[i] = sum;
            } else {
                float sigmoid = 1.0f / (1.0f + expf(-sum));
                gate_t[i] = sum * sigmoid;
            }
        }
    }

    // Step 2: Up projection (no activation)
    // up_out = hidden @ up_weight.T + up_bias
    #pragma omp parallel for
    for (int t = 0; t < total_tokens; t++) {
        const float* hidden_t = hidden_ptr + t * D;
        float* up_t = up_out + t * intermediate_size;

        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            const float* up_w_i = up_w_ptr + i * D;

            // SIMD auto-vectorized
            for (int j = 0; j < D; j++) {
                sum += hidden_t[j] * up_w_i[j];
            }

            if (up_b_ptr) sum += up_b_ptr[i];
            up_t[i] = sum;
        }
    }

    // Step 3: SwiGLU (element-wise multiply)
    // swiglu_out = gate_out * up_out
    #pragma omp parallel for
    for (int i = 0; i < total_tokens * intermediate_size; i++) {
        swiglu_out[i] = gate_out[i] * up_out[i];
    }

    // Step 4: Down projection
    // output = swiglu_out @ down_weight.T + down_bias
    #pragma omp parallel for
    for (int t = 0; t < total_tokens; t++) {
        const float* swiglu_t = swiglu_out + t * intermediate_size;
        float* output_t = output_ptr + t * D;

        for (int i = 0; i < D; i++) {
            float sum = 0.0f;
            const float* down_w_i = down_w_ptr + i * intermediate_size;

            // SIMD auto-vectorized
            for (int j = 0; j < intermediate_size; j++) {
                sum += swiglu_t[j] * down_w_i[j];
            }

            if (down_b_ptr) sum += down_b_ptr[i];
            output_t[i] = sum;
        }
    }

    // Free temporary buffers
    free(gate_out);
    free(up_out);
    free(swiglu_out);
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_swiglu_mlp_version() {
    return "1.0.0 (no fallback)";
}
