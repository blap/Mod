/**
 * =============================================================================
 * VISION ATTENTION - SigLIP2 Self-Attention Implementation
 * =============================================================================
 *
 * Implementation C++ otimizada para SigLIP2 Multi-Head Self-Attention.
 *
 * Este módulo fornece:
 * - QKV projection fusionado
 * - Scaled Dot-Product Attention eficiente
 * - Output projection otimizado
 * - Suporte a batch processing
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

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// CONFIGURAÇÕES E CONSTANTES
// ============================================================================

#define VISION_HIDDEN_SIZE 1024
#define VISION_NUM_HEADS 16
#define VISION_HEAD_DIM 64  // 1024 / 16
#define VISION_LAYER_NORM_EPS 1e-6

// ============================================================================
// SIGLIP2 ATTENTION FORWARD PASS
// ============================================================================

/**
 * SigLIP2 Multi-Head Self-Attention forward pass.
 * 
 * Layout: All tensors use [B, N, D] layout consistently.
 * For multi-head: head h, dim d is at offset (h * head_dim + d) within D.
 * 
 * @param hidden_states Input [B, N, D]
 * @param qkv_weight QKV projection weight [3*D, D]
 * @param qkv_bias QKV projection bias [3*D]
 * @param out_weight Output projection weight [D, D]
 * @param out_bias Output projection bias [D]
 * @param output Output [B, N, D]
 * @param B, N, D Dimensions
 * @param num_heads Number of attention heads
 */
EXPORT void siglip2_attention_forward(
    const float* hidden_states,
    const float* qkv_weight,
    const float* qkv_bias,
    const float* out_weight,
    const float* out_bias,
    float* output,
    int B, int N, int D,
    int num_heads
) {
    int head_dim = D / num_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    
    // Allocate Q, K, V: [B, N, D]
    float* q = (float*)malloc(B * N * D * sizeof(float));
    float* k = (float*)malloc(B * N * D * sizeof(float));
    float* v = (float*)malloc(B * N * D * sizeof(float));
    
    // ==========================================================================
    // Step 1: QKV Projection
    // hidden_states: [B, N, D]
    // qkv_weight: [3*D, D] = [Q_weight; K_weight; V_weight] where each is [D, D]
    // qkv_bias: [3*D] = [Q_bias; K_bias; V_bias]
    // ==========================================================================
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int in_offset = (b * N + n) * D;
            
            // Project to Q, K, V
            for (int d = 0; d < D; d++) {
                // Q projection
                float q_val = qkv_bias[d];
                // K projection
                float k_val = qkv_bias[D + d];
                // V projection
                float v_val = qkv_bias[2 * D + d];
                
                for (int d2 = 0; d2 < D; d2++) {
                    float h = hidden_states[in_offset + d2];
                    q_val += h * qkv_weight[d * D + d2];
                    k_val += h * qkv_weight[(D + d) * D + d2];
                    v_val += h * qkv_weight[(2 * D + d) * D + d2];
                }
                
                q[in_offset + d] = q_val;
                k[in_offset + d] = k_val;
                v[in_offset + d] = v_val;
            }
        }
    }
    
    // ==========================================================================
    // Step 2: Multi-Head Attention
    // Allocate attention output: [B, N, D]
    // ==========================================================================
    float* attn_out = (float*)malloc(B * N * D * sizeof(float));
    
    // For each batch and position
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int out_offset = (b * N + n) * D;
            
            // For each head
            for (int h = 0; h < num_heads; h++) {
                int head_start = h * head_dim;
                
                // Allocate scores for this query position: [N]
                float* scores = (float*)malloc(N * sizeof(float));
                
                // Compute attention scores: Q[b,n,h] @ K[b,:,h].T * scale
                for (int j = 0; j < N; j++) {
                    float score = 0.0f;
                    int k_offset = (b * N + j) * D;
                    
                    // Dot product over head dimension
                    for (int d = 0; d < head_dim; d++) {
                        float q_val = q[out_offset + head_start + d];
                        float k_val = k[k_offset + head_start + d];
                        score += q_val * k_val;
                    }
                    scores[j] = score * scale;
                }
                
                // Softmax over scores
                float max_score = -1e20f;
                for (int j = 0; j < N; j++) {
                    if (scores[j] > max_score) {
                        max_score = scores[j];
                    }
                }
                
                float sum = 0.0f;
                for (int j = 0; j < N; j++) {
                    scores[j] = expf(scores[j] - max_score);
                    sum += scores[j];
                }
                
                float inv_sum = 1.0f / (sum + 1e-6f);
                for (int j = 0; j < N; j++) {
                    scores[j] *= inv_sum;
                }
                
                // Apply attention to values: sum_j(scores[j] * V[b,j,h])
                for (int d = 0; d < head_dim; d++) {
                    float result = 0.0f;
                    for (int j = 0; j < N; j++) {
                        int v_offset = (b * N + j) * D;
                        float v_val = v[v_offset + head_start + d];
                        result += scores[j] * v_val;
                    }
                    // Store to attention output
                    attn_out[out_offset + head_start + d] = result;
                }
                
                free(scores);
            }
        }
    }
    
    // ==========================================================================
    // Step 3: Output Projection
    // attn_out: [B, N, D], out_weight: [D, D], out_bias: [D]
    // ==========================================================================
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int out_offset = (b * N + n) * D;
            
            for (int d = 0; d < D; d++) {
                float result = out_bias[d];
                for (int d2 = 0; d2 < D; d2++) {
                    result += attn_out[out_offset + d2] * out_weight[d * D + d2];
                }
                output[out_offset + d] = result;
            }
        }
    }
    
    // Cleanup
    free(q);
    free(k);
    free(v);
    free(attn_out);
}

// ============================================================================
// SIGLIP2 TRANSFORMER BLOCK
// ============================================================================

/**
 * SigLIP2 Transformer Block forward pass.
 *
 * Unifica Attention + MLP + LayerNorm em kernel único.
 * Usa buffers temporarios allocatesdos pelo Python para evitar memory corruption.
 *
 * @param hidden_states Input/Output [B, N, D]
 * @param attn_qkv_weight Attention QKV weight [3*D, D]
 * @param attn_qkv_bias Attention QKV bias [3*D]
 * @param attn_out_weight Attention output weight [D, D]
 * @param attn_out_bias Attention output bias [D]
 * @param mlp_fc1_weight MLP FC1 weight [intermediate, D]
 * @param mlp_fc1_bias MLP FC1 bias [intermediate]
 * @param mlp_fc2_weight MLP FC2 weight [D, intermediate]
 * @param mlp_fc2_bias MLP FC2 bias [D]
 * @param ln1_weight LayerNorm 1 weight [D]
 * @param ln1_bias LayerNorm 1 bias [D]
 * @param ln2_weight LayerNorm 2 weight [D]
 * @param ln2_bias LayerNorm 2 bias [D]
 * @param temp_buffer1 Temporary buffer 1 [B, N, D] - allocated by Python
 * @param temp_buffer2 Temporary buffer 2 [B, N, D] - allocated by Python
 * @param temp_buffer3 Temporary buffer 3 [B, N, intermediate] - allocated by Python
 * @param B, N, D Dimensões
 * @param num_heads Número de heads
 * @param intermediate_size MLP intermediate dimension
 */
EXPORT void siglip2_transformer_block(
    float* hidden_states,
    const float* attn_qkv_weight,
    const float* attn_qkv_bias,
    const float* attn_out_weight,
    const float* attn_out_bias,
    const float* mlp_fc1_weight,
    const float* mlp_fc1_bias,
    const float* mlp_fc2_weight,
    const float* mlp_fc2_bias,
    const float* ln1_weight,
    const float* ln1_bias,
    const float* ln2_weight,
    const float* ln2_bias,
    float* temp_buffer1,  // attn_input: [B, N, D]
    float* temp_buffer2,  // attn_output: [B, N, D]
    float* temp_buffer3,  // mlp_hidden: [B, N, intermediate]
    int B, int N, int D,
    int num_heads,
    int intermediate_size
) {
    int head_dim = D / num_heads;

    // Use Python-allocated buffers instead of malloc
    float* attn_input = temp_buffer1;
    float* attn_output = temp_buffer2;
    float* mlp_hidden = temp_buffer3;
    float* mlp_input = hidden_states;  // Reuse hidden_states for mlp_input (will be overwritten)
    float* mlp_output = temp_buffer1;  // Reuse temp_buffer1 for mlp_output

    // Step 1: LayerNorm 1 (pre-attention)
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int offset = (b * N + n) * D;

            // Compute RMS
            float sum_sq = 0.0f;
            for (int d = 0; d < D; d++) {
                float val = hidden_states[offset + d];
                sum_sq += val * val;
            }
            float rms = sqrtf(sum_sq / D + VISION_LAYER_NORM_EPS);

            // Normalize and apply weight/bias
            for (int d = 0; d < D; d++) {
                attn_input[offset + d] = (hidden_states[offset + d] / rms) * ln1_weight[d] + ln1_bias[d];
            }
        }
    }

    // Step 2: Attention
    siglip2_attention_forward(
        attn_input,
        attn_qkv_weight,
        attn_qkv_bias,
        attn_out_weight,
        attn_out_bias,
        attn_output,
        B, N, D, num_heads
    );

    // Step 3: Add residual (attention output + original input)
    // Store result in mlp_input (which will be used for LayerNorm 2)
    for (int i = 0; i < B * N * D; i++) {
        mlp_input[i] = hidden_states[i] + attn_output[i];
    }

    // Step 4: LayerNorm 2 (pre-MLP)
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int offset = (b * N + n) * D;

            // Compute RMS
            float sum_sq = 0.0f;
            for (int d = 0; d < D; d++) {
                float val = mlp_input[offset + d];
                sum_sq += val * val;
            }
            float rms = sqrtf(sum_sq / D + VISION_LAYER_NORM_EPS);

            // Normalize and apply weight/bias
            for (int d = 0; d < D; d++) {
                mlp_input[offset + d] = (mlp_input[offset + d] / rms) * ln2_weight[d] + ln2_bias[d];
            }
        }
    }

    // Step 5: MLP FC1 + GELU
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int in_offset = (b * N + n) * D;
            int hidden_offset = (b * N + n) * intermediate_size;

            for (int i = 0; i < intermediate_size; i++) {
                float val = mlp_fc1_bias[i];
                for (int d = 0; d < D; d++) {
                    val += mlp_input[in_offset + d] * mlp_fc1_weight[i * D + d];
                }

                // GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                float x = val;
                float gelu = 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / 3.14159f) * (x + 0.044715f * x * x * x)));
                mlp_hidden[hidden_offset + i] = gelu;
            }
        }
    }

    // Step 6: MLP FC2
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int hidden_offset = (b * N + n) * intermediate_size;
            int out_offset = (b * N + n) * D;

            for (int d = 0; d < D; d++) {
                float val = mlp_fc2_bias[d];
                for (int i = 0; i < intermediate_size; i++) {
                    val += mlp_hidden[hidden_offset + i] * mlp_fc2_weight[d * intermediate_size + i];
                }
                mlp_output[out_offset + d] = val;
            }
        }
    }

    // Step 7: Add residual (MLP output + attention residual)
    for (int i = 0; i < B * N * D; i++) {
        hidden_states[i] = mlp_input[i] + mlp_output[i];
    }

    // NO free() needed - buffers are allocated by Python
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_vision_attention_version() {
    return "1.0.0";
}
