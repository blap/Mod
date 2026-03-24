/**
 * =============================================================================
 * VISION ENCODER - SigLIP2 Implementation
 * =============================================================================
 *
 * Implementation C++ do SigLIP2 Vision Encoder para Qwen3-VL-2B.
 *
 * Este módulo fornece:
 * - Patch Embedding com Conv2d
 * - Position Embeddings interpoláveis
 * - Transformer Blocks com Attention e MLP (OpenMP otimizado)
 * - RMSNorm e GELU activation
 * - Suporte a resoluções dinâmicas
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

// OpenMP support
#ifdef _OPENMP
#include <omp.h>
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
#define VISION_NUM_LAYERS 24
#define VISION_PATCH_SIZE 16
#define VISION_IMAGE_SIZE 384
#define VISION_IN_CHANNELS 3
#define VISION_LAYER_NORM_EPS 1e-6
#define VISION_HIDDEN_ACT "gelu_pytorch_tanh"

// ============================================================================
// PATCH EMBEDDING
// ============================================================================

/**
 * Patch Embedding: Converte imagem em patches via convolução.
 *
 * @param image Imagem de entrada [B, C, H, W]
 * @param weight Peso do kernel [D, C, patch, patch]
 * @param output Output [B, N, D] onde N = (H/patch) * (W/patch)
 * @param batch, channels, height, width Dimensões da imagem
 * @param patch_size, hidden_dim Dimensões do patch
 */
EXPORT void patch_embedding(
    const float* image,
    const float* weight,
    float* output,
    int batch, int channels, int height, int width,
    int patch_size, int hidden_dim
) {
    int out_h = height / patch_size;
    int out_w = width / patch_size;
    int num_patches = out_h * out_w;
    
    // Im2col + GEMM simplificado
    for (int b = 0; b < batch; b++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                int patch_idx = (oh * out_w + ow);
                
                // Extrair patch [C, patch, patch]
                for (int d = 0; d < hidden_dim; d++) {
                    float sum = 0.0f;
                    
                    // Convolução
                    for (int c = 0; c < channels; c++) {
                        for (int ph = 0; ph < patch_size; ph++) {
                            for (int pw = 0; pw < patch_size; pw++) {
                                int img_h = oh * patch_size + ph;
                                int img_w = ow * patch_size + pw;
                                
                                int img_idx = ((b * channels + c) * height + img_h) * width + img_w;
                                int w_idx = ((d * channels + c) * patch_size + ph) * patch_size + pw;
                                
                                sum += image[img_idx] * weight[w_idx];
                            }
                        }
                    }
                    
                    output[(b * num_patches + patch_idx) * hidden_dim + d] = sum;
                }
            }
        }
    }
}

// ============================================================================
// POSITION EMBEDDING INTERPOLATION
// ============================================================================

/**
 * Bilinear interpolation para position embeddings.
 *
 * @param pos_embed Position embeddings originais [N_orig, D]
 * @param output Position embeddings interpolados [N_new, D]
 * @param orig_h, orig_w Dimensões originais da grid
 * @param new_h, new_w Novas dimensões da grid
 * @param hidden_dim Dimensão do embedding
 */
EXPORT void interpolate_position_embeddings(
    const float* pos_embed,
    float* output,
    int orig_h, int orig_w,
    int new_h, int new_w,
    int hidden_dim
) {
    int orig_n = orig_h * orig_w;
    int new_n = new_h * new_w;
    
    for (int pos = 0; pos < new_n; pos++) {
        int row = pos / new_w;
        int col = pos % new_w;
        
        // Calculatesr coordenadas na grid original
        float orig_row = (float)row * orig_h / new_h;
        float orig_col = (float)col * orig_w / new_w;
        
        int r0 = (int)floorf(orig_row);
        int c0 = (int)floorf(orig_col);
        int r1 = r0 + 1;
        int c1 = c0 + 1;
        
        // Clamp para limites válidos
        if (r1 >= orig_h) r1 = orig_h - 1;
        if (c1 >= orig_w) c1 = orig_w - 1;
        
        // Coeficientes de interpolação
        float dr = orig_row - r0;
        float dc = orig_col - c0;
        
        // Interpolação bilinear para cada dimensão
        for (int d = 0; d < hidden_dim; d++) {
            float v00 = pos_embed[(r0 * orig_w + c0) * hidden_dim + d];
            float v01 = pos_embed[(r0 * orig_w + c1) * hidden_dim + d];
            float v10 = pos_embed[(r1 * orig_w + c0) * hidden_dim + d];
            float v11 = pos_embed[(r1 * orig_w + c1) * hidden_dim + d];
            
            float v0 = v00 * (1.0f - dc) + v01 * dc;
            float v1 = v10 * (1.0f - dc) + v11 * dc;
            float v = v0 * (1.0f - dr) + v1 * dr;
            
            output[(pos * hidden_dim + d)] = v;
        }
    }
}

// ============================================================================
// VISION TRANSFORMER BLOCK
// ============================================================================

/**
 * Vision Transformer Block com Attention e MLP.
 *
 * @param hidden Hidden states [B, N, D]
 * @param q_weight, k_weight, v_weight, out_weight Pesos da attention
 * @param mlp_fc1_weight, mlp_fc2_weight Pesos do MLP
 * @param ln1_weight, ln2_weight Pesos da LayerNorm
 * @param batch, patches, hidden_dim Dimensões
 * @param num_heads Número de heads
 */
EXPORT void vision_transformer_block(
    float* hidden,
    const float* q_weight, const float* k_weight, const float* v_weight, const float* out_weight,
    const float* mlp_fc1_weight, const float* mlp_fc2_weight,
    const float* ln1_weight, const float* ln2_weight,
    int batch, int patches, int hidden_dim, int num_heads
) {
    int head_dim = hidden_dim / num_heads;
    int total_size = batch * patches * hidden_dim;
    
    // Allocatesr buffers temporários
    float* q = (float*)malloc(total_size * sizeof(float));
    float* k = (float*)malloc(total_size * sizeof(float));
    float* v = (float*)malloc(total_size * sizeof(float));
    float* attn_out = (float*)malloc(total_size * sizeof(float));
    float* mlp_hidden = (float*)malloc(batch * patches * (hidden_dim * 4) * sizeof(float));
    
    // RMSNorm + QKV projection
    for (int i = 0; i < total_size; i++) {
        int b = i / (patches * hidden_dim);
        int p = (i / hidden_dim) % patches;
        int d = i % hidden_dim;
        
        // RMSNorm
        float sum_sq = 0.0f;
        for (int j = 0; j < hidden_dim; j++) {
            float val = hidden[(b * patches + p) * hidden_dim + j];
            sum_sq += val * val;
        }
        float rms = sqrtf(sum_sq / hidden_dim + VISION_LAYER_NORM_EPS);
        
        // Normalizar e projetar Q, K, V
        float norm_val = hidden[i] / rms * ln1_weight[d];
        
        // Q projection
        float q_val = 0.0f;
        for (int h = 0; h < hidden_dim; h++) {
            q_val += norm_val * q_weight[d * hidden_dim + h];
        }
        q[i] = q_val;
        
        // K projection
        float k_val = 0.0f;
        for (int h = 0; h < hidden_dim; h++) {
            k_val += norm_val * k_weight[d * hidden_dim + h];
        }
        k[i] = k_val;
        
        // V projection
        float v_val = 0.0f;
        for (int h = 0; h < hidden_dim; h++) {
            v_val += norm_val * v_weight[d * hidden_dim + h];
        }
        v[i] = v_val;
    }
    
    // Attention: Q @ K.T @ V
    float scale = 1.0f / sqrtf((float)head_dim);
    
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int s = 0; s < patches; s++) {
                // Calculatesr scores de atenção
                float* scores = (float*)malloc(patches * sizeof(float));
                float max_score = -1e20f;
                
                for (int t = 0; t < patches; t++) {
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        int q_idx = ((b * num_heads + h) * patches + s) * head_dim + d;
                        int k_idx = ((b * num_heads + h) * patches + t) * head_dim + d;
                        score += q[q_idx] * k[k_idx];
                    }
                    score *= scale;
                    scores[t] = score;
                    
                    if (scores[t] > max_score) {
                        max_score = scores[t];
                    }
                }
                
                // Softmax
                float sum = 0.0f;
                for (int t = 0; t < patches; t++) {
                    scores[t] = expf(scores[t] - max_score);
                    sum += scores[t];
                }
                float inv_sum = 1.0f / (sum + 1e-6f);
                
                // Aplicar atenção aos values
                for (int d = 0; d < head_dim; d++) {
                    float result = 0.0f;
                    for (int t = 0; t < patches; t++) {
                        float weight = scores[t] * inv_sum;
                        int v_idx = ((b * num_heads + h) * patches + t) * head_dim + d;
                        result += weight * v[v_idx];
                    }
                    int out_idx = ((b * num_heads + h) * patches + s) * head_dim + d;
                    attn_out[out_idx] = result;
                }
                
                free(scores);
            }
        }
    }
    
    // Output projection + residual
    for (int i = 0; i < total_size; i++) {
        int b = i / (patches * hidden_dim);
        int p = (i / hidden_dim) % patches;
        int d = i % hidden_dim;
        
        float out_val = 0.0f;
        for (int h = 0; h < hidden_dim; h++) {
            out_val += attn_out[i] * out_weight[d * hidden_dim + h];
        }
        
        // Residual connection
        hidden[i] += out_val;
    }
    
    // MLP: FC1 -> GELU -> FC2
    int mlp_hidden_size = hidden_dim * 4;
    
    for (int i = 0; i < total_size; i++) {
        int b = i / (patches * hidden_dim);
        int p = (i / hidden_dim) % patches;
        int d = i % hidden_dim;
        
        // RMSNorm
        float sum_sq = 0.0f;
        for (int j = 0; j < hidden_dim; j++) {
            float val = hidden[(b * patches + p) * hidden_dim + j];
            sum_sq += val * val;
        }
        float rms = sqrtf(sum_sq / hidden_dim + VISION_LAYER_NORM_EPS);
        float norm_val = hidden[i] / rms * ln2_weight[d];
        
        // FC1
        for (int m = 0; m < mlp_hidden_size; m++) {
            float val = 0.0f;
            for (int h = 0; h < hidden_dim; h++) {
                val += norm_val * mlp_fc1_weight[m * hidden_dim + h];
            }
            
            // GELU activation
            float x = val;
            float gelu_val = 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / 3.14159f) * (x + 0.044715f * x * x * x)));
            
            mlp_hidden[(b * patches + p) * mlp_hidden_size + m] = gelu_val;
        }
    }
    
    // FC2 + residual
    for (int i = 0; i < total_size; i++) {
        int b = i / (patches * hidden_dim);
        int p = (i / hidden_dim) % patches;
        int d = i % hidden_dim;
        
        float out_val = 0.0f;
        for (int m = 0; m < mlp_hidden_size; m++) {
            out_val += mlp_hidden[(b * patches + p) * mlp_hidden_size + m] * mlp_fc2_weight[d * mlp_hidden_size + m];
        }
        
        hidden[i] += out_val;
    }
    
    // Freesr buffers
    free(q);
    free(k);
    free(v);
    free(attn_out);
    free(mlp_hidden);
}

// ============================================================================
// SIGLIP2 TRANSFORMER BLOCK - OTIMIZADO COM OPENMP
// ============================================================================

/**
 * SigLIP2 Transformer Block - Otimizado com OpenMP
 * 
 * Implementation altamente otimizada usando paralelização OpenMP para
 * acelerar o processesmento dos 24 transformer blocks do vision encoder.
 * 
 * Layout de tensores: [B, N, D] onde:
 *   B = batch size
 *   N = número de patches/posições
 *   D = dimensão do hidden state (1024)
 * 
 * @param hidden_states Input/Output [B, N, D] - inplace update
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
 * @param B Batch size
 * @param N Number of patches/positions
 * @param D Hidden dimension
 * @param num_heads Number of attention heads
 * @param intermediate_size MLP intermediate dimension
 * @param temp_buffer Temporary buffer [B*N*D*4 + B*N*intermediate_size + B*num_heads*N*N]
 */
EXPORT void siglip2_transformer_block_fast(
    float* __restrict hidden_states,
    const float* __restrict attn_qkv_weight,
    const float* __restrict attn_qkv_bias,
    const float* __restrict attn_out_weight,
    const float* __restrict attn_out_bias,
    const float* __restrict mlp_fc1_weight,
    const float* __restrict mlp_fc1_bias,
    const float* __restrict mlp_fc2_weight,
    const float* __restrict mlp_fc2_bias,
    const float* __restrict ln1_weight,
    const float* __restrict ln1_bias,
    const float* __restrict ln2_weight,
    const float* __restrict ln2_bias,
    int B, int N, int D,
    int num_heads,
    int intermediate_size,
    float* __restrict temp_buffer
) {
    int head_dim = D / num_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    const float eps = 1e-6f;
    
    // Temporary buffers from provided temp_buffer
    // Layout: [q | k | v | attn_out | mlp_hidden | scores]
    float* __restrict q = temp_buffer;
    float* __restrict k = q + B * N * D;
    float* __restrict v = k + B * N * D;
    float* __restrict attn_out = v + B * N * D;
    float* __restrict mlp_hidden = attn_out + B * N * D;
    float* __restrict scores = mlp_hidden + B * N * intermediate_size;
    
    // ========================================================================
    // Step 1: QKV Projection - PARALLELIZED with loop unrolling
    // ========================================================================
    #pragma omp parallel for
    for (int bn = 0; bn < B * N; bn++) {
        int offset = bn * D;
        
        // QKV projection
        for (int d = 0; d < D; d++) {
            float q_val = attn_qkv_bias[d];
            float k_val = attn_qkv_bias[D + d];
            float v_val = attn_qkv_bias[2 * D + d];
            
            const float* __restrict w_q = attn_qkv_weight + d * D;
            const float* __restrict w_k = attn_qkv_weight + (D + d) * D;
            const float* __restrict w_v = attn_qkv_weight + (2 * D + d) * D;
            const float* __restrict h = hidden_states + offset;
            
            // Unrolled dot product - process 4 elements at a time
            int d2 = 0;
            for (; d2 + 3 < D; d2 += 4) {
                q_val += h[d2] * w_q[d2] + h[d2+1] * w_q[d2+1] + h[d2+2] * w_q[d2+2] + h[d2+3] * w_q[d2+3];
                k_val += h[d2] * w_k[d2] + h[d2+1] * w_k[d2+1] + h[d2+2] * w_k[d2+2] + h[d2+3] * w_k[d2+3];
                v_val += h[d2] * w_v[d2] + h[d2+1] * w_v[d2+1] + h[d2+2] * w_v[d2+2] + h[d2+3] * w_v[d2+3];
            }
            for (; d2 < D; d2++) {
                q_val += h[d2] * w_q[d2];
                k_val += h[d2] * w_k[d2];
                v_val += h[d2] * w_v[d2];
            }
            
            q[offset + d] = q_val;
            k[offset + d] = k_val;
            v[offset + d] = v_val;
        }
    }
    
    // ========================================================================
    // Step 2: Multi-Head Attention - Optimized
    // ========================================================================
    #pragma omp parallel for
    for (int bh = 0; bh < B * num_heads; bh++) {
        int b = bh / num_heads;
        int h = bh % num_heads;
        int head_start = h * head_dim;
        
        float* __restrict thread_scores = scores + bh * N;
        
        for (int n = 0; n < N; n++) {
            int q_offset = (b * N + n) * D;
            int score_base = n * N;
            
            const float* __restrict q_head = q + q_offset + head_start;
            
            // Compute attention scores
            for (int j = 0; j < N; j++) {
                int k_offset = (b * N + j) * D;
                const float* __restrict k_head = k + k_offset + head_start;
                
                float score = 0.0f;
                int d = 0;
                for (; d + 7 < head_dim; d += 8) {
                    score += q_head[d] * k_head[d] + q_head[d+1] * k_head[d+1] + 
                             q_head[d+2] * k_head[d+2] + q_head[d+3] * k_head[d+3] +
                             q_head[d+4] * k_head[d+4] + q_head[d+5] * k_head[d+5] +
                             q_head[d+6] * k_head[d+6] + q_head[d+7] * k_head[d+7];
                }
                for (; d < head_dim; d++) {
                    score += q_head[d] * k_head[d];
                }
                
                thread_scores[score_base + j] = score * scale;
            }
            
            // Softmax
            float max_score = thread_scores[score_base];
            for (int j = 1; j < N; j++) {
                if (thread_scores[score_base + j] > max_score)
                    max_score = thread_scores[score_base + j];
            }
            
            float sum = 0.0f;
            for (int j = 0; j < N; j++) {
                thread_scores[score_base + j] = expf(thread_scores[score_base + j] - max_score);
                sum += thread_scores[score_base + j];
            }
            
            float inv_sum = 1.0f / (sum + eps);
            
            // Apply attention to values
            for (int d = 0; d < head_dim; d++) {
                float result = 0.0f;
                for (int j = 0; j < N; j++) {
                    result += thread_scores[score_base + j] * v[(b * N + j) * D + head_start + d];
                }
                attn_out[q_offset + head_start + d] = result * inv_sum;
            }
        }
    }
    
    // ========================================================================
    // Step 3: Output Projection + Residual
    // ========================================================================
    #pragma omp parallel for
    for (int bn = 0; bn < B * N; bn++) {
        int offset = bn * D;
        
        for (int d = 0; d < D; d++) {
            float result = attn_out_bias[d];
            const float* __restrict w = attn_out_weight + d * D;
            const float* __restrict a = attn_out + offset;
            
            int d2 = 0;
            for (; d2 + 3 < D; d2 += 4) {
                result += a[d2] * w[d2] + a[d2+1] * w[d2+1] + a[d2+2] * w[d2+2] + a[d2+3] * w[d2+3];
            }
            for (; d2 < D; d2++) {
                result += a[d2] * w[d2];
            }
            
            hidden_states[offset + d] = result + hidden_states[offset + d];
        }
    }
    
    // ========================================================================
    // Step 4: LayerNorm 2 (RMSNorm)
    // ========================================================================
    #pragma omp parallel for
    for (int bn = 0; bn < B * N; bn++) {
        int offset = bn * D;
        
        float sum_sq = 0.0f;
        for (int d = 0; d < D; d++) {
            float val = hidden_states[offset + d];
            sum_sq += val * val;
        }
        float inv_rms = 1.0f / sqrtf(sum_sq / D + eps);
        
        for (int d = 0; d < D; d++) {
            hidden_states[offset + d] = hidden_states[offset + d] * inv_rms * ln2_weight[d] + ln2_bias[d];
        }
    }
    
    // ========================================================================
    // Step 5: MLP FC1 + GELU - Fast approximation
    // ========================================================================
    #pragma omp parallel for
    for (int bn = 0; bn < B * N; bn++) {
        int in_offset = bn * D;
        int hidden_offset = bn * intermediate_size;
        
        for (int i = 0; i < intermediate_size; i++) {
            float val = mlp_fc1_bias[i];
            const float* __restrict w = mlp_fc1_weight + i * D;
            const float* __restrict h = hidden_states + in_offset;
            
            int d = 0;
            for (; d + 3 < D; d += 4) {
                val += h[d] * w[d] + h[d+1] * w[d+1] + h[d+2] * w[d+2] + h[d+3] * w[d+3];
            }
            for (; d < D; d++) {
                val += h[d] * w[d];
            }
            
            // Fast GELU approximation: x * sigmoid(1.702 * x)
            float x = val;
            float sig = 1.0f / (1.0f + expf(-1.702f * x));
            mlp_hidden[hidden_offset + i] = x * sig;
        }
    }
    
    // ========================================================================
    // Step 6: MLP FC2 + Residual
    // ========================================================================
    #pragma omp parallel for
    for (int bn = 0; bn < B * N; bn++) {
        int hidden_offset = bn * intermediate_size;
        int out_offset = bn * D;
        
        for (int d = 0; d < D; d++) {
            float val = mlp_fc2_bias[d];
            const float* __restrict w = mlp_fc2_weight + d * intermediate_size;
            const float* __restrict m = mlp_hidden + hidden_offset;
            
            int i = 0;
            for (; i + 3 < intermediate_size; i += 4) {
                val += m[i] * w[i] + m[i+1] * w[i+1] + m[i+2] * w[i+2] + m[i+3] * w[i+3];
            }
            for (; i < intermediate_size; i++) {
                val += m[i] * w[i];
            }
            
            hidden_states[out_offset + d] = val + hidden_states[out_offset + d];
        }
    }
}

// ============================================================================
// SIGLIP2 VISION ENCODER COMPLETO
// ============================================================================

/**
 * SigLIP2 Vision Encoder completo.
 *
 * @param pixel_values Imagens de entrada [B, C, H, W]
 * @param patch_embed_weight Pesos do patch embedding
 * @param pos_embed Position embeddings
 * @param transformer_weights Pesos dos transformer blocks
 * @param output Features de saída [B, N, D]
 * @param batch, channels, height, width Dimensões da imagem
 * @param hidden_dim, num_heads, num_layers Dimensões do modelo
 * @param patch_size Tamanho do patch
 */
EXPORT void siglip2_vision_encoder(
    const float* pixel_values,
    const float* patch_embed_weight,
    const float* pos_embed,
    const float* transformer_weights,
    float* output,
    int batch, int channels, int height, int width,
    int hidden_dim, int num_heads, int num_layers,
    int patch_size
) {
    int out_h = height / patch_size;
    int out_w = width / patch_size;
    int num_patches = out_h * out_w;
    
    // Buffer para hidden states
    float* hidden = (float*)malloc(batch * num_patches * hidden_dim * sizeof(float));
    
    // 1. Patch Embedding
    patch_embedding(
        pixel_values, patch_embed_weight, hidden,
        batch, channels, height, width, patch_size, hidden_dim
    );
    
    // 2. Addsr position embeddings
    for (int b = 0; b < batch; b++) {
        for (int p = 0; p < num_patches; p++) {
            for (int d = 0; d < hidden_dim; d++) {
                int idx = (b * num_patches + p) * hidden_dim + d;
                hidden[idx] += pos_embed[p * hidden_dim + d];
            }
        }
    }
    
    // 3. Transformer blocks
    int weights_per_layer = hidden_dim * hidden_dim * 4 + hidden_dim * (hidden_dim * 4) * 2 + hidden_dim * 2;
    
    for (int layer = 0; layer < num_layers; layer++) {
        const float* layer_weights = transformer_weights + layer * weights_per_layer;
        
        vision_transformer_block(
            hidden,
            layer_weights,                          // q_weight
            layer_weights + hidden_dim * hidden_dim, // k_weight
            layer_weights + 2 * hidden_dim * hidden_dim, // v_weight
            layer_weights + 3 * hidden_dim * hidden_dim, // out_weight
            layer_weights + 4 * hidden_dim * hidden_dim, // mlp_fc1_weight
            layer_weights + 4 * hidden_dim * hidden_dim + hidden_dim * (hidden_dim * 4), // mlp_fc2_weight
            layer_weights + 4 * hidden_dim * hidden_dim + hidden_dim * (hidden_dim * 4) * 2, // ln1_weight
            layer_weights + 4 * hidden_dim * hidden_dim + hidden_dim * (hidden_dim * 4) * 2 + hidden_dim, // ln2_weight
            batch, num_patches, hidden_dim, num_heads
        );
    }
    
    // Copiar output
    memcpy(output, hidden, batch * num_patches * hidden_dim * sizeof(float));
    
    free(hidden);
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_vision_encoder_version() {
    return "1.0.0";
}
