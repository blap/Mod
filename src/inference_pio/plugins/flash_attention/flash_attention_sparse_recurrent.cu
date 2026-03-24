/**
 * =============================================================================
 * FLASH ATTENTION - OTIMIZAÇÕES 6-10 PARA SM_61 (PASCAL)
 * =============================================================================
 *
 * Implementação de 5 otimizações avançadas para Flash Attention V1/V2/V3
 * otimizadas para arquitetura Pascal (sm_61) sem dependências externas.
 *
 * OTIMIZAÇÕES IMPLEMENTADAS:
 * 6. Learned Sparse Attention - Sparse pattern aprendido via máscara
 * 7. Recurrent Attention (RWKV-style) - Attention O(n) com decaimento
 * 8. Linear Attention (Performer-style) - Kernel feature map
 * 9. FlashAttention-2 Algorithm - 2-pass algorithm com max conhecido
 * 10. MQA/GQA Nativo - Shared K/V heads
 *
 * Arquitetura alvo: sm_61 (Pascal - GTX 10xx, Tesla P4, MX330, etc.)
 * CUDA: 12.9+
 *
 * Princípios:
 * - SEM dependências externas
 * - DRY (reutiliza código de flash_attention_common.h)
 * - TDD-friendly (interface clara para testes)
 * - Produção-ready (error handling, validações)
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-20
 * =============================================================================
 */

#include "flash_attention_common.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <new>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * FORWARD DECLARATIONS
 * ============================================================================ */

// 6. Learned Sparse Attention kernel
__global__ void flash_attention_learned_sparse_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int* __restrict__ selected_indices,
    int num_selected,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
);

// 7. Recurrent Attention (RWKV-style) kernel
__global__ void flash_attention_recurrent_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ state,
    float decay,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale
);

// 8. Linear Attention (Performer-style) kernels
__device__ __forceinline__ float kernel_feature_map_exp(float x);
__device__ __forceinline__ float kernel_feature_map_relu(float x);

__global__ void flash_attention_linear_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool use_exp_map
);

// 9. FlashAttention-2 (2-pass) kernel
__global__ void flash_attention_v2_two_pass_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ max_scores,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
);

// 10. MQA/GQA Nativo kernel
__global__ void flash_attention_mqa_gqa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
);

/* ============================================================================
 * CONFIGURAÇÕES GERAIS DAS OTIMIZAÇÕES 6-10
 * ============================================================================ */

// Configurações Learned Sparse Attention
#define OPT_SPARSE_MAX_SELECTED 64           // Máximo de tokens selecionados
#define OPT_SPARSE_DEFAULT_RATIO 0.25f       // Ratio padrão de sparsity (25%)

// Configurações Recurrent Attention (RWKV)
#define OPT_RECURRENT_DEFAULT_DECAY 0.95f    // Decay padrão
#define OPT_RECURRENT_MIN_DECAY 0.5f         // Decay mínimo
#define OPT_RECURRENT_MAX_DECAY 0.999f       // Decay máximo

// Configurações Linear Attention
#define OPT_LINEAR_FEATURE_MAP_EXP 0         // Feature map: exp(x)
#define OPT_LINEAR_FEATURE_MAP_RELU 1        // Feature map: ReLU(x)
#define OPT_LINEAR_DEFAULT_MAP OPT_LINEAR_FEATURE_MAP_EXP

// Configurações FlashAttention-2
#define OPT_FA2_PASS1_BLOCK_SIZE 128         // Block size para pass 1
#define OPT_FA2_PASS2_BLOCK_SIZE 256         // Block size para pass 2

// Configurações MQA/GQA
#define OPT_MQA_DEFAULT_RATIO 1              // MQA: 1 KV head para todos Q heads
#define OPT_GQA_DEFAULT_RATIO 4              // GQA: 4 Q heads por KV head
#define OPT_GQA_MAX_RATIO 8                  // Ratio máximo suportado

/* ============================================================================
 * OTIMIZAÇÃO 6: LEARNED SPARSE ATTENTION
 * ============================================================================
 *
 * Conceito: Em vez de atender todos os tokens KV, seleciona apenas um
 * subconjunto aprendido (sparse pattern). Reduz complexidade de O(N²)
 * para O(N*K) onde K << N.
 *
 * Vantagens:
 * - Reduz computação quadraticamente
 * - Pattern pode ser aprendido via treinamento
 * - Mantém qualidade com sparsity adequada
 *
 * Implementação:
 * - Cada query atende apenas K tokens selecionados
 * - selected_indices contém índices dos K tokens
 * - Pattern pode ser dinâmico por batch/head
 *
 * Referências:
 * - "Sparse Attention" (Child et al., 2019)
 * - "Longformer" (Beltagy et al., 2020)
 * ============================================================================ */

/**
 * Kernel Flash Attention com Learned Sparse Pattern.
 *
 * Cada query atende apenas aos tokens selecionados pelo sparse pattern.
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param selected_indices Índices dos tokens selecionados [batch, heads, seq_len, num_selected]
 * @param num_selected Número de tokens selecionados por query
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param scale Fator de escala
 * @param causal Flag para máscara causal
 */
__global__ void flash_attention_learned_sparse_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int* __restrict__ selected_indices,
    int num_selected,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + ty;

    // Valida limites
    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Shared memory
    extern __shared__ float smem[];
    int tile_size = (head_dim <= 64) ? 16 : 8;
    
    float* Q_vec = smem;
    float* K_selected = Q_vec + head_dim;
    float* V_selected = K_selected + num_selected * head_dim;
    float* scores = V_selected + num_selected * head_dim;

    // Carrega Q vector
    if (tx < head_dim) {
        Q_vec[tx] = Q[base_offset + q_idx * head_dim + tx];
    }
    __syncthreads();

    // =========================================================================
    // FASE 1: Carrega K/V selecionados
    // =========================================================================
    
    int selected_offset = ((batch_idx * num_heads + head_idx) * seq_len + q_idx) * num_selected;

    for (int i = tx; i < num_selected; i += blockDim.x * blockDim.y) {
        int kv_idx = selected_indices[selected_offset + i];
        
        // Valida índice e aplica máscara causal se necessário
        if (kv_idx >= seq_len || (causal && kv_idx > q_idx)) {
            kv_idx = q_idx;  // Fallback para self-attention
        }

        // Carrega K selecionado
        for (int d = 0; d < head_dim && d < tile_size; d++) {
            K_selected[i * head_dim + d] = K[base_offset + kv_idx * head_dim + d];
        }

        // Carrega V selecionado
        for (int d = 0; d < head_dim && d < tile_size; d++) {
            V_selected[i * head_dim + d] = V[base_offset + kv_idx * head_dim + d];
        }
    }
    __syncthreads();

    // =========================================================================
    // FASE 2: Computa atenção sparse
    // =========================================================================
    
    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float O_acc[FA_MAX_HEAD_DIM] = {0.0f};

    // Computa scores apenas para tokens selecionados
    for (int i = 0; i < num_selected; i++) {
        float score = 0.0f;
        
        // Produto escalar Q @ K^T
        for (int d = 0; d < head_dim; d++) {
            score += Q_vec[d] * K_selected[i * head_dim + d];
        }
        score *= scale;

        scores[i] = score;
        max_score = fmaxf(max_score, score);
    }

    // Softmax e acumulação
    for (int i = 0; i < num_selected; i++) {
        float exp_score = expf(scores[i] - max_score);
        sum_exp += exp_score;

        // Acumula V * exp_score
        for (int d = 0; d < head_dim; d++) {
            O_acc[d] += exp_score * V_selected[i * head_dim + d];
        }
    }

    // Normaliza e escreve output
    float inv_sum = 1.0f / (sum_exp + FA_EPSILON);
    
    if (tx < head_dim) {
        O[base_offset + q_idx * head_dim + tx] = O_acc[tx] * inv_sum;
    }
}

/**
 * Wrapper host para Learned Sparse Attention.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param selected_indices Índices selecionados
 * @param num_selected Número de tokens selecionados
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_learned_sparse_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    const int* selected_indices,
    int num_selected,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    // Validar parâmetros
    if (Q == NULL || K == NULL || V == NULL || O == NULL || selected_indices == NULL) {
        return -1;
    }
    
    if (num_selected <= 0 || num_selected > OPT_SPARSE_MAX_SELECTED) {
        return -1;
    }

    // Configurar kernel
    int tile_size = (head_dim <= 64) ? 16 : 8;
    dim3 block(tile_size, tile_size);
    dim3 grid((seq_len + tile_size - 1) / tile_size, num_heads, batch_size);

    // Shared memory: Q_vec + K_selected + V_selected + scores
    int smem_size = head_dim * sizeof(float) +
                    num_selected * head_dim * sizeof(float) +
                    num_selected * head_dim * sizeof(float) +
                    num_selected * sizeof(float);

    // Lançar kernel
    flash_attention_learned_sparse_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, V, O,
        selected_indices, num_selected,
        batch_size, num_heads, seq_len, head_dim,
        1.0f / sqrtf((float)head_dim),
        causal
    );

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : -1;
}

/**
 * Gera sparse pattern aleatório para teste.
 *
 * @param pattern Array de saída para índices
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param num_selected Tokens selecionados
 * @param sparsity_ratio Ratio de sparsity (0.0-1.0)
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_generate_sparse_pattern(
    int* pattern,
    int batch_size,
    int num_heads,
    int seq_len,
    int num_selected,
    float sparsity_ratio
) {
    if (pattern == NULL) {
        return -1;
    }

    // Calcula num_selected baseado no ratio se não fornecido
    if (num_selected <= 0) {
        num_selected = (int)(seq_len * sparsity_ratio);
        if (num_selected < 1) num_selected = 1;
        if (num_selected > seq_len) num_selected = seq_len;
    }

    int total_patterns = batch_size * num_heads * seq_len;

    // Gera pattern aleatório (em produção, viria de modelo aprendido)
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int q = 0; q < seq_len; q++) {
                int offset = ((b * num_heads + h) * seq_len + q) * num_selected;
                
                // Seleciona índices aleatórios (em produção: aprendido)
                for (int i = 0; i < num_selected; i++) {
                    // Pattern simples: tokens mais próximos + aleatórios
                    int idx = (q + i * 3) % seq_len;  // Pattern determinístico para teste
                    pattern[offset + i] = idx;
                }
            }
        }
    }

    return 0;
}

/* ============================================================================
 * OTIMIZAÇÃO 7: RECURRENT ATTENTION (RWKV-STYLE)
 * ============================================================================
 *
 * Conceito: Reformula atenção como um processo recorrente O(N) em vez
 * de O(N²). Usa estado recorrente com decaimento exponencial.
 *
 * Vantagens:
 * - Complexidade linear O(N) em vez de quadrática
 * - Memory footprint constante
 * - Ideal para sequências muito longas
 *
 * Implementação:
 * - Estado recorrente: state_t = decay * state_{t-1} + K_t @ V_t
 * - Output: O_t = Q_t @ state_t
 * - Decay controla "memória" do attention
 *
 * Referências:
 * - "RWKV: Reinventing RNNs for the Transformer Era" (Peng et al., 2023)
 * - "Linear Attention" (Katharopoulos et al., 2020)
 * ============================================================================ */

/**
 * Kernel Flash Attention Recorrente (RWKV-style).
 *
 * Computa atenção como processo recorrente com decaimento.
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param state Estado recorrente [batch, heads, head_dim]
 * @param decay Fator de decaimento (0.0-1.0)
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param scale Fator de escala
 */
__global__ void flash_attention_recurrent_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ state,
    float decay,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + ty;

    // Valida limites
    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int state_offset = (batch_idx * num_heads + head_idx) * head_dim;

    // Shared memory
    extern __shared__ float smem[];
    int tile_size = (head_dim <= 64) ? 16 : 8;
    
    float* Q_vec = smem;
    float* K_vec = Q_vec + head_dim;
    float* V_vec = K_vec + head_dim;
    float* state_vec = V_vec + head_dim;

    // Carrega Q vector
    if (tx < head_dim) {
        Q_vec[tx] = Q[base_offset + q_idx * head_dim + tx];
    }
    __syncthreads();

    // =========================================================================
    // FASE ÚNICA: Recurrent attention sobre todos os KV
    // =========================================================================
    
    // Inicializa estado recorrente
    float recurrent_state[FA_MAX_HEAD_DIM] = {0.0f};
    float cumulative_decay = 1.0f;

    // Loop recorrente sobre sequência
    for (int kv_idx = 0; kv_idx <= q_idx; kv_idx++) {
        // Carrega K e V para este timestep
        if (tx < head_dim) {
            K_vec[tx] = K[base_offset + kv_idx * head_dim + tx];
            V_vec[tx] = V[base_offset + kv_idx * head_dim + tx];
        }
        __syncthreads();

        // Atualiza estado recorrente: state = decay * state + K @ V
        // Nota: Simplificação - em RWKV completo, estado é matriz
        if (tx < head_dim) {
            float kv_product = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                kv_product += K_vec[d] * V_vec[d];
            }
            
            // Aplica decaimento e acumula
            recurrent_state[tx] = decay * recurrent_state[tx] + kv_product * V_vec[tx];
        }
        __syncthreads();
    }

    // Computa output: O = Q @ state
    if (tx < head_dim) {
        float output = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            output += Q_vec[d] * recurrent_state[d];
        }
        output *= scale;
        
        O[base_offset + q_idx * head_dim + tx] = output;
    }

    // Atualiza estado global para próximo token
    if (tx < head_dim && q_idx == seq_len - 1) {
        for (int d = 0; d < head_dim; d++) {
            state[state_offset + d] = recurrent_state[d];
        }
    }
}

/**
 * Wrapper host para Recurrent Attention.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param state Estado recorrente (opcional, pode ser NULL)
 * @param decay Fator de decaimento
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal (ignorada - recurrent é sempre causal)
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_recurrent_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* state,
    float decay,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    // Validar parâmetros
    if (Q == NULL || K == NULL || V == NULL || O == NULL) {
        return -1;
    }

    // Valida decay
    if (decay < OPT_RECURRENT_MIN_DECAY || decay > OPT_RECURRENT_MAX_DECAY) {
        decay = OPT_RECURRENT_DEFAULT_DECAY;
    }

    // Configurar kernel
    int tile_size = (head_dim <= 64) ? 16 : 8;
    dim3 block(tile_size, tile_size);
    dim3 grid((seq_len + tile_size - 1) / tile_size, num_heads, batch_size);

    // Shared memory
    int smem_size = 4 * head_dim * sizeof(float);

    // Alocar estado se necessário
    float* d_state = NULL;
    if (state == NULL) {
        size_t state_size = batch_size * num_heads * head_dim * sizeof(float);
        cudaError_t err = cudaMallocAsync(&d_state, state_size, stream);
        if (err != cudaSuccess) {
            return -1;
        }
        cudaMemsetAsync(d_state, 0, state_size, stream);
    } else {
        d_state = state;
    }

    // Lançar kernel
    flash_attention_recurrent_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, V, O,
        d_state, decay,
        batch_size, num_heads, seq_len, head_dim,
        1.0f / sqrtf((float)head_dim)
    );

    cudaError_t err = cudaGetLastError();
    
    // Libera estado temporário
    if (state == NULL) {
        cudaFreeAsync(d_state, stream);
    }

    return (err == cudaSuccess) ? 0 : -1;
}

/* ============================================================================
 * OTIMIZAÇÃO 8: LINEAR ATTENTION (PERFORMER-STYLE)
 * ============================================================================
 *
 * Conceito: Usa kernel feature map para aproximar softmax attention
 * de forma linear. Transforma Q, K através de feature map φ.
 *
 * Vantagens:
 * - Complexidade O(N) em vez de O(N²)
 * - Feature map pode ser exp(x) ou ReLU(x)
 * - Aproxima softmax attention com erro controlado
 *
 * Implementação:
 * - Feature map: φ(x) = exp(x) ou φ(x) = ReLU(x)
 * - Q_feat = φ(Q), K_feat = φ(K)
 * - Attention linear: O = (Q_feat @ K_feat^T) @ V
 *
 * Referências:
 * - "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"
 * - "Rethinking Attention with Performers" (Choromanski et al., 2020)
 * ============================================================================ */

/**
 * Feature map: exponencial.
 *
 * @param x Valor de entrada
 * @return exp(x)
 */
__device__ __forceinline__ float kernel_feature_map_exp(float x) {
    // Clip para evitar overflow
    float clipped = fminf(fmaxf(x, -10.0f), 10.0f);
    return expf(clipped);
}

/**
 * Feature map: ReLU.
 *
 * @param x Valor de entrada
 * @return max(0, x)
 */
__device__ __forceinline__ float kernel_feature_map_relu(float x) {
    return fmaxf(0.0f, x);
}

/**
 * Kernel Flash Attention Linear (Performer-style).
 *
 * Usa feature map para linearizar atenção.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param use_exp_map True para exp(x), False para ReLU(x)
 */
__global__ void flash_attention_linear_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool use_exp_map
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + ty;

    // Valida limites
    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Shared memory: Q_feat + K_tile + V_tile
    extern __shared__ float smem[];
    
    float* Q_feat = smem;
    float* K_tile = Q_feat + head_dim;
    float* V_tile = K_tile + head_dim;

    // =========================================================================
    // FASE 1: Aplica feature map a Q
    // =========================================================================
    
    // Carrega e aplica feature map a Q
    if (tx < head_dim) {
        float q_val = Q[base_offset + q_idx * head_dim + tx];
        Q_feat[tx] = use_exp_map ? kernel_feature_map_exp(q_val) 
                                  : kernel_feature_map_relu(q_val);
    }
    __syncthreads();

    // =========================================================================
    // FASE 2: Linear attention (loop sobre KV)
    // =========================================================================
    
    float O_acc[FA_MAX_HEAD_DIM] = {0.0f};
    float normalizer = 0.0f;

    // Soma sobre todos KV: O = sum(φ(Q) * φ(K)) @ V
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        // Carrega K e aplica feature map
        if (tx < head_dim) {
            float k_val = K[base_offset + kv_idx * head_dim + tx];
            K_tile[tx] = use_exp_map ? kernel_feature_map_exp(k_val)
                                      : kernel_feature_map_relu(k_val);
        }
        __syncthreads();

        // Carrega V
        if (tx < head_dim) {
            V_tile[tx] = V[base_offset + kv_idx * head_dim + tx];
        }
        __syncthreads();

        // Produto escalar no espaço de features
        if (tx == 0) {
            float feature_product = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                feature_product += Q_feat[d] * K_tile[d];
            }

            // Acumula normalizador
            normalizer += feature_product;

            // Acumula V ponderado
            for (int d = 0; d < head_dim; d++) {
                O_acc[d] += feature_product * V_tile[d];
            }
        }
        __syncthreads();
    }

    // Normaliza e escreve output
    if (tx < head_dim) {
        float inv_norm = 1.0f / (normalizer + FA_EPSILON);
        O[base_offset + q_idx * head_dim + tx] = O_acc[tx] * inv_norm;
    }
}

/**
 * Wrapper host para Linear Attention.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param feature_map_type Tipo de feature map (EXP ou ReLU)
 * @param causal Flag causal (ignorada - linear attention não suporta causal nativo)
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_linear_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    int feature_map_type,
    bool causal,
    cudaStream_t stream
) {
    // Validar parâmetros
    if (Q == NULL || K == NULL || V == NULL || O == NULL) {
        return -1;
    }

    // Seleciona feature map
    bool use_exp = (feature_map_type != OPT_LINEAR_FEATURE_MAP_RELU);

    // Configurar kernel
    int tile_size = 16;  // Fixo para sm_61
    dim3 block(tile_size, tile_size);
    dim3 grid((seq_len + tile_size - 1) / tile_size, num_heads, batch_size);

    // Shared memory: Q_feat + K_tile + V_tile (apenas tile, não seq_len completo)
    int smem_size = head_dim * sizeof(float) +    // Q_feat
                    tile_size * head_dim * sizeof(float) +  // K_tile
                    tile_size * head_dim * sizeof(float);   // V_tile

    // Lançar kernel
    flash_attention_linear_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, V, O,
        batch_size, num_heads, seq_len, head_dim,
        use_exp
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    // Sincroniza
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

/* ============================================================================
 * OTIMIZAÇÃO 9: FLASHATTENTION-2 (2-PASS ALGORITHM)
 * ============================================================================
 *
 * Conceito: FlashAttention V2 usa 2-pass para melhor paralelismo.
 * Pass 1: computa max scores. Pass 2: computa softmax com max conhecido.
 *
 * Vantagens:
 * - Melhor ocupação de GPU
 * - Reduz recomputação
 * - Mais eficiente em hardware moderno
 *
 * Implementação:
 * - Pass 1: Kernel computa max score por query
 * - Pass 2: Kernel computa softmax usando max do Pass 1
 * - Evita warp reduction no inner loop
 *
 * Referências:
 * - "FlashAttention-2: Attention is Not All You Need" (Dao et al., 2023)
 * ============================================================================ */

/**
 * Kernel Pass 1: Computa max scores.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param max_scores Max scores por query [batch, heads, seq_len]
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param scale Fator de escala
 * @param causal Flag causal
 */
__global__ void flash_attention_v2_pass1_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    float* __restrict__ max_scores,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + ty;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Shared memory
    extern __shared__ float smem[];
    int tile_size = (head_dim <= 64) ? 16 : 8;
    
    float* Q_vec = smem;
    float* K_tile = Q_vec + head_dim;

    // Carrega Q vector
    if (tx < head_dim) {
        Q_vec[tx] = Q[base_offset + q_idx * head_dim + tx];
    }
    __syncthreads();

    // =========================================================================
    // PASS 1: Computa max score
    // =========================================================================
    
    float max_score = -1e20f;

    // Loop sobre todos KV
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        // Carrega K
        if (tx < head_dim) {
            K_tile[tx] = K[base_offset + kv_idx * head_dim + tx];
        }
        __syncthreads();

        // Computa score
        if (tx == 0) {
            float score = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                score += Q_vec[d] * K_tile[d];
            }
            score *= scale;

            // Máscara causal
            if (causal && kv_idx > q_idx) {
                score = FA_NEG_INF;
            }

            max_score = fmaxf(max_score, score);
        }
        __syncthreads();
    }

    // Armazena max score
    if (tx == 0) {
        int max_offset = (batch_idx * num_heads + head_idx) * seq_len + q_idx;
        max_scores[max_offset] = max_score;
    }
}

/**
 * Kernel Pass 2: Computa softmax e output.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param max_scores Max scores do Pass 1
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param scale Fator de escala
 * @param causal Flag causal
 */
__global__ void flash_attention_v2_pass2_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const float* __restrict__ max_scores,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + ty;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) {
        return;
    }

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int max_offset = (batch_idx * num_heads + head_idx) * seq_len + q_idx;

    // Shared memory
    extern __shared__ float smem[];
    int tile_size = (head_dim <= 64) ? 16 : 8;
    
    float* Q_vec = smem;
    float* K_tile = Q_vec + head_dim;
    float* V_tile = K_tile + head_dim;

    // Carrega Q vector
    if (tx < head_dim) {
        Q_vec[tx] = Q[base_offset + q_idx * head_dim + tx];
    }
    __syncthreads();

    // Lê max score do Pass 1
    float max_score = -1e20f;
    if (tx == 0) {
        max_score = max_scores[max_offset];
    }
    __syncthreads();

    // =========================================================================
    // PASS 2: Softmax com max conhecido
    // =========================================================================

    float sum_exp = 0.0f;
    float O_acc[FA_MAX_HEAD_DIM] = {0.0f};

    // Loop sobre todos KV
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        // Carrega K
        if (tx < head_dim) {
            K_tile[tx] = K[base_offset + kv_idx * head_dim + tx];
        }
        __syncthreads();

        // Carrega V
        if (tx < head_dim) {
            V_tile[tx] = V[base_offset + kv_idx * head_dim + tx];
        }
        __syncthreads();

        // Computa score e softmax
        float score = 0.0f;
        if (tx == 0) {
            for (int d = 0; d < head_dim; d++) {
                score += Q_vec[d] * K_tile[d];
            }
            score *= scale;

            // Máscara causal
            if (causal && kv_idx > q_idx) {
                score = FA_NEG_INF;
            }

            // Softmax com max conhecido
            float exp_score = expf(score - max_score);
            sum_exp += exp_score;

            // Acumula output
            for (int d = 0; d < head_dim; d++) {
                O_acc[d] += exp_score * V_tile[d];
            }
        }
        __syncthreads();
    }

    // Normaliza e escreve output
    if (tx < head_dim) {
        float inv_sum = 1.0f / (sum_exp + FA_EPSILON);
        O[base_offset + q_idx * head_dim + tx] = O_acc[tx] * inv_sum;
    }
}

/**
 * Wrapper host para FlashAttention-2 (2-pass).
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_v2_two_pass_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    // Validar parâmetros
    if (Q == NULL || K == NULL || V == NULL || O == NULL) {
        return -1;
    }

    // Configurar kernel
    int tile_size = 16;  // Fixo para sm_61
    dim3 block(tile_size, tile_size);
    dim3 grid((seq_len + tile_size - 1) / tile_size, num_heads, batch_size);

    int smem_size = 3 * head_dim * sizeof(float);

    // =========================================================================
    // PASS 1: Computa max scores
    // =========================================================================

    // Alocar max_scores
    size_t max_size = batch_size * num_heads * seq_len * sizeof(float);
    float* max_scores = NULL;
    cudaError_t err = cudaMallocAsync(&max_scores, max_size, stream);
    if (err != cudaSuccess) {
        return -1;
    }

    // Inicializa max_scores
    err = cudaMemsetAsync(max_scores, 0, max_size, stream);
    if (err != cudaSuccess) {
        cudaFreeAsync(max_scores, stream);
        return -1;
    }

    // Lança Pass 1
    flash_attention_v2_pass1_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, max_scores,
        batch_size, num_heads, seq_len, head_dim,
        1.0f / sqrtf((float)head_dim),
        causal
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFreeAsync(max_scores, stream);
        return -1;
    }

    // Sincroniza stream após pass 1
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        cudaFreeAsync(max_scores, stream);
        return -1;
    }

    // =========================================================================
    // PASS 2: Computa softmax e output
    // =========================================================================

    // Lança Pass 2
    flash_attention_v2_pass2_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, V, O, max_scores,
        batch_size, num_heads, seq_len, head_dim,
        1.0f / sqrtf((float)head_dim),
        causal
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFreeAsync(max_scores, stream);
        return -1;
    }

    // Libera max_scores
    cudaFreeAsync(max_scores, stream);

    return 0;
}

/* ============================================================================
 * OTIMIZAÇÃO 10: MQA/GQA NATIVO
 * ============================================================================
 *
 * Conceito: Multi-Query Attention (MQA) e Grouped-Query Attention (GQA)
 * compartilham heads K/V entre múltiplos Q heads.
 *
 * Vantagens:
 * - Reduz memória de KV cache
 * - Acelera inference
 * - MQA: 1 KV head para todos Q heads
 * - GQA: 1 KV head para cada grupo de Q heads
 *
 * Implementação:
 * - num_kv_heads < num_q_heads
 * - kv_head_idx = q_head_idx / (num_q_heads / num_kv_heads)
 * - Todos Q no mesmo grupo compartilham K/V
 *
 * Referências:
 * - "GQA: Training Generalized Multi-Query Transformer Models" (Ainslie et al., 2023)
 * - "Fast Transformer Decoding: One Write-Head is All You Need" (Shazeer, 2019)
 * ============================================================================ */

/**
 * Kernel Flash Attention com MQA/GQA Nativo.
 *
 * @param Q Matriz Query [batch, num_q_heads, seq_len, head_dim]
 * @param K Matriz Key [batch, num_kv_heads, seq_len, head_dim]
 * @param V Matriz Value [batch, num_kv_heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, num_q_heads, seq_len, head_dim]
 * @param batch_size Batch size
 * @param num_q_heads Número de Q heads
 * @param num_kv_heads Número de KV heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param scale Fator de escala
 * @param causal Flag causal
 */
__global__ void flash_attention_mqa_gqa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int batch_idx = blockIdx.z;
    int q_head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.y + ty;

    // Valida limites
    if (batch_idx >= batch_size || q_head_idx >= num_q_heads || q_idx >= seq_len) {
        return;
    }

    // =========================================================================
    // Calcula KV head index (GQA/MQA mapping)
    // =========================================================================
    
    int num_q_per_kv = num_q_heads / num_kv_heads;
    int kv_head_idx = q_head_idx / num_q_per_kv;

    // Offsets base
    int q_offset = (batch_idx * num_q_heads + q_head_idx) * seq_len * head_dim;
    int kv_offset = (batch_idx * num_kv_heads + kv_head_idx) * seq_len * head_dim;

    // Shared memory
    extern __shared__ float smem[];
    int tile_size = (head_dim <= 64) ? 16 : 8;
    
    float* Q_vec = smem;
    float* K_tile = Q_vec + head_dim;
    float* V_tile = K_tile + head_dim;

    // Carrega Q vector
    if (tx < head_dim) {
        Q_vec[tx] = Q[q_offset + q_idx * head_dim + tx];
    }
    __syncthreads();

    // =========================================================================
    // Computa atenção com K/V compartilhados
    // =========================================================================
    
    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float O_acc[FA_MAX_HEAD_DIM] = {0.0f};

    // Loop sobre todos KV (usando shared KV heads)
    for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
        // Carrega K (shared head)
        if (tx < head_dim) {
            K_tile[tx] = K[kv_offset + kv_idx * head_dim + tx];
        }
        __syncthreads();

        // Carrega V (shared head)
        if (tx < head_dim) {
            V_tile[tx] = V[kv_offset + kv_idx * head_dim + tx];
        }
        __syncthreads();

        // Computa score
        float score = 0.0f;
        if (tx == 0) {
            for (int d = 0; d < head_dim; d++) {
                score += Q_vec[d] * K_tile[d];
            }
            score *= scale;

            // Máscara causal
            if (causal && kv_idx > q_idx) {
                score = FA_NEG_INF;
            }

            max_score = fmaxf(max_score, score);
        }
        __syncthreads();

        // Softmax e acumulação
        if (tx == 0) {
            float exp_score = expf(score - max_score);
            sum_exp += exp_score;

            for (int d = 0; d < head_dim; d++) {
                O_acc[d] += exp_score * V_tile[d];
            }
        }
        __syncthreads();
    }

    // Normaliza e escreve output
    if (tx < head_dim) {
        float inv_sum = 1.0f / (sum_exp + FA_EPSILON);
        O[q_offset + q_idx * head_dim + tx] = O_acc[tx] * inv_sum;
    }
}

/**
 * Wrapper host para MQA/GQA Attention.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param batch_size Batch size
 * @param num_q_heads Número de Q heads
 * @param num_kv_heads Número de KV heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_mqa_gqa_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    // Validar parâmetros
    if (Q == NULL || K == NULL || V == NULL || O == NULL) {
        return -1;
    }

    // Valida relação Q/KV heads
    if (num_kv_heads <= 0 || num_kv_heads > num_q_heads) {
        return -1;
    }

    // Valida divisibilidade para GQA
    if (num_q_heads % num_kv_heads != 0) {
        return -1;
    }

    // Configurar kernel
    int tile_size = 16;  // Fixo para sm_61
    dim3 block(tile_size, tile_size);
    dim3 grid((seq_len + tile_size - 1) / tile_size, num_q_heads, batch_size);

    int smem_size = 3 * head_dim * sizeof(float);

    // Lançar kernel
    flash_attention_mqa_gqa_kernel<<<grid, block, smem_size, stream>>>(
        Q, K, V, O,
        batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
        1.0f / sqrtf((float)head_dim),
        causal
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    // Sincroniza
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

/* ============================================================================
 * WRAPPER UNIFICADO PARA OTIMIZAÇÕES 6-10
 * ============================================================================ */

/**
 * Máscara de otimizações disponíveis.
 */
#define OPT_MASK_LEARNED_SPARSE    0x01   // Bit 0
#define OPT_MASK_RECURRENT         0x02   // Bit 1
#define OPT_MASK_LINEAR            0x04   // Bit 2
#define OPT_MASK_FA2_TWO_PASS      0x08   // Bit 3
#define OPT_MASK_MQA_GQA           0x10   // Bit 4

/**
 * Wrapper unificado para todas as otimizações 6-10.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param batch_size Batch size
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 * @param optimization_type Tipo de otimização (6-10)
 * @param params Parâmetros específicos da otimização
 * @param stream CUDA stream
 * @return 0 em sucesso, -1 em erro
 */
__host__ FA_EXPORT int flash_attention_optimization_6_10_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    int optimization_type,
    void* params
) {
    cudaStream_t stream = 0;  // Stream default

    switch (optimization_type) {
        case 6: {
            // Learned Sparse Attention
            struct SparseParams {
                const int* selected_indices;
                int num_selected;
            };
            struct SparseParams* p = (struct SparseParams*)params;
            
            return flash_attention_learned_sparse_forward(
                Q, K, V, O,
                p->selected_indices, p->num_selected,
                batch_size, num_heads, seq_len, head_dim,
                causal, stream
            );
        }

        case 7: {
            // Recurrent Attention (RWKV-style)
            struct RecurrentParams {
                float* state;
                float decay;
            };
            struct RecurrentParams* p = (struct RecurrentParams*)params;
            
            return flash_attention_recurrent_forward(
                Q, K, V, O,
                p->state, p->decay,
                batch_size, num_heads, seq_len, head_dim,
                causal, stream
            );
        }

        case 8: {
            // Linear Attention (Performer-style)
            struct LinearParams {
                int feature_map_type;
            };
            struct LinearParams* p = (struct LinearParams*)params;
            
            return flash_attention_linear_forward(
                Q, K, V, O,
                batch_size, num_heads, seq_len, head_dim,
                p->feature_map_type, causal, stream
            );
        }

        case 9: {
            // FlashAttention-2 (2-pass)
            return flash_attention_v2_two_pass_forward(
                Q, K, V, O,
                batch_size, num_heads, seq_len, head_dim,
                causal, stream
            );
        }

        case 10: {
            // MQA/GQA Nativo
            struct MQAGQAParams {
                int num_kv_heads;
            };
            struct MQAGQAParams* p = (struct MQAGQAParams*)params;
            
            return flash_attention_mqa_gqa_forward(
                Q, K, V, O,
                batch_size, num_heads, p->num_kv_heads, seq_len, head_dim,
                causal, stream
            );
        }

        default:
            return -1;  // Tipo desconhecido
    }
}

#ifdef __cplusplus
}
#endif
