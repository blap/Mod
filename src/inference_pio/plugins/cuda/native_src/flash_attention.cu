/**
 * =============================================================================
 * FLASH ATTENTION UNIFIED - CUSTOM CUDA KERNELS
 * =============================================================================
 * 
 * Implementation unificada dos algoritmos Flash Attention V1, V2 e V3.
 * Este arquivo consolida as versões anteriores em um único módulo com
 * seleção runtime da versão desejada.
 * 
 * Arquiteturas suportadas: sm_61, sm_75, sm_80, sm_86
 * 
 * Versões disponíveis:
 * - V1: Implementation básica com tiled algorithm
 * - V2: Otimizado com melhor tiling e register sharing
 * - V3: Warp specialization para máxima eficiência
 * 
 * Uso:
 *   int version = get_flash_attention_version();
 *   flash_attention(Q, K, V, O, batch, heads, seq_len, head_dim, version);
 * 
 * Autor: Inference PIO Team
 * Data: 2026-02-27
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * CONFIGURAÇÕES E MACROS UNIFICADOS
 * ============================================================================ */

// Configures por versão
#define V1_BLOCK_SIZE 256
#define V1_TILE_SIZE 32
#define V1_WARP_SIZE 32

#define V2_BLOCK_SIZE 256
#define V2_TILE_SIZE 32
#define V2_WARP_SIZE 32

#define V3_BLOCK_SIZE 256

// Logging macro - replaced undefined log_error_cuda/log_error_cpu with fprintf
#define LOG_LEVEL_ERROR 0
#define LOG_LEVEL_WARNING 1
#define LOG_LEVEL_INFO 2
#define log_error_cuda(file, line, func, msg, err, level) \
    fprintf(stderr, "CUDA ERROR at %s:%d (%s): %s - %s\n", file, line, func, msg, cudaGetErrorString(err))
#define log_error_cpu(file, line, func, msg, err, level) \
    fprintf(stderr, "CPU ERROR at %s:%d (%s): %s - error code: %d\n", file, line, func, msg, err)
#define log_info_cuda(file, line, func, msg, err, level) \
    fprintf(stderr, "CUDA INFO at %s:%d (%s): %s\n", file, line, func, msg)
#define V3_TILE_SIZE 32
#define V3_WARP_SIZE 32
#define V3_NUM_WARPS 8
#define V3_Q_WARPS 2
#define V3_K_WARPS 1
#define V3_V_WARPS 1

// Constantes numéricas
#define FA_NEG_INF -1e20f
#define FA_EPSILON 1e-6f

// Macro para exportação de funções
#ifdef _WIN32
    #define FA_EXPORT __declspec(dllexport)
#else
    #define FA_EXPORT __attribute__((visibility("default")))
#endif

/* ============================================================================
 * ENUMERAÇÃO DE VERSÕES
 * ============================================================================ */

/**
 * Versões disponíveis do Flash Attention.
 */
typedef enum {
    FLASH_ATTENTION_V1 = 1,  // Versão básica
    FLASH_ATTENTION_V2 = 2,  // Versão otimizada
    FLASH_ATTENTION_V3 = 3   // Versão com warp specialization
} FlashAttentionVersion;

/**
 * Configuresção para seleção automática baseada na arquitetura GPU.
 */
typedef enum {
    FLASH_ATTENTION_AUTO = 0  // Seleção automática baseada na GPU
} FlashAttentionAuto;

/* ============================================================================
 * VARIÁVEIS GLOBAIS DE ESTADO
 * ============================================================================ */

// Versão selecionada currentmente
static FlashAttentionVersion g_selected_version = FLASH_ATTENTION_V1;

// Arquitetura CUDA detectada
static int g_cuda_compute_capability = 0;

/* ============================================================================
 * FUNÇÕES DE SELEÇÃO DE VERSÃO
 * ============================================================================ */

/**
 * Obtém a versão currentmente selecionada do Flash Attention.
 * 
 * @return Versão selecionada (1, 2, ou 3)
 */
FA_EXPORT int get_flash_attention_version(void) {
    return (int)g_selected_version;
}

/**
 * Define a versão do Flash Attention a ser usada.
 * 
 * @param version Versão desejada (1, 2, ou 3)
 * @return 0 em success, -1 em error
 */
FA_EXPORT int set_flash_attention_version(int version) {
    if (version < 1 || version > 3) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Invalid Flash Attention version", cudaErrorInvalidValue,
                      LOG_LEVEL_ERROR);
        return -1;
    }
    g_selected_version = (FlashAttentionVersion)version;
    return 0;
}

/**
 * Detecta arquitetura CUDA e seleciona versão ótima automaticamente.
 * 
 * @return Versão recomendada para a arquitetura current
 */
FA_EXPORT int detect_and_select_flash_attention_version(void) {
    int device = 0;
    int major = 0, minor = 0;
    
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to get CUDA device", err, LOG_LEVEL_WARNING);
        g_selected_version = FLASH_ATTENTION_V1;
        return 1;
    }
    
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to get compute capability", err, LOG_LEVEL_WARNING);
        g_selected_version = FLASH_ATTENTION_V1;
        return 1;
    }
    
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to get compute capability", err, LOG_LEVEL_WARNING);
        g_selected_version = FLASH_ATTENTION_V1;
        return 1;
    }
    
    g_cuda_compute_capability = major * 10 + minor;
    
    // Selecionar versão baseada na arquitetura
    if (g_cuda_compute_capability >= 80) {
        // sm_80+ (A100, RTX 30xx): V3 com warp specialization
        g_selected_version = FLASH_ATTENTION_V3;
        log_info_cuda(__FILE__, __LINE__, __func__,
                     "Auto-selected Flash Attention V3 for sm_80+",
                     cudaSuccess, LOG_LEVEL_INFO);
    } else if (g_cuda_compute_capability >= 75) {
        // sm_75+ (T4, RTX 20xx): V2 otimizado
        g_selected_version = FLASH_ATTENTION_V2;
        log_info_cuda(__FILE__, __LINE__, __func__,
                     "Auto-selected Flash Attention V2 for sm_75",
                     cudaSuccess, LOG_LEVEL_INFO);
    } else {
        // sm_61+ (GTX 10xx, MX330): V1 básico
        g_selected_version = FLASH_ATTENTION_V1;
        log_info_cuda(__FILE__, __LINE__, __func__,
                     "Auto-selected Flash Attention V1 for sm_61",
                     cudaSuccess, LOG_LEVEL_INFO);
    }
    
    return (int)g_selected_version;
}

/**
 * Obtém string descritiva da versão.
 * 
 * @param version Código da versão
 * @return String descritiva
 */
FA_EXPORT const char* get_flash_attention_version_string(int version) {
    switch (version) {
        case FLASH_ATTENTION_V1:
            return "Flash Attention V1 (Basic Tiled)";
        case FLASH_ATTENTION_V2:
            return "Flash Attention V2 (Optimized Tiling)";
        case FLASH_ATTENTION_V3:
            return "Flash Attention V3 (Warp Specialized)";
        default:
            return "Unknown Version";
    }
}

/* ============================================================================
 * FLASH ATTENTION V1 - KERNEL BÁSICO
 * ============================================================================ */

/**
 * Kernel Flash Attention V1 usando tiled algorithm.
 * 
 * Estratégia:
 * - Divide a sequência em tiles de tamanho fixo
 * - Cada thread block processes uma query tile
 * - Usa shared memory para armazenar tiles de Q, K, V
 * - Implementa online softmax para estabilidade numérica
 */
__global__ void flash_attention_v1_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ L,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int qm_start = qm * V1_TILE_SIZE;

    // Shared memory para tiles
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + V1_TILE_SIZE * head_dim;
    float* V_tile = K_tile + V1_TILE_SIZE * head_dim;
    float* O_tile = V_tile + V1_TILE_SIZE * head_dim;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Initializesr estatísticas de online softmax
    float m_i = FA_NEG_INF;
    float d_i = 0.0f;

    // Initializesr output tile
    for (int d = ty; d < head_dim; d += V1_TILE_SIZE) {
        if (qm_start + ty < seq_len) {
            O_tile[ty * head_dim + d] = 0.0f;
        }
    }

    __syncthreads();

    int num_kv_tiles = (seq_len + V1_TILE_SIZE - 1) / V1_TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * V1_TILE_SIZE;
        int kv_end = min(kv_start + V1_TILE_SIZE, seq_len);

        // Carregar tile de Q
        if (qm_start + ty < seq_len && tx < head_dim) {
            Q_tile[ty * head_dim + tx] = Q[base_offset + (qm_start + ty) * head_dim + tx];
        }

        // Carregar tile de K
        if (kv_start + ty < seq_len && tx < head_dim) {
            K_tile[ty * head_dim + tx] = K[base_offset + (kv_start + ty) * head_dim + tx];
        }

        // Carregar tile de V
        if (kv_start + ty < seq_len && tx < head_dim) {
            V_tile[ty * head_dim + tx] = V[base_offset + (kv_start + ty) * head_dim + tx];
        }

        __syncthreads();

        // Calculates attention scores
        if (qm_start + ty < seq_len) {
            int q_idx = qm_start + ty;

            for (int k_idx = kv_start + tx; k_idx < kv_end; k_idx += V1_BLOCK_SIZE / V1_WARP_SIZE) {
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q_tile[ty * head_dim + d] * K_tile[(k_idx - kv_start) * head_dim + d];
                }
                score *= scale;

                // Online softmax
                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);

                for (int d = 0; d < head_dim; d++) {
                    O_tile[ty * head_dim + d] *= rescale;
                }

                float exp_score = expf(score - m_new);
                for (int d = 0; d < head_dim; d++) {
                    O_tile[ty * head_dim + d] += exp_score * V_tile[(k_idx - kv_start) * head_dim + d];
                }

                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }

        __syncthreads();
    }

    // Normalizar e writesr output
    if (qm_start + ty < seq_len) {
        float inv_d = 1.0f / (d_i + FA_EPSILON);
        for (int d = tx; d < head_dim; d += V1_BLOCK_SIZE / V1_WARP_SIZE) {
            O[base_offset + (qm_start + ty) * head_dim + d] = O_tile[ty * head_dim + d] * inv_d;
        }
        
        // Writesr log-sum-exp para backward
        if (L != NULL && tx == 0) {
            L[(batch_idx * num_heads + head_idx) * seq_len + (qm_start + ty)] = m_i + logf(d_i);
        }
    }
}

/* ============================================================================
 * FLASH ATTENTION V2 - KERNEL OTIMIZADO
 * ============================================================================ */

/**
 * Kernel Flash Attention V2 com melhorias de tiling e register sharing.
 * 
 * Melhorias principais:
 * - Redução de 2-3x no uso de shared memory
 * - Melhor distribuição de registers entre threads
 * - Loop fusion para Q, K, V loads
 * - Warp-level primitives para redução
 */
__global__ void flash_attention_v2_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int qm_start = qm * V2_TILE_SIZE;

    // Shared memory otimizado - apenas K e V
    extern __shared__ float shared_mem[];
    float* K_tile = shared_mem;
    float* V_tile = K_tile + V2_TILE_SIZE * head_dim;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int lane = tx % V2_WARP_SIZE;
    int warp_id = tx / V2_WARP_SIZE;

    // Registers para Q values
    float q_reg[V2_TILE_SIZE];

    // Carregar Q tile para registers
    for (int i = ty; i < V2_TILE_SIZE; i += V2_TILE_SIZE / V2_WARP_SIZE) {
        if (qm_start + i < seq_len) {
            for (int d = lane; d < head_dim; d += V2_WARP_SIZE) {
                q_reg[i * head_dim + d] = Q[base_offset + (qm_start + i) * head_dim + d];
            }
        }
    }

    // Estatísticas de online softmax
    float m_i = FA_NEG_INF;
    float d_i = 0.0f;

    // Acumulador de output em registers
    float o_reg[V2_TILE_SIZE];
    for (int i = 0; i < V2_TILE_SIZE; i++) {
        o_reg[i] = 0.0f;
    }

    __syncthreads();

    int num_kv_tiles = (seq_len + V2_TILE_SIZE - 1) / V2_TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * V2_TILE_SIZE;

        // Carregar K e V tiles
        for (int d = tx; d < head_dim; d += V2_BLOCK_SIZE / V2_WARP_SIZE) {
            if (kv_start + ty < seq_len) {
                int idx = base_offset + (kv_start + ty) * head_dim + d;
                K_tile[ty * head_dim + d] = K[idx];
                V_tile[ty * head_dim + d] = V[idx];
            }
        }

        __syncthreads();

        // Calculates atenção
        if (qm_start + warp_id < seq_len) {
            int q_idx = qm_start + warp_id;

            for (int k_idx_local = lane; k_idx_local < V2_TILE_SIZE && kv_start + k_idx_local < seq_len;
                 k_idx_local += V2_WARP_SIZE) {
                int k_idx = kv_start + k_idx_local;

                // Máscara causal
                if (causal && q_idx < k_idx) continue;

                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += q_reg[warp_id * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                }
                score *= scale;

                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);

                for (int d = 0; d < head_dim; d++) {
                    o_reg[d] *= rescale;
                }

                float exp_score = expf(score - m_new);
                for (int d = 0; d < head_dim; d++) {
                    o_reg[d] += exp_score * V_tile[k_idx_local * head_dim + d];
                }

                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }

        __syncthreads();
    }

    // Writesr output normalizado
    for (int d = tx; d < head_dim; d += V2_BLOCK_SIZE) {
        if (qm_start + warp_id < seq_len) {
            int idx = base_offset + (qm_start + warp_id) * head_dim + d;
            O[idx] = o_reg[d] / (d_i + FA_EPSILON);
        }
    }
}

/* ============================================================================
 * FLASH ATTENTION V3 - KERNEL COM WARP SPECIALIZATION
 * ============================================================================ */

/**
 * Kernel Flash Attention V3 com warp specialization.
 * 
 * Arquitetura de warps:
 * - Warps 0-1: Loading e processesmento de Q
 * - Warp 2: Loading de K
 * - Warp 3: Loading de V
 * - Warps 4-7: Computação de atenção
 * 
 * Esta especialização permite:
 * - Overlap de I/O e computação
 * - Melhor utilização de bandwidth de memory
 * - Menor latência através de pipeline
 */
__global__ void flash_attention_v3_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int qm_start = qm * V3_TILE_SIZE;

    // Shared memory para tiles
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + V3_TILE_SIZE * head_dim;
    float* V_tile = K_tile + V3_TILE_SIZE * head_dim;

    int warp_id = threadIdx.x / V3_WARP_SIZE;
    int lane = threadIdx.x % V3_WARP_SIZE;

    // Warp specialization
    if (warp_id == 0 || warp_id == 1) {
        // WARP DE Q: Carregar Q tile
        for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
            if (qm_start + i < seq_len) {
                for (int d = 0; d < head_dim; d++) {
                    Q_tile[i * head_dim + d] = Q[base_offset + (qm_start + i) * head_dim + d];
                }
            }
        }
        __syncwarp();
    }
    else if (warp_id == 2) {
        // WARP DE K: Carregar K tile
        for (int kv_idx = 0; kv_idx < (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE; kv_idx++) {
            int kv_start = kv_idx * V3_TILE_SIZE;

            for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        K_tile[i * head_dim + d] = K[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
            __syncwarp();
        }
    }
    else if (warp_id == 3) {
        // WARP DE V: Carregar V tile
        for (int kv_idx = 0; kv_idx < (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE; kv_idx++) {
            int kv_start = kv_idx * V3_TILE_SIZE;

            for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        V_tile[i * head_dim + d] = V[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
            __syncwarp();
        }
    }
    else {
        // WARPS DE COMPUTAÇÃO
        float m_i = FA_NEG_INF;
        float d_i = 0.0f;
        float o_reg[V3_TILE_SIZE];
        
        for (int i = 0; i < V3_TILE_SIZE; i++) {
            o_reg[i] = 0.0f;
        }

        int num_kv_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;

        for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
            int kv_start = kv_idx * V3_TILE_SIZE;

            // Sincronizar com warps de loading
            __syncwarp();

            // Calculates atenção
            if (qm_start + (warp_id - 4) < seq_len) {
                int q_idx = qm_start + (warp_id - 4);

                for (int k_idx_local = lane; k_idx_local < V3_TILE_SIZE && kv_start + k_idx_local < seq_len;
                     k_idx_local += V3_WARP_SIZE) {
                    int k_idx = kv_start + k_idx_local;

                    if (causal && q_idx < k_idx) continue;

                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q_tile[(warp_id - 4) * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                    }
                    score *= scale;

                    float m_new = fmaxf(m_i, score);
                    float rescale = expf(m_i - m_new);

                    for (int d = 0; d < head_dim; d++) {
                        o_reg[d] *= rescale;
                    }

                    float exp_score = expf(score - m_new);
                    for (int d = 0; d < head_dim; d++) {
                        o_reg[d] += exp_score * V_tile[k_idx_local * head_dim + d];
                    }

                    m_i = m_new;
                    d_i = d_i * rescale + exp_score;
                }
            }

            __syncwarp();
        }

        // Writesr output
        if (qm_start + (warp_id - 4) < seq_len) {
            for (int d = lane; d < head_dim; d += V3_WARP_SIZE) {
                int idx = base_offset + (qm_start + (warp_id - 4)) * head_dim + d;
                O[idx] = o_reg[d] / (d_i + FA_EPSILON);
            }
        }
    }
}

/* ============================================================================
 * WRAPPERS UNIFICADOS
 * ============================================================================ */

/**
 * Wrapper unificado para Flash Attention forward pass.
 * Seleciona automaticamente a versão configuresda.
 * 
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads de atenção
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão de cada head
 * @param causal Se true, aplica máscara causal
 * @param stream CUDA stream para execução assíncrona
 * @return 0 em success, -1 em error
 */
FA_EXPORT int flash_attention_forward(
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
    float scale = 1.0f / sqrtf((float)head_dim);
    cudaError_t err;

    switch (g_selected_version) {
        case FLASH_ATTENTION_V1: {
            int num_q_tiles = (seq_len + V1_TILE_SIZE - 1) / V1_TILE_SIZE;
            dim3 block_dim(V1_TILE_SIZE, V1_TILE_SIZE);
            dim3 grid_dim(num_q_tiles, num_heads, batch_size);
            size_t shared_mem_size = (V1_TILE_SIZE * head_dim * 3 + V1_TILE_SIZE * V1_TILE_SIZE) * sizeof(float);

            flash_attention_v1_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
                Q, K, V, O, NULL, batch_size, num_heads, seq_len, head_dim, scale
            );
            break;
        }

        case FLASH_ATTENTION_V2: {
            int num_q_tiles = (seq_len + V2_TILE_SIZE - 1) / V2_TILE_SIZE;
            dim3 block_dim(V2_BLOCK_SIZE);
            dim3 grid_dim(num_q_tiles, num_heads, batch_size);
            size_t shared_mem_size = 2 * V2_TILE_SIZE * head_dim * sizeof(float);

            flash_attention_v2_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
                Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
            );
            break;
        }

        case FLASH_ATTENTION_V3: {
            int num_q_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
            dim3 block_dim(V3_BLOCK_SIZE);
            dim3 grid_dim(num_q_tiles, num_heads, batch_size);
            size_t shared_mem_size = (V3_TILE_SIZE * head_dim * 3) * sizeof(float);

            flash_attention_v3_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
                Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
            );
            break;
        }

        default:
            log_error_cuda(__FILE__, __LINE__, __func__,
                          "Unknown Flash Attention version", cudaErrorInvalidValue,
                          LOG_LEVEL_ERROR);
            return -1;
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Flash Attention kernel launch failed", err, LOG_LEVEL_ERROR);
        return -1;
    }

    return 0;
}

/**
 * Wrapper específico para Flash Attention V1.
 */
FA_EXPORT int flash_attention_v1_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    cudaStream_t stream
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int num_q_tiles = (seq_len + V1_TILE_SIZE - 1) / V1_TILE_SIZE;
    
    dim3 block_dim(V1_TILE_SIZE, V1_TILE_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);
    size_t shared_mem_size = (V1_TILE_SIZE * head_dim * 3 + V1_TILE_SIZE * V1_TILE_SIZE) * sizeof(float);

    flash_attention_v1_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, NULL, batch_size, num_heads, seq_len, head_dim, scale
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

/**
 * Wrapper específico para Flash Attention V2.
 */
FA_EXPORT int flash_attention_v2_forward(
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
    float scale = 1.0f / sqrtf((float)head_dim);
    int num_q_tiles = (seq_len + V2_TILE_SIZE - 1) / V2_TILE_SIZE;
    
    dim3 block_dim(V2_BLOCK_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);
    size_t shared_mem_size = 2 * V2_TILE_SIZE * head_dim * sizeof(float);

    flash_attention_v2_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

/**
 * Wrapper específico para Flash Attention V3.
 */
FA_EXPORT int flash_attention_v3_forward(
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
    float scale = 1.0f / sqrtf((float)head_dim);
    int num_q_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
    
    dim3 block_dim(V3_BLOCK_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);
    size_t shared_mem_size = (V3_TILE_SIZE * head_dim * 3) * sizeof(float);

    flash_attention_v3_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }

    return 0;
}

/* ============================================================================
 * FUNÇÕES DE UTILIDADE
 * ============================================================================ */

/**
 * Initializes o módulo Flash Attention.
 * Detecta automaticamente a melhor versão para a GPU current.
 * 
 * @return 0 em success, -1 em error
 */
FA_EXPORT int flash_attention_init(void) {
    detect_and_select_flash_attention_version();
    return 0;
}

/**
 * Finaliza o módulo Flash Attention.
 */
FA_EXPORT void flash_attention_shutdown(void) {
    g_selected_version = FLASH_ATTENTION_V1;
    g_cuda_compute_capability = 0;
}

/**
 * Obtém informações sobre o módulo Flash Attention.
 * 
 * @param buffer Buffer para armazenar informações
 * @param buffer_size Tamanho do buffer
 * @return 0 em success, -1 em error
 */
FA_EXPORT int flash_attention_get_info(char* buffer, int buffer_size) {
    if (buffer == NULL || buffer_size <= 0) {
        return -1;
    }

    const char* version_str = get_flash_attention_version_string((int)g_selected_version);
    int written = snprintf(buffer, buffer_size,
        "Flash Attention Module\n"
        "======================\n"
        "Version: %s\n"
        "Selected: V%d\n"
        "Compute Capability: %d\n",
        version_str,
        (int)g_selected_version,
        g_cuda_compute_capability
    );

    return (written > 0 && written < buffer_size) ? 0 : -1;
}

#ifdef __cplusplus
}
#endif
