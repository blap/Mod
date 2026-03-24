/**
 * =============================================================================
 * FLASH ATTENTION V3 UNIFIED - CUDA Implementation (sm_61 Optimized)
 * =============================================================================
 *
 * Implementation unificada do Flash Attention V3 para CUDA com foco em:
 * - Compatibilidade com sm_61 (Compute Capability 6.1 - Pascal/GTX 10xx)
 * - CUDA 12.9 support
 * - Otimização para CUDA cores (sem Tensor Cores - não disponíveis em sm_61)
 * - Uso eficiente de shared memory (96KB por SM em Pascal)
 * - Warp size default de 32 threads
 * - Suporte a causal mask e attention mask
 *
 * Arquitetura Pascal (sm_61):
 * - 96KB shared memory por SM
 * - 64KB registers por SM
 * - Sem Tensor Cores (DP4A/WMMA não disponíveis)
 * - 32 threads por warp
 *
 * Kernels implementados:
 * 1. flash_attention_v3_kernel - Kernel main com tiling
 * 2. flash_attention_forward - Wrapper forward pass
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

/* ============================================================================
 * CONFIGURAÇÕES E MACROS
 * ============================================================================ */

// Configuresções otimizadas para sm_61 (Pascal)
#define FA_BLOCK_SIZE 256       // Threads por block
#define FA_TILE_SIZE 32         // Tile size para shared memory
#define FA_WARP_SIZE 32         // Warp size (fixo em CUDA)
#define FA_MAX_HEAD_DIM 128     // Head dimension máximo suportado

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
 * FLASH ATTENTION V3 KERNEL - SM_61 OTIMIZADO
 * ============================================================================ */

/**
 * Kernel Flash Attention V3 otimizado para sm_61 (Pascal).
 *
 * Estratégia de otimização para sm_61:
 * - Usa apenas CUDA cores (sem Tensor Cores)
 * - Shared memory eficiente (96KB por SM)
 * - Tiling para reduzir acessos à memory global
 * - Online softmax para estabilidade numérica
 * - Warp-level primitives para redução
 *
 * Layout de memory:
 * - Q, K, V: [batch, heads, seq_len, head_dim]
 * - O: [batch, heads, seq_len, head_dim]
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads de atenção
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão de cada head
 * @param scale Fator de escala (1/sqrt(head_dim))
 * @param causal Flag para máscara causal (1=true, 0=false)
 * @param attention_mask Máscara de atenção optional [seq_len, seq_len] ou NULL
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
    int causal,
    const float* __restrict__ attention_mask
) {
    // Índices do batch e head
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;  // Tile index para Q

    if (batch_idx >= batch_size || head_idx >= num_heads) return;

    // Offset base para este (batch, head)
    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;

    // Tile start index
    int qm_start = qm * FA_TILE_SIZE;

    // Shared memory para tiles
    // Layout: Q_tile[FA_TILE_SIZE, head_dim], K_tile[FA_TILE_SIZE, head_dim], V_tile[FA_TILE_SIZE, head_dim]
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + FA_TILE_SIZE * head_dim;
    float* V_tile = K_tile + FA_TILE_SIZE * head_dim;

    // Thread indices
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Initializesr estatísticas de online softmax
    float m_i = FA_NEG_INF;  // Max score
    float d_i = 0.0f;        // Sum of exp scores

    // Initializesr output tile com zeros
    for (int d = tx; d < head_dim; d += FA_BLOCK_SIZE / FA_WARP_SIZE) {
        if (qm_start + ty < seq_len) {
            O[base_offset + (qm_start + ty) * head_dim + d] = 0.0f;
        }
    }

    __syncthreads();

    // Loop sobre tiles de K e V
    int num_kv_tiles = (seq_len + FA_TILE_SIZE - 1) / FA_TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * FA_TILE_SIZE;
        int kv_end = min(kv_start + FA_TILE_SIZE, seq_len);

        // Carregar tile de Q
        if (qm_start + ty < seq_len && tx < head_dim) {
            Q_tile[ty * head_dim + tx] = Q[base_offset + (qm_start + ty) * head_dim + tx];
        } else {
            Q_tile[ty * head_dim + tx] = 0.0f;
        }

        // Carregar tile de K
        if (kv_start + ty < seq_len && tx < head_dim) {
            K_tile[ty * head_dim + tx] = K[base_offset + (kv_start + ty) * head_dim + tx];
        } else {
            K_tile[ty * head_dim + tx] = 0.0f;
        }

        // Carregar tile de V
        if (kv_start + ty < seq_len && tx < head_dim) {
            V_tile[ty * head_dim + tx] = V[base_offset + (kv_start + ty) * head_dim + tx];
        } else {
            V_tile[ty * head_dim + tx] = 0.0f;
        }

        __syncthreads();

        // Calculates scores de atenção e acumular
        if (qm_start + ty < seq_len) {
            int q_idx = qm_start + ty;

            for (int k_idx = kv_start + tx; k_idx < kv_end; k_idx += FA_BLOCK_SIZE / FA_WARP_SIZE) {
                // Causal mask check
                if (causal && q_idx < k_idx) continue;

                // Attention mask check
                if (attention_mask != NULL) {
                    float mask_val = attention_mask[q_idx * seq_len + k_idx];
                    if (mask_val == 0.0f) continue;
                }

                // Produto escalar Q @ K
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q_tile[ty * head_dim + d] * K_tile[(k_idx - kv_start) * head_dim + d];
                }
                score *= scale;

                // Online softmax
                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);

                // Rescale output acumulado
                int out_idx = base_offset + q_idx * head_dim;
                for (int d = 0; d < head_dim; d++) {
                    O[out_idx + d] *= rescale;
                }

                // Acumular weighted values
                float exp_score = expf(score - m_new);
                for (int d = 0; d < head_dim; d++) {
                    O[out_idx + d] += exp_score * V_tile[(k_idx - kv_start) * head_dim + d];
                }

                // Updatesr estatísticas
                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }

        __syncthreads();
    }

    // Normalizar output final
    if (qm_start + ty < seq_len) {
        float inv_d = 1.0f / (d_i + FA_EPSILON);
        int out_idx = base_offset + (qm_start + ty) * head_dim;

        for (int d = tx; d < head_dim; d += FA_BLOCK_SIZE / FA_WARP_SIZE) {
            O[out_idx + d] *= inv_d;
        }
    }
}

/* ============================================================================
 * API PÚBLICA UNIFICADA
 * ============================================================================ */

/**
 * Flash Attention V3 - Wrapper unificado para forward pass.
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim] (pre-allocated)
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads de atenção
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão de cada head
 * @param causal Causal mask flag (1=true, 0=false)
 * @param attention_mask Optional attention mask [seq_len, seq_len] ou NULL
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
    int causal,
    const float* attention_mask,
    cudaStream_t stream
) {
    // Validates parameters
    if (Q == NULL || K == NULL || V == NULL || O == NULL) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Null pointer argument", cudaErrorInvalidValue,
                      LOG_LEVEL_ERROR);
        return -1;
    }

    if (batch_size <= 0 || num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Invalid dimension", cudaErrorInvalidValue,
                      LOG_LEVEL_ERROR);
        return -1;
    }

    // Calculates scale factor
    float scale = 1.0f / sqrtf((float)head_dim);

    // Número de tiles de Q
    int num_q_tiles = (seq_len + FA_TILE_SIZE - 1) / FA_TILE_SIZE;

    // Configures dimensões do grid e block
    // Usar 2D block para melhor occupancy em sm_61
    dim3 block_dim(FA_BLOCK_SIZE / FA_WARP_SIZE, FA_WARP_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);

    // Calculates shared memory necessária
    // 3 tiles: Q, K, V (cada um: FA_TILE_SIZE * head_dim * sizeof(float))
    size_t shared_mem_size = (3 * FA_TILE_SIZE * head_dim) * sizeof(float);

    // Checksr limite de shared memory por block
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err == cudaSuccess) {
        cudaDeviceProp prop;
        err = cudaGetDeviceProperties(&prop, device);
        if (err == cudaSuccess) {
            if (shared_mem_size > prop.sharedMemPerBlock) {
                log_error_cuda(__FILE__, __LINE__, __func__,
                              "Shared memory exceeds device limit",
                              cudaErrorInvalidValue, LOG_LEVEL_ERROR);
                return -1;
            }
        }
    }

    // Lançar kernel
    flash_attention_v3_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal, attention_mask
    );

    // Checksr error de lançamento
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Flash Attention V3 kernel launch failed", err,
                      LOG_LEVEL_ERROR);
        return -1;
    }

    return 0;
}

/**
 * Kernel para QKV projection.
 */
__global__ void qkv_projection_kernel(
    const float* hidden, const float* weight, const float* bias,
    float* Q, float* K, float* V, int D, int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx / D;  // Token index
    int d = idx % D;  // Dimension index

    float q_val = (bias != NULL) ? bias[d] : 0.0f;
    float k_val = (bias != NULL) ? bias[D + d] : 0.0f;
    float v_val = (bias != NULL) ? bias[2 * D + d] : 0.0f;

    for (int d2 = 0; d2 < D; d2++) {
        float h = hidden[n * D + d2];
        q_val += h * weight[d * D + d2];
        k_val += h * weight[(D + d) * D + d2];
        v_val += h * weight[(2 * D + d) * D + d2];
    }

    Q[idx] = q_val;
    K[idx] = k_val;
    V[idx] = v_val;
}

/**
 * Kernel para output projection.
 */
__global__ void out_projection_kernel(
    const float* attn_out, const float* weight, const float* bias,
    float* output, int D, int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx / D;
    int d = idx % D;

    float result = (bias != NULL) ? bias[d] : 0.0f;
    for (int d2 = 0; d2 < D; d2++) {
        result += attn_out[n * D + d2] * weight[d * D + d2];
    }
    output[idx] = result;
}

/**
 * Flash Attention V3 com QKV projection integrada.
 *
 * @param hidden_states Input hidden states [B, N, D]
 * @param qkv_weight QKV projection weight [3*D, D]
 * @param qkv_bias QKV bias [3*D] ou NULL
 * @param out_weight Output projection weight [D, D]
 * @param out_bias Output bias [D] ou NULL
 * @param output Output tensor [B, N, D]
 * @param B, N, D, num_heads Dimensões
 * @param causal Causal mask flag
 * @param stream CUDA stream
 * @return 0 em success, -1 em error
 */
FA_EXPORT int flash_attention_with_qkv(
    const float* hidden_states,
    const float* qkv_weight,
    const float* qkv_bias,
    const float* out_weight,
    const float* out_bias,
    float* output,
    int B, int N, int D, int num_heads,
    int causal,
    cudaStream_t stream
) {
    int head_dim = D / num_heads;

    // Allocatesr Q, K, V, attn_out na GPU
    float *d_Q = NULL, *d_K = NULL, *d_V = NULL, *d_attn_out = NULL;
    size_t qkv_size = B * N * D * sizeof(float);

    cudaError_t err;
    err = cudaMallocAsync(&d_Q, qkv_size, stream);
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to allocate Q", err, LOG_LEVEL_ERROR);
        return -1;
    }

    err = cudaMallocAsync(&d_K, qkv_size, stream);
    if (err != cudaSuccess) {
        cudaFreeAsync(d_Q, stream);
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to allocate K", err, LOG_LEVEL_ERROR);
        return -1;
    }

    err = cudaMallocAsync(&d_V, qkv_size, stream);
    if (err != cudaSuccess) {
        cudaFreeAsync(d_Q, stream);
        cudaFreeAsync(d_K, stream);
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to allocate V", err, LOG_LEVEL_ERROR);
        return -1;
    }

    err = cudaMallocAsync(&d_attn_out, qkv_size, stream);
    if (err != cudaSuccess) {
        cudaFreeAsync(d_Q, stream);
        cudaFreeAsync(d_K, stream);
        cudaFreeAsync(d_V, stream);
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to allocate attn_out", err, LOG_LEVEL_ERROR);
        return -1;
    }

    // QKV Projection kernel simplificado
    // Note: Em produção, usar kernel dedicado para melhor performance
    dim3 block_dim(256);
    dim3 grid_dim((B * N * D + 255) / 256);

    // Kernel inline para QKV projection
    qkv_projection_kernel<<<grid_dim, block_dim, 0, stream>>>(
        hidden_states, qkv_weight, qkv_bias, d_Q, d_K, d_V, D, B * N * D
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFreeAsync(d_Q, stream);
        cudaFreeAsync(d_K, stream);
        cudaFreeAsync(d_V, stream);
        cudaFreeAsync(d_attn_out, stream);
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "QKV projection kernel failed", err, LOG_LEVEL_ERROR);
        return -1;
    }

    // Flash Attention
    int ret = flash_attention_forward(d_Q, d_K, d_V, d_attn_out,
                                      B, num_heads, N, head_dim, causal, NULL, stream);
    if (ret != 0) {
        cudaFreeAsync(d_Q, stream);
        cudaFreeAsync(d_K, stream);
        cudaFreeAsync(d_V, stream);
        cudaFreeAsync(d_attn_out, stream);
        return -1;
    }

    // Output projection kernel
    out_projection_kernel<<<grid_dim, block_dim, 0, stream>>>(
        d_attn_out, out_weight, out_bias, output, D, B * N * D
    );

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFreeAsync(d_Q, stream);
        cudaFreeAsync(d_K, stream);
        cudaFreeAsync(d_V, stream);
        cudaFreeAsync(d_attn_out, stream);
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Output projection kernel failed", err, LOG_LEVEL_ERROR);
        return -1;
    }

    // Freesr memory
    cudaFreeAsync(d_Q, stream);
    cudaFreeAsync(d_K, stream);
    cudaFreeAsync(d_V, stream);
    cudaFreeAsync(d_attn_out, stream);

    return 0;
}

/**
 * Obter versão da implementation Flash Attention CUDA.
 */
FA_EXPORT const char* get_flash_attention_cuda_version(void) {
    return "V3 Unified (sm_61 optimized)";
}

/**
 * Obter informações sobre o dispositivo CUDA.
 */
FA_EXPORT int get_flash_attention_device_info(char* buffer, int buffer_size) {
    if (buffer == NULL || buffer_size <= 0) return -1;

    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) {
        snprintf(buffer, buffer_size, "No CUDA device available");
        return -1;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) {
        snprintf(buffer, buffer_size, "Failed to get device properties");
        return -1;
    }

    snprintf(buffer, buffer_size,
        "Flash Attention CUDA V3\n"
        "======================\n"
        "Device: %s\n"
        "Compute Capability: %d.%d\n"
        "Shared Memory per Block: %zu bytes\n"
        "Max Threads per Block: %d\n"
        "Optimized for: sm_61 (Pascal)\n",
        prop.name,
        prop.major, prop.minor,
        prop.sharedMemPerBlock,
        prop.maxThreadsPerBlock
    );

    return 0;
}

/**
 * Initializesr módulo Flash Attention CUDA.
 */
FA_EXPORT int flash_attention_cuda_init(void) {
    // Checksr dispositivo
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "No CUDA device available", err, LOG_LEVEL_WARNING);
        return -1;
    }

    int device = 0;
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        log_error_cuda(__FILE__, __LINE__, __func__,
                      "Failed to set CUDA device", err, LOG_LEVEL_WARNING);
        return -1;
    }

    return 0;
}

/**
 * Finalizar módulo Flash Attention CUDA.
 */
FA_EXPORT void flash_attention_cuda_shutdown(void) {
    cudaDeviceSynchronize();
}

#ifdef __cplusplus
}
#endif
