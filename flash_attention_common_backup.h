/**
 * =============================================================================
 * FLASH ATTENTION - COMMON HEADER
 * =============================================================================
 *
 * Header comum com definições compartilhadas entre todas as versões
 * do Flash Attention (FA1, FA2, FA3, FA4).
 *
 * Princípio DRY: Centraliza constantes, macros e funções utilitárias
 * para evitar duplicação de código entre os arquivos de implementação.
 *
 * Arquiteturas suportadas: sm_61, sm_75, sm_80, sm_86
 * CUDA: 12.9+
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-16
 * =============================================================================
 */

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * CONFIGURAÇÕES GERAIS
 * ============================================================================ */

// Tile sizes padrão
#define FA_TILE_SIZE 32             // Tamanho do tile para shared memory
#define FA_WARP_SIZE 32             // Warp size (fixo em CUDA)
#define FA_BLOCK_SIZE 256           // Threads por block
#define FA_MAX_HEAD_DIM 128         // Head dimension máximo suportado

// Configurações específicas FA1
#define FA1_BLOCK_SIZE 256
#define FA1_TILE_SIZE 32
#define FA1_WARP_SIZE 32

// Configurações específicas FA2
#define FA2_BLOCK_SIZE 256
#define FA2_TILE_SIZE 32
#define FA2_WARP_SIZE 32

// Configurações específicas FA3
#define FA3_BLOCK_SIZE 256
#define FA3_TILE_SIZE 32
#define FA3_WARP_SIZE 32
#define FA3_NUM_WARPS 8
#define FA3_Q_WARPS 2
#define FA3_K_WARPS 1
#define FA3_V_WARPS 1
#define FA3_COMPUTE_WARPS 4

/* ============================================================================
 * CONSTANTES NUMÉRICAS
 * ============================================================================ */

#define FA_NEG_INF -1e20f           // Valor para masking (-infinity)
#define FA_EPSILON 1e-6f            // Epsilon para estabilidade numérica

/* ============================================================================
 * MACROS DE EXPORTAÇÃO
 * ============================================================================ */

#ifdef _WIN32
    #define FA_EXPORT __declspec(dllexport)
#else
    #define FA_EXPORT __attribute__((visibility("default")))
#endif

/* ============================================================================
 * MACROS DE LOGGING
 * ============================================================================ */

#define FA_LOG_LEVEL_ERROR 0
#define FA_LOG_LEVEL_WARNING 1
#define FA_LOG_LEVEL_INFO 2

#define FA_LOG_ERROR_CUDA(file, line, func, msg, err) \
    fprintf(stderr, "CUDA ERROR at %s:%d (%s): %s - %s\n", \
            file, line, func, msg, cudaGetErrorString(err))

#define FA_LOG_ERROR_CPU(file, line, func, msg, err) \
    fprintf(stderr, "CPU ERROR at %s:%d (%s): %s - error code: %d\n", \
            file, line, func, msg, err)

#define FA_LOG_INFO_CUDA(file, line, func, msg) \
    fprintf(stderr, "CUDA INFO at %s:%d (%s): %s\n", file, line, func, msg)

/* ============================================================================
 * ENUMERAÇÃO DE VERSÕES
 * ============================================================================ */

/**
 * Versões disponíveis do Flash Attention.
 */
typedef enum {
    FLASH_ATTENTION_VERSION_AUTO = 0,  // Seleção automática baseada na GPU
    FLASH_ATTENTION_VERSION_V1 = 1,    // Versão básica (tiled algorithm)
    FLASH_ATTENTION_VERSION_V2 = 2,    // Versão otimizada (register sharing)
    FLASH_ATTENTION_VERSION_V3 = 3     // Versão warp specialized
} FlashAttentionVersion;

/* ============================================================================
 * ESTRUTURA DE CONFIGURAÇÃO
 * ============================================================================ */

/**
 * Configuração para execução do Flash Attention.
 */
typedef struct {
    int batch_size;           // Número de samples no batch
    int num_heads;            // Número de heads de atenção
    int num_heads_kv;         // Número de KV heads (para GQA/MQA, 0 = MHA)
    int seq_len;              // Comprimento da sequência
    int head_dim;             // Dimensão de cada head
    bool causal;              // Aplicar máscara causal
    float scale;              // Fator de escala (1/sqrt(head_dim))
    FlashAttentionVersion version;  // Versão a ser usada
} FlashAttentionConfig;

/**
 * Inicializa configuração com valores padrão.
 * 
 * @param config Ponteiro para estrutura de configuração
 * @param batch_size Número de samples no batch
 * @param num_heads Número de heads
 * @param seq_len Comprimento da sequência
 * @param head_dim Dimensão do head
 * @param causal Flag causal
 */
__host__ __forceinline__ void fa_init_config(
    FlashAttentionConfig* config,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal
) {
    config->batch_size = batch_size;
    config->num_heads = num_heads;
    config->num_heads_kv = 0;  // MHA por padrão
    config->seq_len = seq_len;
    config->head_dim = head_dim;
    config->causal = causal;
    config->scale = 1.0f / sqrtf((float)head_dim);
    config->version = FLASH_ATTENTION_VERSION_AUTO;
}

/* ============================================================================
 * FUNÇÕES UTILITÁRIAS DEVICE
 * ============================================================================ */

/**
 * Calcula softmax forward com estabilidade numérica (online softmax).
 * 
 * @param score Score atual
 * @param m_i Max score acumulado (input/output)
 * @param d_i Sum of exp scores acumulado (input/output)
 * @return exp(score - m_new)
 */
__device__ __forceinline__ float fa_softmax_forward(
    float score,
    float* m_i,
    float* d_i
) {
    float m_new = fmaxf(*m_i, score);
    float rescale = expf(*m_i - m_new);
    
    *d_i = *d_i * rescale + expf(score - m_new);
    *m_i = m_new;
    
    return expf(score - m_new);
}

/**
 * Rescale accumulator para online softmax.
 * 
 * @param acc Accumulator a ser rescaled
 * @param old_max Max anterior
 * @param new_max Novo max
 * @return Accumulator rescaled
 */
__device__ __forceinline__ float fa_softmax_rescale(
    float acc,
    float old_max,
    float new_max
) {
    return acc * expf(old_max - new_max);
}

/**
 * Warp shuffle down com sincronização.
 * 
 * @param value Valor para shuffle
 * @param offset Offset para shuffle
 * @return Valor shuffleado
 */
__device__ __forceinline__ float fa_warp_shuffle_down_sync(
    float value,
    int offset
) {
    return __shfl_down_sync(0xffffffff, value, offset);
}

/**
 * Warp shuffle com sincronização.
 * 
 * @param value Valor para shuffle
 * @param src_lane Lane de origem
 * @return Valor shuffleado
 */
__device__ __forceinline__ float fa_warp_shuffle_sync(
    float value,
    int src_lane
) {
    return __shfl_sync(0xffffffff, value, src_lane);
}

/**
 * Warp reduction para máximo.
 * 
 * @param value Valor inicial
 * @return Máximo reduzido no warp
 */
__device__ __forceinline__ float fa_warp_reduce_max(float value) {
    for (int offset = FA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, fa_warp_shuffle_down_sync(value, offset));
    }
    return value;
}

/**
 * Warp reduction para soma.
 * 
 * @param value Valor inicial
 * @return Soma reduzida no warp
 */
__device__ __forceinline__ float fa_warp_reduce_sum(float value) {
    for (int offset = FA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value += fa_warp_shuffle_down_sync(value, offset);
    }
    return value;
}

/**
 * Carrega tile da memória global para shared memory.
 * 
 * @param dest Destino em shared memory
 * @param src Origem em memória global
 * @param rows Número de linhas
 * @param cols Número de colunas
 * @param stride Stride da matriz
 * @param row_offset Offset de linha
 * @param col_offset Offset de coluna
 */
__device__ __forceinline__ void fa_load_tile_to_shared(
    float* dest,
    const float* src,
    int rows,
    int cols,
    int stride,
    int row_offset,
    int col_offset,
    int tx,
    int ty
) {
    if (row_offset + ty < rows && col_offset + tx < cols) {
        dest[ty * cols + tx] = src[(row_offset + ty) * stride + (col_offset + tx)];
    } else {
        dest[ty * cols + tx] = 0.0f;
    }
}

/**
 * Armazena tile da shared memory para memória global.
 * 
 * @param dest Destino em memória global
 * @param src Origem em shared memory
 * @param rows Número de linhas
 * @param cols Número de colunas
 * @param stride Stride da matriz
 * @param row_offset Offset de linha
 * @param col_offset Offset de coluna
 */
__device__ __forceinline__ void fa_store_tile_from_shared(
    float* dest,
    const float* src,
    int rows,
    int cols,
    int stride,
    int row_offset,
    int col_offset,
    int tx,
    int ty
) {
    if (row_offset + ty < rows && col_offset + tx < cols) {
        dest[(row_offset + ty) * stride + (col_offset + tx)] = src[ty * cols + tx];
    }
}

/* ============================================================================
 * FUNÇÕES DE UTILIDADE HOST
 * ============================================================================ */

/**
 * Detecta arquitetura CUDA e seleciona versão ótima automaticamente.
 * 
 * @return Versão recomendada para a arquitetura atual
 */
__host__ FA_EXPORT inline int fa_detect_and_select_version(void) {
    int device = 0;
    int major = 0, minor = 0;

    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) {
        return FLASH_ATTENTION_VERSION_V1;
    }

    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (err != cudaSuccess) {
        return FLASH_ATTENTION_VERSION_V1;
    }

    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (err != cudaSuccess) {
        return FLASH_ATTENTION_VERSION_V1;
    }

    int compute_capability = major * 10 + minor;

    // Selecionar versão baseada na arquitetura
    if (compute_capability >= 80) {
        // sm_80+ (A100, RTX 30xx): V3 com warp specialization
        return FLASH_ATTENTION_VERSION_V3;
    } else if (compute_capability >= 75) {
        // sm_75+ (T4, RTX 20xx): V2 otimizado
        return FLASH_ATTENTION_VERSION_V2;
    } else {
        // sm_61+ (GTX 10xx, MX330): V1 básico
        return FLASH_ATTENTION_VERSION_V1;
    }
}

/**
 * Obtém string descritiva da versão.
 * 
 * @param version Código da versão
 * @return String descritiva
 */
__host__ FA_EXPORT inline const char* fa_get_version_string(int version) {
    switch (version) {
        case FLASH_ATTENTION_VERSION_V1:
            return "Flash Attention V1 (Basic Tiled)";
        case FLASH_ATTENTION_VERSION_V2:
            return "Flash Attention V2 (Optimized Tiling)";
        case FLASH_ATTENTION_VERSION_V3:
            return "Flash Attention V3 (Warp Specialized)";
        default:
            return "Unknown Version";
    }
}

/**
 * Calcula shared memory necessária para um kernel.
 * 
 * @param version Versão do Flash Attention
 * @param tile_size Tamanho do tile
 * @param head_dim Dimensão do head
 * @param num_tiles Número de tiles (para double buffering)
 * @return Tamanho em bytes
 */
__host__ __forceinline__ size_t fa_calculate_shared_mem_size(
    int version,
    int tile_size,
    int head_dim,
    int num_tiles
) {
    switch (version) {
        case FLASH_ATTENTION_VERSION_V1:
            // V1: Q, K, V tiles + output tile
            return (tile_size * head_dim * 4) * sizeof(float);
        
        case FLASH_ATTENTION_VERSION_V2:
            // V2: Apenas K, V tiles (Q em registers)
            return (tile_size * head_dim * 2) * sizeof(float);
        
        case FLASH_ATTENTION_VERSION_V3:
            // V3: Q, K, V tiles + sync flags
            return (tile_size * head_dim * 3 + FA_WARP_SIZE * 4) * sizeof(float);
        
        default:
            return (tile_size * head_dim * 3) * sizeof(float);
    }
}

#ifdef __cplusplus
}
#endif
