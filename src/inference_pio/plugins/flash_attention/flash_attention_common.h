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
 * Data: 2026-03-17
 * =============================================================================
 */

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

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
// FA1 - OTIMIZADO para sm_61 (48KB shared memory limit)
#define FA1_BLOCK_SIZE 256
#define FA1_TILE_SIZE 32                // Usado no grid/block dim
#define FA1_WARP_SIZE 32
// NOTA: Kernel usa tile_size dinâmico: 16 (head_dim<=64) ou 8 (head_dim>64)

// Configurações específicas FA2
#define FA2_BLOCK_SIZE 256
#define FA2_TILE_SIZE_MAX 16          // Tile size máximo para sm_61
#define FA2_WARP_SIZE 32

/* ============================================================================
 * CONFIGURAÇÕES FA3 - FLASH ATTENTION V3 (WARP SPECIALIZED) - OTIMIZADO SM_61
 * ============================================================================ */

// FA3 - OTIMIZADO para sm_61 (48KB shared memory limit)
#define FA3_BLOCK_SIZE 256
#define FA3_TILE_SIZE 16              // OTIMIZADO: 32->16 (reduz 4x shared mem)
#define FA3_WARP_SIZE 32
#define FA3_NUM_WARPS 9               // OTIMIZADO: 16->9 warps
#define FA3_Q_WARPS 2
#define FA3_K_WARPS 1
#define FA3_V_WARPS 1
#define FA3_COMPUTE_WARPS 4
#define FA3_SOFTMAX_WARPS 1
#define FA3_PIPELINE_STAGES 2         // OTIMIZADO: 4->2 stages
#define FA3_BUFFER_SIZE 2             // OTIMIZADO: 4->2 (double buffering)
#define FA3_PREFETCH_AHEAD 1          // OTIMIZADO: 3->1 tile

/* ============================================================================
 * CONFIGURAÇÕES FA4 - FLASH ATTENTION V4 (HOPPER/BLACKWELL EMULATED FOR SM_61)
 * ============================================================================ */

// FA4 - OTIMIZADO para sm_61 (48KB shared memory limit)
#define FA4_BLOCK_SIZE 256            // OTIMIZADO: 512->256
#define FA4_TILE_SIZE_M 32            // OTIMIZADO: 64->32
#define FA4_TILE_SIZE_N 32            // OTIMIZADO: 64->32
#define FA4_TILE_SIZE_K 32
#define FA4_WARP_SIZE 32              // Warp size para FA4
#define FA4_NUM_WARPS 8               // OTIMIZADO: 16->8
#define FA4_Q_LOAD_WARPS 1            // OTIMIZADO: 2->1
#define FA4_K_LOAD_WARPS 1            // OTIMIZADO: 2->1
#define FA4_V_LOAD_WARPS 1            // OTIMIZADO: 2->1
#define FA4_COMPUTE_WARPS 4           // OTIMIZADO: 8->4
#define FA4_SOFTMAX_WARPS 1           // OTIMIZADO: 2->1
#define FA4_PIPELINE_STAGES 2         // OTIMIZADO: 4->2
#define FA4_TRIPLE_BUFFERING 2        // OTIMIZADO: 3->2 (double)
#define FA4_PREFETCH_DISTANCE 1       // OTIMIZADO: 2->1

// FP8 emulado
#define FA4_FP8_E4M3_MAX 448.0f         // FP8 E4M3 valor máximo
#define FA4_FP8_E5M2_MAX 57344.0f       // FP8 E5M2 valor máximo
#define FA4_FP8_SCALE 1.0f              // Scale para quantização

// Register blocking para otimização
#define FA4_REG_BLOCKING_M 2            // Blocking factor M
#define FA4_REG_BLOCKING_N 2            // Blocking factor N
#define FA4_REG_BLOCKING_K 4            // Blocking factor K

// Shared memory banking
#define FA4_SMEM_BANK_SIZE 32           // 32 banks em Pascal
#define FA4_SMEM_PADDED_SIZE 33         // Padding para evitar bank conflicts

// Circular buffer
#define FA4_CIRCULAR_BUFFER_SIZE 2      // OTIMIZADO: 4->2 para sm_61      // Tamanho do buffer circular

// Sliding window
#define FA4_SLIDING_WINDOW_SIZE 256     // OTIMIZADO: 512->256 para sm_61     // Tamanho padrão da janela deslizante

// Block sparse
#define FA4_SPARSITY_BLOCK_SIZE 32      // OTIMIZADO: 64->32 para sm_61      // Tamanho do bloco para sparsity

/* ============================================================================
 * SM61 PASCAL - OTIMIZADO
 * ============================================================================ */

#define SM61_MAX_SHARED_MEMORY (48*1024)
#define SM61_WARP_SIZE 32
#define SM61_BLOCK_SIZE 256             // OTIMIZADO: 512->256
#define SM61_MAX_THREADS_PER_BLOCK 1024
#define SM61_MAX_BLOCKS_PER_SM 32
#define SM61_MAX_WARPS_PER_SM 64
#define SM61_MAX_SHARED_MEM_PER_BLOCK (48*1024)
#define SM61_TILE_SIZE_HEAD64 16        // OTIMIZADO: 32->16
#define SM61_TILE_SIZE_HEAD128 8        // OTIMIZADO: 16->8
#define SM61_OPTIMAL_WARPS_PER_BLOCK 8  // OTIMIZADO: 16->8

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
    FLASH_ATTENTION_VERSION_V3 = 3,    // Versão warp specialized
    FLASH_ATTENTION_VERSION_V4 = 4     // Versão FA4 (15 otimizações emuladas)
} FlashAttentionVersion;

/* ============================================================================
 * ESTRUTURA DE CONFIGURAÇÃO BASE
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
 * ENUMS E ESTRUTURAS FA4
 * ============================================================================ */

/**
 * Tipos de dado suportados por FA4 (incluindo FP8 emulado).
 */
typedef enum {
    FA4_DTYPE_FP32 = 0,         // Float 32-bit
    FA4_DTYPE_FP16 = 1,         // Float 16-bit (emulado em sm_61)
    FA4_DTYPE_BF16 = 2,         // BFloat16 (emulado em sm_61)
    FA4_DTYPE_FP8_E4M3 = 3,     // FP8 E4M3 (emulado em software)
    FA4_DTYPE_FP8_E5M2 = 4      // FP8 E5M2 (emulado em software)
} FA4DataType;

/**
 * Descriptor TMA emulado para transfers assíncronos.
 * Emula a funcionalidade do Tensor Memory Accelerator do Hopper.
 */
typedef struct {
    const void* global_addr;    // Endereço na memória global
    uint64_t gmem_stride;       // Stride da memória global (bytes)
    uint32_t smem_stride;       // Stride da shared memory (bytes)
    uint32_t box_dim_x;         // Dimensão X da box de transferência
    uint32_t box_dim_y;         // Dimensão Y da box de transferência
    uint32_t elem_size;         // Tamanho do elemento em bytes
    uint32_t is_signed;         // Se o tipo é signed
} FA4TMADescriptor;

/**
 * Estado do pipeline assíncrono.
 */
typedef struct {
    int producer_stage;         // Estágio atual do producer
    int consumer_stage;         // Estágio atual do consumer
    int pending_count;          // Contagem de transfers pendentes
    bool stage_ready[4];        // Status de readiness de cada estágio
} FA4PipelineState;

/**
 * Configuração estendida para FA4.
 */
typedef struct {
    FlashAttentionConfig base;  // Configuração base herdada
    FA4DataType dtype;          // Tipo de dado (inclui FP8 emulado)
    bool use_tma_emulation;     // Usar emulação TMA
    bool use_wgmma_emulation;   // Usar emulação WGMMA
    bool use_fp8_emulation;     // Usar quantização FP8
    bool use_sliding_window;    // Usar sliding window attention
    bool use_block_sparse;      // Usar block-sparse patterns
    int sliding_window_size;    // Tamanho da janela deslizante
    int num_pipeline_stages;    // Número de estágios do pipeline
    int sparsity_pattern;       // Padrão de sparsity (0-3)
} FA4Config;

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
 * FUNÇÕES UTILITÁRIAS DEVICE - BASE
 * ============================================================================ */

/**
 * Calcula softmax forward com estabilidade numérica (online softmax).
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
 */
__device__ __forceinline__ float fa_warp_shuffle_down_sync(
    float value,
    int offset
) {
    return __shfl_down_sync(0xffffffff, value, offset);
}

/**
 * Warp shuffle com sincronização.
 */
__device__ __forceinline__ float fa_warp_shuffle_sync(
    float value,
    int src_lane
) {
    return __shfl_sync(0xffffffff, value, src_lane);
}

/**
 * Warp reduction para máximo.
 */
__device__ __forceinline__ float fa_warp_reduce_max(float value) {
    for (int offset = FA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, fa_warp_shuffle_down_sync(value, offset));
    }
    return value;
}

/**
 * Warp reduction para soma.
 */
__device__ __forceinline__ float fa_warp_reduce_sum(float value) {
    for (int offset = FA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value += fa_warp_shuffle_down_sync(value, offset);
    }
    return value;
}

/**
 * Carrega tile da memória global para shared memory.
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
 * FUNÇÕES DE EMULAÇÃO FA4 (HOPPER/BLACKWELL -> SM_61)
 * ============================================================================ */

/**
 * Quantiza float32 para FP8 E4M3 emulado.
 */
__device__ __forceinline__ float fa_quantize_fp8_e4m3(float x) {
    const float fp8_max = FA4_FP8_E4M3_MAX;
    const float fp8_min = -fp8_max;
    x = fmaxf(fp8_min, fminf(fp8_max, x));
    const float scale = 16.0f;
    return roundf(x * scale) / scale;
}

/**
 * Dequantiza FP8 E4M3 emulado para float32.
 */
__device__ __forceinline__ float fa_dequantize_fp8_e4m3(float x) {
    return x;
}

/**
 * Quantiza float32 para FP8 E5M2 emulado.
 */
__device__ __forceinline__ float fa_quantize_fp8_e5m2(float x) {
    const float fp8_max = FA4_FP8_E5M2_MAX;
    const float fp8_min = -fp8_max;
    x = fmaxf(fp8_min, fminf(fp8_max, x));
    const float scale = 4.0f;
    return roundf(x * scale) / scale;
}

/**
 * Dequantiza FP8 E5M2 emulado para float32.
 */
__device__ __forceinline__ float fa_dequantize_fp8_e5m2(float x) {
    return x;
}

/**
 * Emula TMA (Tensor Memory Accelerator) load assíncrono.
 * Em Hopper, TMA faz transfers assíncronos de memória com zero-overhead.
 * Em sm_61, emulamos com prefetch manual e async copy.
 *
 * @param smem_dest Destino em shared memory
 * @param gmem_src Origem em memória global
 * @param desc Descriptor TMA
 * @param stage Estágio do pipeline
 */
__device__ __forceinline__ void fa_emulate_tma_load(
    float* smem_dest,
    const float* gmem_src,
    const FA4TMADescriptor* desc,
    int stage
) {
    int tx = threadIdx.x % FA4_WARP_SIZE;
    int ty = threadIdx.x / FA4_WARP_SIZE;

    int box_x = desc->box_dim_x;
    int box_y = desc->box_dim_y;

    if (tx < box_x && ty < box_y) {
        int gmem_idx = ty * desc->gmem_stride + tx;
        int smem_idx = ty * desc->smem_stride + tx;
        smem_dest[smem_idx] = gmem_src[gmem_idx];
    }
}

/**
 * Emula TMA store assíncrono.
 */
__device__ __forceinline__ void fa_emulate_tma_store(
    float* gmem_dest,
    const float* smem_src,
    const FA4TMADescriptor* desc,
    int stage
) {
    int tx = threadIdx.x % FA4_WARP_SIZE;
    int ty = threadIdx.x / FA4_WARP_SIZE;

    int box_x = desc->box_dim_x;
    int box_y = desc->box_dim_y;

    if (tx < box_x && ty < box_y) {
        int gmem_idx = ty * desc->gmem_stride + tx;
        int smem_idx = ty * desc->smem_stride + tx;
        gmem_dest[gmem_idx] = smem_src[smem_idx];
    }
}

/**
 * Emula WGMMA (Warp Group Matrix Multiply) para sm_61.
 * Em Hopper, WGMMA usa instruções tensor core especializadas.
 * Em sm_61, emulamos com warp-level GEMM usando CUDA cores.
 *
 * @param A Matriz A em shared memory (M x K)
 * @param B Matriz B em shared memory (K x N)
 * @param C Matriz acumuladora (M x N)
 * @param M Dimensão M
 * @param K Dimensão K
 * @param N Dimensão N
 * @param warp_id Warp ID
 * @param lane_id Lane ID
 */
__device__ void fa_emulate_wgmma(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N,
    int warp_id,
    int lane_id
) {
    int warp_row = warp_id / FA4_REG_BLOCKING_M;
    int warp_col = warp_id % FA4_REG_BLOCKING_N;

    int tile_m = M / FA4_REG_BLOCKING_M;
    int tile_n = N / FA4_REG_BLOCKING_N;

    int thread_m = lane_id / 4;
    int thread_n = lane_id % 4;

    float accum = 0.0f;

    for (int k = 0; k < K; k++) {
        float a_val = A[(warp_row * tile_m + thread_m) * K + k];
        float b_val = B[k * N + (warp_col * tile_n + thread_n)];
        accum += a_val * b_val;
    }

    int c_idx = (warp_row * tile_m + thread_m) * N + (warp_col * tile_n + thread_n);
    C[c_idx] = accum;
}

/**
 * Inicializa estado do pipeline assíncrono.
 */
__device__ __forceinline__ void fa_pipeline_init(FA4PipelineState* state) {
    state->producer_stage = 0;
    state->consumer_stage = 0;
    state->pending_count = 0;
    for (int i = 0; i < FA4_PIPELINE_STAGES; i++) {
        state->stage_ready[i] = false;
    }
}

/**
 * Producer stage do pipeline assíncrono.
 * Faz prefetch de dados para shared memory.
 */
__device__ __forceinline__ void fa_pipeline_producer(
    FA4PipelineState* state,
    float* smem_buffer,
    const float* gmem_src,
    int tile_size,
    int stride,
    int offset
) {
    int next_stage = (state->producer_stage + 1) % FA4_PIPELINE_STAGES;

    int tx = threadIdx.x;
    if (tx < tile_size) {
        int gmem_idx = offset + tx;
        int smem_idx = state->producer_stage * tile_size + tx;
        smem_buffer[smem_idx] = gmem_src[gmem_idx];
    }

    __syncthreads();

    state->stage_ready[state->producer_stage] = true;
    state->producer_stage = next_stage;
    state->pending_count++;
}

/**
 * Consumer stage do pipeline assíncrono.
 * Processa dados da shared memory.
 */
__device__ __forceinline__ void fa_pipeline_consumer(
    FA4PipelineState* state,
    const float* smem_buffer,
    float* result,
    int tile_size
) {
    while (!state->stage_ready[state->consumer_stage]) {
        __syncthreads();
    }

    int tx = threadIdx.x;
    if (tx < tile_size) {
        result[tx] = smem_buffer[state->consumer_stage * tile_size + tx];
    }

    __syncthreads();

    state->stage_ready[state->consumer_stage] = false;
    state->consumer_stage = (state->consumer_stage + 1) % FA4_PIPELINE_STAGES;
    state->pending_count--;
}

/**
 * Aplica máscara causal otimizada para sm_61.
 * Usa warp shuffles para eficiência.
 */
__device__ __forceinline__ float fa_apply_causal_mask(
    float score,
    int q_idx,
    int k_idx,
    bool causal
) {
    if (!causal) return score;

    if (k_idx > q_idx) {
        return FA_NEG_INF;
    }
    return score;
}

/**
 * Aplica sliding window attention.
 * Restringe atenção para uma janela deslizante.
 */
__device__ __forceinline__ float fa_apply_sliding_window_mask(
    float score,
    int q_idx,
    int k_idx,
    int window_size
) {
    if (k_idx < q_idx - window_size || k_idx > q_idx) {
        return FA_NEG_INF;
    }
    return score;
}

/**
 * Verifica se bloco é esparsos (block-sparse pattern).
 */
__device__ __forceinline__ bool fa_is_block_sparse(
    int block_m,
    int block_n,
    int sparsity_pattern
) {
    switch (sparsity_pattern) {
        case 1:  // Diagonal
            return block_m != block_n;
        case 2:  // Block diagonal width 2
            return (block_n < block_m - 1) || (block_n > block_m);
        case 3:  // Strided
            return (block_m + block_n) % 2 != 0;
        default:  // Dense
            return false;
    }
}

/**
 * Otimiza acesso à shared memory para evitar bank conflicts.
 * Usa padding e stride otimizado.
 */
__device__ __forceinline__ float fa_smem_load_optimized(
    const float* smem,
    int row,
    int col,
    int stride
) {
    int padded_col = col + (col / FA4_SMEM_BANK_SIZE);
    return smem[row * stride + padded_col];
}

/**
 * Armazena em shared memory com otimização de banking.
 */
__device__ __forceinline__ void fa_smem_store_optimized(
    float* smem,
    int row,
    int col,
    int stride,
    float value
) {
    int padded_col = col + (col / FA4_SMEM_BANK_SIZE);
    smem[row * stride + padded_col] = value;
}

/* ============================================================================
 * FUNÇÕES DE PIPELINE ASSÍNCRONO - VERSÕES POR NÍVEL
 * ============================================================================ */

/**
 * Pipeline assíncrono - Versão BÁSICA (V1)
 * 2 estágios, sem overlap
 */
__device__ __forceinline__ void fa_pipeline_basic_init(FA4PipelineState* state) {
    state->producer_stage = 0;
    state->consumer_stage = 0;
    state->pending_count = 0;
    state->stage_ready[0] = true;
    state->stage_ready[1] = false;
}

__device__ __forceinline__ void fa_pipeline_basic_producer(
    FA4PipelineState* state,
    float* smem_buffer,
    const float* gmem_src,
    int tile_size,
    int offset
) {
    int stage = state->producer_stage;
    int tx = threadIdx.x;

    if (tx < tile_size) {
        smem_buffer[state->consumer_stage * tile_size + tx] = gmem_src[offset + tx];
    }

    __syncthreads();
    state->stage_ready[stage] = true;
    state->producer_stage = (state->producer_stage + 1) % 2;
}

__device__ __forceinline__ void fa_pipeline_basic_consumer(
    FA4PipelineState* state,
    const float* smem_buffer,
    float* result,
    int tile_size
) {
    int stage = state->consumer_stage;
    while (!state->stage_ready[stage]) {
        __syncthreads();
    }

    int tx = threadIdx.x;
    if (tx < tile_size) {
        result[tx] = smem_buffer[state->consumer_stage * tile_size + tx];
    }

    __syncthreads();
    state->stage_ready[stage] = false;
    state->consumer_stage = (state->consumer_stage + 1) % 2;
}

/**
 * Pipeline assíncrono - Versão OTIMIZADA (V2)
 * 3 estágios, double buffering
 */
__device__ __forceinline__ void fa_pipeline_optimized_init(FA4PipelineState* state) {
    state->producer_stage = 0;
    state->consumer_stage = 0;
    state->pending_count = 0;
    for (int i = 0; i < 3; i++) {
        state->stage_ready[i] = (i == 0);
    }
}

__device__ __forceinline__ void fa_pipeline_optimized_producer(
    FA4PipelineState* state,
    float* smem_buffer,
    const float* gmem_src,
    int tile_size,
    int offset
) {
    int stage = state->producer_stage;
    int tx = threadIdx.x;

    // Prefetch assíncrono
    if (tx < tile_size) {
        smem_buffer[state->consumer_stage * tile_size + tx] = gmem_src[offset + tx];
    }

    __syncthreads();
    state->stage_ready[stage] = true;
    state->producer_stage = (state->producer_stage + 1) % 3;
    state->pending_count++;
}

__device__ __forceinline__ void fa_pipeline_optimized_consumer(
    FA4PipelineState* state,
    const float* smem_buffer,
    float* result,
    int tile_size
) {
    int stage = state->consumer_stage;
    while (!state->stage_ready[stage]) {
        __syncthreads();
    }

    int tx = threadIdx.x;
    if (tx < tile_size) {
        result[tx] = smem_buffer[state->consumer_stage * tile_size + tx];
    }

    __syncthreads();
    state->stage_ready[stage] = false;
    state->consumer_stage = (state->consumer_stage + 1) % 3;
    state->pending_count--;
}

/**
 * Pipeline assíncrono - Versão AVANÇADA (V3)
 * 4 estágios, triple buffering, overlap total
 */
__device__ __forceinline__ void fa_pipeline_advanced_init(FA4PipelineState* state) {
    state->producer_stage = 0;
    state->consumer_stage = 0;
    state->pending_count = 0;
    for (int i = 0; i < 4; i++) {
        state->stage_ready[i] = (i == 0);
    }
}

__device__ __forceinline__ void fa_pipeline_advanced_producer(
    FA4PipelineState* state,
    float* smem_buffer,
    const float* gmem_src,
    int tile_size,
    int stride,
    int offset,
    int prefetch_offset
) {
    int stage = state->producer_stage;
    int tx = threadIdx.x;

    // Load atual
    if (tx < tile_size) {
        smem_buffer[state->consumer_stage * tile_size + tx] = gmem_src[offset + tx];
    }

    // Prefetch do próximo
    if (tx < tile_size && prefetch_offset > 0) {
        int next_stage = (stage + 1) % 4;
        smem_buffer[next_stage * tile_size + tx] = gmem_src[prefetch_offset + tx];
    }

    __syncthreads();
    state->stage_ready[stage] = true;
    state->producer_stage = (state->producer_stage + 1) % 4;
    state->pending_count++;
}

__device__ __forceinline__ void fa_pipeline_advanced_consumer(
    FA4PipelineState* state,
    const float* smem_buffer,
    float* result,
    int tile_size
) {
    int stage = state->consumer_stage;
    while (!state->stage_ready[stage]) {
        __syncthreads();
    }

    int tx = threadIdx.x;
    if (tx < tile_size) {
        result[tx] = smem_buffer[state->consumer_stage * tile_size + tx];
    }

    __syncthreads();
    state->stage_ready[stage] = false;
    state->consumer_stage = (state->consumer_stage + 1) % 4;
    state->pending_count--;
}

/* ============================================================================
 * FUNÇÕES DE UTILIDADE HOST
 * ============================================================================ */

/**
 * Detecta arquitetura CUDA e seleciona versão ótima automaticamente.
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

    if (compute_capability >= 80) {
        return FLASH_ATTENTION_VERSION_V3;
    } else if (compute_capability >= 75) {
        return FLASH_ATTENTION_VERSION_V2;
    } else {
        return FLASH_ATTENTION_VERSION_V1;
    }
}

/**
 * Obtém string descritiva da versão.
 */
__host__ FA_EXPORT inline const char* fa_get_version_string(int version) {
    switch (version) {
        case FLASH_ATTENTION_VERSION_V1:
            return "Flash Attention V1 (Basic Tiled)";
        case FLASH_ATTENTION_VERSION_V2:
            return "Flash Attention V2 (Optimized Tiling)";
        case FLASH_ATTENTION_VERSION_V3:
            return "Flash Attention V3 (Warp Specialized)";
        case FLASH_ATTENTION_VERSION_V4:
            return "Flash Attention V4 (Hopper/Blackwell Emulated)";
        default:
            return "Unknown Version";
    }
}

/**
 * Calcula shared memory necessária para um kernel.
 */
__host__ __forceinline__ size_t fa_calculate_shared_mem_size(
    int version,
    int tile_size,
    int head_dim,
    int num_tiles
) {
    switch (version) {
        case FLASH_ATTENTION_VERSION_V1:
            return (tile_size * head_dim * 4) * sizeof(float);
        case FLASH_ATTENTION_VERSION_V2:
            return (tile_size * head_dim * 2) * sizeof(float);
        case FLASH_ATTENTION_VERSION_V3:
            return (tile_size * head_dim * 3 + FA_WARP_SIZE * 4) * sizeof(float);
        case FLASH_ATTENTION_VERSION_V4:
            return (tile_size * head_dim * 9 + tile_size * tile_size) * sizeof(float);
        default:
            return (tile_size * head_dim * 3) * sizeof(float);
    }
}

#ifdef __cplusplus
}
#endif
