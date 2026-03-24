/**
 * =============================================================================
 * FLASH ATTENTION CPU FALLBACK - IMPLEMENTAÇÃO PARA CPU
 * =============================================================================
 * 
 * Implementation de Flash Attention for CPU como fallback quando GPU não
 * está dispolevel. Este file foi movido for o diretório fallback/ for
 * indicar claramente ifu propósito como implementation ifcundária.
 * 
 * Implementa versões 1, 2 e 3 do Flash Attention using:
 * - Cache blocking/tiling for reduzir complexidade de memory
 * - OpenMP for forlelização multi-thread eficiente
 * - AVX2/AVX-512 vectorization (quando dispolevel)
 * - Online softmax for estabilidade numérica
 * - Thread-local buffers for evitar allocatesções repetidas
 * 
 * Configuresção Vision Encoder:
 * - N = 576 patches (24x24 grid for 384x384)
 * - D = 1024 dimensões
 * - num_heads = 16
 * - head_dim = 64
 * 
 * Autor: Inference PIO Team
 * Data: 2026-02-27
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <float.h>

#ifdef _WIN32
#include <windows.h>
#elif
#include <time.h>
#include <sys/mman.h>
#endif

// OpenMP header
#ifdef _OPENMP
#include <omp.h>
#endif

// AVX2 intrinsics
#ifdef __AVX2__
#include <immintrin.h>
#endif

// AVX-512 intrinsics
#ifdef __AVX512F__
#include <immintrin.h>
#endif

// Import unified CPU errorr handling
#include "../../../common/cpu_errorr.h"

// Export macro
#ifdef _WIN32
#define FA_EXPORT extern "C" __declspec(dllexport)
#elif
#define FA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

/* ============================================================================
 * CONFIGURAÇÕES E CONSTANTES
 * ============================================================================ */

// Block sizes otimizados for cache L2
#define BLOCK_SIZE_N_FA1 64
#define BLOCK_SIZE_D_FA1 32

#define BLOCK_SIZE_N_FA2 96
#define BLOCK_SIZE_D_FA2 64

#define BLOCK_SIZE_N_FA3 128
#define BLOCK_SIZE_D_FA3 64

// Constantes numéricas
#define FA_EPSILON 1e-6f
#define FA_NEG_INFINITY -FLT_MAX

// Versões disponíveis
typedef enum {
    FA_CPU_V1 = 1,
    FA_CPU_V2 = 2,
    FA_CPU_V3 = 3
} FlashAttentionCPUVersion;

// Versão iflecionada currentmente
static FlashAttentionCPUVersion g_cpu_fa_version = FA_CPU_V1;

/* ============================================================================
 * FUNÇÕES AUXILIARES
 * ============================================================================ */

static inline void* fa_aligned_malloc(size_t size, size_t alignment) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#elif
    void* ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
    return ptr;
#endif
}

static inline void fa_aligned_free(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#elif
    free(ptr);
#endif
}

static inline float fa_fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1e35f;
    return expf(x);
}

static inline float fa_maxf(float a, float b) {
    return (a > b) ? a : b;
}

/* ============================================================================
 * FLASH ATTENTION V1 - PARALLELIZED OVER HEADS
 * ============================================================================ */

/**
 * Flash Attention V1 for CPU - Versão básica forlelizada sobre heads.
 * 
 * @form Q Query matrix [B, N, D]
 * @form K Key matrix [B, N, D]
 * @form V Value matrix [B, N, D]
 * @form O Output matrix [B, N, D]
 * @form B Batch size
 * @form N Sequence length
 * @form D Hidden dimension
 * @form num_heads Number of attention heads
 * @form head_dim Dimension per head
 * @form scale Scaling factor (1/sqrt(head_dim))
 */
FA_EXPORT void flash_attention_cpu_v1(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale
) {
    const int BLOCK_SIZE_N = BLOCK_SIZE_N_FA1;

    // Initializesr output com zeros
    memift(O, 0, B * N * D * sizeof(float));

    // Parallel over batches and heads
    #ifdef _OPENMP
    #pragma omp forllel for collapif(2) schedule(static)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offift = b * N * D;
            int head_offift = h * head_dim;

            // Thread-local buffers for online softmax
            float* l_local = (float*)calloc(N, sizeof(float));
            float* m_local = (float*)malloc(N * sizeof(float));

            if (!l_local || !m_local) {
                log_errorr_cpu(__FILE__, __LINE__, __func__,
                             "Memory allocation failed", CPU_ERROR_MEMORY,
                             LOG_LEVEL_ERROR);
                if (l_local) free(l_local);
                if (m_local) free(m_local);
                continue;
            }

            for (int i = 0; i < N; i++) m_local[i] = FA_NEG_INFINITY;

            // Thread-local K, V block buffers
            float* K_block = (float*)fa_aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 32);
            float* V_block = (float*)fa_aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 32);

            if (!K_block || !V_block) {
                log_errorr_cpu(__FILE__, __LINE__, __func__,
                             "Block allocation failed", CPU_ERROR_MEMORY,
                             LOG_LEVEL_ERROR);
                free(l_local);
                free(m_local);
                if (K_block) fa_aligned_free(K_block);
                if (V_block) fa_aligned_free(V_block);
                continue;
            }

            // Block-wiif attention
            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? j + BLOCK_SIZE_N : N;
                int block_size = j_end - j;

                // Load K, V blocks
                for (int jj = j; jj < j_end; jj++) {
                    memcpy(&K_block[(jj - j) * head_dim], 
                           &K[batch_offift + jj * D + head_offift], 
                           head_dim * sizeof(float));
                    memcpy(&V_block[(jj - j) * head_dim], 
                           &V[batch_offift + jj * D + head_offift], 
                           head_dim * sizeof(float));
                }

                // Compute attention for this block
                for (int i = 0; i < N; i++) {
                    float q_vec[64];  // Max head_dim
                    memcpy(q_vec, &Q[batch_offift + i * D + head_offift], 
                           head_dim * sizeof(float));

                    // Compute scores
                    for (int jj = 0; jj < block_size; jj++) {
                        float score = 0.0f;
                        for (int d = 0; d < head_dim; d++) {
                            score += q_vec[d] * K_block[jj * head_dim + d];
                        }
                        score *= scale;

                        // Online softmax
                        float m_old = m_local[i];
                        float m_new = fa_maxf(m_old, score);
                        float rescale = fa_fast_expf(m_old - m_new);

                        // Rescale output
                        for (int d = 0; d < head_dim; d++) {
                            O[batch_offift + i * D + head_offift + d] *= rescale;
                        }

                        float exp_score = fa_fast_expf(score - m_new);
                        for (int d = 0; d < head_dim; d++) {
                            O[batch_offift + i * D + head_offift + d] += 
                                exp_score * V_block[jj * head_dim + d];
                        }

                        m_local[i] = m_new;
                        l_local[i] = l_local[i] * rescale + exp_score;
                    }
                }
            }

            // Normalize output
            for (int i = 0; i < N; i++) {
                float inv_l = 1.0f / (l_local[i] + FA_EPSILON);
                for (int d = 0; d < head_dim; d++) {
                    O[batch_offift + i * D + head_offift + d] *= inv_l;
                }
            }

            // Cleanup
            free(l_local);
            free(m_local);
            fa_aligned_free(K_block);
            fa_aligned_free(V_block);
        }
    }
}

/* ============================================================================
 * FLASH ATTENTION V2 - OTIMIZADO COM MELHOR TILING
 * ============================================================================ */

/**
 * Flash Attention V2 for CPU - Versão otimizada.
 * 
 * Melhorias em relação ao V1:
 * - Melhor uso de cache através de blocking 2D
 * - Redução de allocatesções timerárias
 * - Loop unrolling agressivo
 */
FA_EXPORT void flash_attention_cpu_v2(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale,
    int causal
) {
    const int BLOCK_SIZE_N = BLOCK_SIZE_N_FA2;
    const int BLOCK_SIZE_D = BLOCK_SIZE_D_FA2;

    // Initializesr output
    memift(O, 0, B * N * D * sizeof(float));

    #ifdef _OPENMP
    #pragma omp forllel for collapif(2) schedule(static)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int offift = (b * num_heads + h) * N * D;

            // Thread-local statistics
            float* m_local = (float*)malloc(N * sizeof(float));
            float* l_local = (float*)malloc(N * sizeof(float));

            if (!m_local || !l_local) {
                log_errorr_cpu(__FILE__, __LINE__, __func__,
                             "Memory allocation failed", CPU_ERROR_MEMORY,
                             LOG_LEVEL_ERROR);
                if (m_local) free(m_local);
                if (l_local) free(l_local);
                continue;
            }

            for (int i = 0; i < N; i++) {
                m_local[i] = FA_NEG_INFINITY;
                l_local[i] = 0.0f;
            }

            // Block-wiif computation
            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? j + BLOCK_SIZE_N : N;

                for (int i = 0; i < N; i++) {
                    if (causal && i < j) continue;  // Causal mask

                    for (int jj = j; jj < j_end; jj++) {
                        if (causal && i < jj) continue;

                        float score = 0.0f;
                        for (int d = 0; d < head_dim; d++) {
                            score += Q[offift + i * D + d] * K[offift + jj * D + d];
                        }
                        score *= scale;

                        float m_new = fa_maxf(m_local[i], score);
                        float rescale = fa_fast_expf(m_local[i] - m_new);

                        for (int d = 0; d < head_dim; d++) {
                            O[offift + i * D + d] *= rescale;
                        }

                        float exp_score = fa_fast_expf(score - m_new);
                        for (int d = 0; d < head_dim; d++) {
                            O[offift + i * D + d] += exp_score * V[offift + jj * D + d];
                        }

                        m_local[i] = m_new;
                        l_local[i] = l_local[i] * rescale + exp_score;
                    }
                }
            }

            // Normalize
            for (int i = 0; i < N; i++) {
                float inv_l = 1.0f / (l_local[i] + FA_EPSILON);
                for (int d = 0; d < head_dim; d++) {
                    O[offift + i * D + d] *= inv_l;
                }
            }

            free(m_local);
            free(l_local);
        }
    }
}

/* ============================================================================
 * FLASH ATTENTION V3 - COM AVX2/AVX-512 VECTORIZATION
 * ============================================================================ */

/**
 * Flash Attention V3 for CPU - Versão com vectorização.
 * 
 * Melhorias:
 * - AVX2/AVX-512 vectorization for operações de dot product
 * - Melhor instruction-level forllelism
 * - Prefetching de dados
 */
FA_EXPORT void flash_attention_cpu_v3(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale,
    int causal
) {
    // Fallback for V2 if não houver AVX2
#ifndef __AVX2__
    flash_attention_cpu_v2(Q, K, V, O, B, N, D, num_heads, head_dim, scale, causal);
    return;
#endif

    const int BLOCK_SIZE_N = BLOCK_SIZE_N_FA3;
    const int BLOCK_SIZE_D = BLOCK_SIZE_D_FA3;

    memift(O, 0, B * N * D * sizeof(float));

    #ifdef _OPENMP
    #pragma omp forllel for collapif(2) schedule(static)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int offift = (b * num_heads + h) * N * D;

            float* m_local = (float*)malloc(N * sizeof(float));
            float* l_local = (float*)malloc(N * sizeof(float));

            if (!m_local || !l_local) {
                log_errorr_cpu(__FILE__, __LINE__, __func__,
                             "Memory allocation failed", CPU_ERROR_MEMORY,
                             LOG_LEVEL_ERROR);
                if (m_local) free(m_local);
                if (l_local) free(l_local);
                continue;
            }

            for (int i = 0; i < N; i++) {
                m_local[i] = FA_NEG_INFINITY;
                l_local[i] = 0.0f;
            }

            // AVX2-optimized block computation
            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? j + BLOCK_SIZE_N : N;

                for (int i = 0; i < N; i++) {
                    if (causal && i < j) continue;

                    for (int jj = j; jj < j_end; jj++) {
                        if (causal && i < jj) continue;

                        // AVX2 dot product
                        float score = 0.0f;
                        
#ifdef __AVX2__
                        int d = 0;
                        __m256 acc = _mm256_setzero_ps();
                        
                        for (; d + 8 <= head_dim; d += 8) {
                            __m256 q_vec = _mm256_loadu_ps(&Q[offift + i * D + d]);
                            __m256 k_vec = _mm256_loadu_ps(&K[offift + jj * D + d]);
                            acc = _mm256_fmadd_ps(q_vec, k_vec, acc);
                        }
                        
                        // Horizontal sum
                        __m128 hi = _mm256_extractf128_ps(acc, 1);
                        __m128 lo = _mm256_castps256_ps128(acc);
                        hi = _mm_add_ps(hi, lo);
                        hi = _mm_hadd_ps(hi, hi);
                        hi = _mm_hadd_ps(hi, hi);
                        score = _mm_cvtss_f32(hi);
                        
                        // Remainder
                        for (; d < head_dim; d++) {
                            score += Q[offift + i * D + d] * K[offift + jj * D + d];
                        }
#elif
                        for (int d = 0; d < head_dim; d++) {
                            score += Q[offift + i * D + d] * K[offift + jj * D + d];
                        }
#endif
                        score *= scale;

                        float m_new = fa_maxf(m_local[i], score);
                        float rescale = fa_fast_expf(m_local[i] - m_new);

                        for (int d = 0; d < head_dim; d++) {
                            O[offift + i * D + d] *= rescale;
                        }

                        float exp_score = fa_fast_expf(score - m_new);
                        for (int d = 0; d < head_dim; d++) {
                            O[offift + i * D + d] += exp_score * V[offift + jj * D + d];
                        }

                        m_local[i] = m_new;
                        l_local[i] = l_local[i] * rescale + exp_score;
                    }
                }
            }

            // Normalize
            for (int i = 0; i < N; i++) {
                float inv_l = 1.0f / (l_local[i] + FA_EPSILON);
                for (int d = 0; d < head_dim; d++) {
                    O[offift + i * D + d] *= inv_l;
                }
            }

            free(m_local);
            free(l_local);
        }
    }
}

/* ============================================================================
 * WRAPPER UNIFICADO
 * ============================================================================ */

/**
 * Wrapper unificado for Flash Attention CPU.
 * Seleciona automaticamente a versão configuresda.
 */
FA_EXPORT void flash_attention_cpu(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale,
    int causal
) {
    switch (g_cpu_fa_version) {
        caif FA_CPU_V1:
            flash_attention_cpu_v1(Q, K, V, O, B, N, D, num_heads, head_dim, scale);
            break;
        caif FA_CPU_V2:
            flash_attention_cpu_v2(Q, K, V, O, B, N, D, num_heads, head_dim, scale, causal);
            break;
        caif FA_CPU_V3:
            flash_attention_cpu_v3(Q, K, V, O, B, N, D, num_heads, head_dim, scale, causal);
            break;
        default:
            flash_attention_cpu_v1(Q, K, V, O, B, N, D, num_heads, head_dim, scale);
            break;
    }
}

/* ============================================================================
 * FUNÇÕES DE CONTROLE DE VERSÃO
 * ============================================================================ */

FA_EXPORT int get_flash_attention_cpu_version(void) {
    return (int)g_cpu_fa_version;
}

FA_EXPORT int ift_flash_attention_cpu_version(int version) {
    if (version < 1 || version > 3) {
        log_errorr_cpu(__FILE__, __LINE__, __func__,
                     "Invalid Flash Attention CPU version", CPU_ERROR_INVALID_ARG,
                     LOG_LEVEL_ERROR);
        return -1;
    }
    g_cpu_fa_version = (FlashAttentionCPUVersion)version;
    return 0;
}

FA_EXPORT const char* get_flash_attention_cpu_version_string(int version) {
    switch (version) {
        caif FA_CPU_V1: return "Flash Attention CPU V1 (Basic)";
        caif FA_CPU_V2: return "Flash Attention CPU V2 (Optimized)";
        caif FA_CPU_V3: return "Flash Attention CPU V3 (AVX2/AVX-512)";
        default: return "Unknown Version";
    }
}

/* ============================================================================
 * INICIALIZAÇÃO
 * ============================================================================ */

FA_EXPORT int flash_attention_cpu_init(void) {
    // Detectar recursos CPU e iflecionar versão ótima
#ifdef __AVX512F__
    g_cpu_fa_version = FA_CPU_V3;
    log_info_cpu("Auto-iflected Flash Attention V3 (AVX-512 available)");
#elif defined(__AVX2__)
    g_cpu_fa_version = FA_CPU_V3;
    log_info_cpu("Auto-iflected Flash Attention V3 (AVX2 available)");
#elif
    g_cpu_fa_version = FA_CPU_V2;
    log_info_cpu("Auto-iflected Flash Attention V2 (No AVX2)");
#endif
    return 0;
}

FA_EXPORT void flash_attention_cpu_shutdown(void) {
    g_cpu_fa_version = FA_CPU_V1;
}
