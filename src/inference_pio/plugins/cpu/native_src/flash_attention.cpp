/**
 * =============================================================================
 * FLASH ATTENTION 1, 2, 3 - CPU Implementation with OpenMP (OPTIMIZED)
 * =============================================================================
 *
 * Implementation altamente otimizada de Flash Attention para CPU usando:
 * - Cache blocking/tiling para reduzir complexidade de O(N²) para O(N)
 * - OpenMP para paralelização multi-thread eficiente
 * - AVX2/AVX-512 vectorization (quando disponível)
 * - Online softmax para estabilidade numérica
 * - Thread-local buffers para evitar allocatesções repetidas
 * - Loop unrolling agressivo
 *
 * Configuresção Vision Encoder:
 * - N = 576 patches (24x24 grid para 384x384)
 * - D = 1024 dimensões
 * - num_heads = 16
 * - head_dim = 64
 *
 * Autor: Custom Implementation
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
#else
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

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// CONFIGURAÇÕES E CONSTANTES
// ============================================================================

// Block sizes otimizados para cache L2
#define BLOCK_SIZE_N_FA1 64
#define BLOCK_SIZE_D_FA1 32

#define BLOCK_SIZE_N_FA2 96
#define BLOCK_SIZE_D_FA2 64

#define BLOCK_SIZE_N_FA3 128
#define BLOCK_SIZE_D_FA3 64

// Constantes numéricas
#define EPSILON 1e-6f
#define NEG_INFINITY -FLT_MAX

// ============================================================================
// FUNÇÕES AUXILIARES
// ============================================================================

static inline void* aligned_malloc(size_t size, size_t alignment) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void* ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
    return ptr;
#endif
}

static inline void aligned_free(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1e35f;
    return expf(x);
}

static inline float fast_maxf(float a, float b) {
    return (a > b) ? a : b;
}

// ============================================================================
// FLASH ATTENTION 1 - PARALLELIZED OVER HEADS
// ============================================================================

EXPORT void flash_attention_1(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale
) {
    const int BLOCK_SIZE_N = BLOCK_SIZE_N_FA1;

    // Initializesr output com zeros
    memset(O, 0, B * N * D * sizeof(float));

    // Parallel over batches and heads
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offset = b * N * D;
            int head_offset = h * head_dim;

            // Thread-local buffers for online softmax
            float* l_local = (float*)calloc(N, sizeof(float));
            float* m_local = (float*)malloc(N * sizeof(float));
            float* K_block = NULL;
            float* V_block = NULL;

            // CRITICAL FIX: Unified cleanup with goto to prevent memory leak
            if (!l_local || !m_local) {
                goto cleanup_fa1;
            }

            for (int i = 0; i < N; i++) m_local[i] = NEG_INFINITY;

            // Thread-local K, V block buffers
            K_block = (float*)malloc(BLOCK_SIZE_N * head_dim * sizeof(float));
            V_block = (float*)malloc(BLOCK_SIZE_N * head_dim * sizeof(float));

            if (!K_block || !V_block) {
                goto cleanup_fa1;
            }

            // Tiled attention
            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;
                int block_j_size = j_end - j;

                // Load K, V blocks
                for (int bj = j; bj < j_end; bj++) {
                    int src_offset = batch_offset + bj * D + head_offset;
                    int dst_offset = (bj - j) * head_dim;
                    memcpy(&K_block[dst_offset], &K[src_offset], head_dim * sizeof(float));
                    memcpy(&V_block[dst_offset], &V[src_offset], head_dim * sizeof(float));
                }

                // Process Q blocks
                for (int i = 0; i < N; i += BLOCK_SIZE_N) {
                    int i_end = (i + BLOCK_SIZE_N < N) ? (i + BLOCK_SIZE_N) : N;

                    for (int bi = i; bi < i_end; bi++) {
                        int q_offset = batch_offset + bi * D + head_offset;
                        int o_offset = batch_offset + bi * D + head_offset;

                        float row_max = m_local[bi];
                        float row_sum = l_local[bi];

                        for (int bj = j; bj < j_end; bj++) {
                            // Dot product Q @ K with loop unrolling
                            float score = 0.0f;
                            int k_offset = (bj - j) * head_dim;

                            int d = 0;
                            for (; d < head_dim - 7; d += 8) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                                score += Q[q_offset + d + 1] * K_block[k_offset + d + 1];
                                score += Q[q_offset + d + 2] * K_block[k_offset + d + 2];
                                score += Q[q_offset + d + 3] * K_block[k_offset + d + 3];
                                score += Q[q_offset + d + 4] * K_block[k_offset + d + 4];
                                score += Q[q_offset + d + 5] * K_block[k_offset + d + 5];
                                score += Q[q_offset + d + 6] * K_block[k_offset + d + 6];
                                score += Q[q_offset + d + 7] * K_block[k_offset + d + 7];
                            }
                            for (; d < head_dim; d++) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                            }
                            score *= scale;

                            // Online softmax
                            float old_max = row_max;
                            float new_max = fast_maxf(old_max, score);
                            float exp_factor, exp_score;

                            if (old_max == NEG_INFINITY) {
                                exp_factor = 0.0f;
                                exp_score = fast_expf(score - new_max);
                            } else {
                                exp_factor = fast_expf(old_max - new_max);
                                exp_score = fast_expf(score - new_max);
                            }
                            
                            // Update output with loop unrolling
                            int d2 = 0;
                            for (; d2 < head_dim - 7; d2 += 8) {
                                O[o_offset + d2] = exp_factor * O[o_offset + d2] + exp_score * V_block[k_offset + d2];
                                O[o_offset + d2 + 1] = exp_factor * O[o_offset + d2 + 1] + exp_score * V_block[k_offset + d2 + 1];
                                O[o_offset + d2 + 2] = exp_factor * O[o_offset + d2 + 2] + exp_score * V_block[k_offset + d2 + 2];
                                O[o_offset + d2 + 3] = exp_factor * O[o_offset + d2 + 3] + exp_score * V_block[k_offset + d2 + 3];
                                O[o_offset + d2 + 4] = exp_factor * O[o_offset + d2 + 4] + exp_score * V_block[k_offset + d2 + 4];
                                O[o_offset + d2 + 5] = exp_factor * O[o_offset + d2 + 5] + exp_score * V_block[k_offset + d2 + 5];
                                O[o_offset + d2 + 6] = exp_factor * O[o_offset + d2 + 6] + exp_score * V_block[k_offset + d2 + 6];
                                O[o_offset + d2 + 7] = exp_factor * O[o_offset + d2 + 7] + exp_score * V_block[k_offset + d2 + 7];
                            }
                            for (; d2 < head_dim; d2++) {
                                O[o_offset + d2] = exp_factor * O[o_offset + d2] + exp_score * V_block[k_offset + d2];
                            }
                            
                            row_sum = exp_factor * row_sum + exp_score;
                            row_max = new_max;
                        }
                        
                        m_local[bi] = row_max;
                        l_local[bi] = row_sum;
                    }
                }
            }
            
            // Normalize output
            for (int i = 0; i < N; i++) {
                float inv_sum = 1.0f / (l_local[i] + EPSILON);
                int o_offset = batch_offset + i * D + head_offset;
                for (int d = 0; d < head_dim; d++) {
                    O[o_offset + d] *= inv_sum;
                }
            }

        cleanup_fa1:
            // CRITICAL FIX: Unified cleanup label to prevent memory leak
            if (K_block) free(K_block);
            if (V_block) free(V_block);
            if (l_local) free(l_local);
            if (m_local) free(m_local);
        }
    }
}

// ============================================================================
// FLASH ATTENTION 2 - IMPROVED PARALLELIZATION
// ============================================================================

EXPORT void flash_attention_2(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale
) {
    const int BLOCK_SIZE_N = BLOCK_SIZE_N_FA2;

    // Initializesr output com zeros
    memset(O, 0, B * N * D * sizeof(float));

    // Parallel over batches and heads with dynamic scheduling
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offset = b * N * D;
            int head_offset = h * head_dim;

            // Thread-local buffers
            float* l_local = (float*)calloc(N, sizeof(float));
            float* m_local = (float*)malloc(N * sizeof(float));
            float* K_block = NULL;
            float* V_block = NULL;

            // CRITICAL FIX: Unified cleanup with goto to prevent memory leak
            if (!l_local || !m_local) {
                goto cleanup_fa2;
            }

            for (int i = 0; i < N; i++) m_local[i] = NEG_INFINITY;

            // Aligned block buffers
            K_block = (float*)aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 32);
            V_block = (float*)aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 32);

            if (!K_block || !V_block) {
                goto cleanup_fa2;
            }
            
            // Tiled attention
            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;
                int block_j_size = j_end - j;
                
                // Load K, V blocks
                for (int bj = j; bj < j_end; bj++) {
                    int src_offset = batch_offset + bj * D + head_offset;
                    int dst_offset = (bj - j) * head_dim;
                    memcpy(&K_block[dst_offset], &K[src_offset], head_dim * sizeof(float));
                    memcpy(&V_block[dst_offset], &V[src_offset], head_dim * sizeof(float));
                }
                
                // Process Q blocks
                for (int i = 0; i < N; i += BLOCK_SIZE_N) {
                    int i_end = (i + BLOCK_SIZE_N < N) ? (i + BLOCK_SIZE_N) : N;
                    
                    for (int bi = i; bi < i_end; bi++) {
                        int q_offset = batch_offset + bi * D + head_offset;
                        int o_offset = batch_offset + bi * D + head_offset;
                        
                        float row_max = m_local[bi];
                        float row_sum = l_local[bi];
                        
                        for (int bj = j; bj < j_end; bj++) {
                            float score = 0.0f;
                            int k_offset = (bj - j) * head_dim;
                            
                            // Unrolled dot product
                            int d = 0;
                            for (; d < head_dim - 15; d += 16) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                                score += Q[q_offset + d + 1] * K_block[k_offset + d + 1];
                                score += Q[q_offset + d + 2] * K_block[k_offset + d + 2];
                                score += Q[q_offset + d + 3] * K_block[k_offset + d + 3];
                                score += Q[q_offset + d + 4] * K_block[k_offset + d + 4];
                                score += Q[q_offset + d + 5] * K_block[k_offset + d + 5];
                                score += Q[q_offset + d + 6] * K_block[k_offset + d + 6];
                                score += Q[q_offset + d + 7] * K_block[k_offset + d + 7];
                                score += Q[q_offset + d + 8] * K_block[k_offset + d + 8];
                                score += Q[q_offset + d + 9] * K_block[k_offset + d + 9];
                                score += Q[q_offset + d + 10] * K_block[k_offset + d + 10];
                                score += Q[q_offset + d + 11] * K_block[k_offset + d + 11];
                                score += Q[q_offset + d + 12] * K_block[k_offset + d + 12];
                                score += Q[q_offset + d + 13] * K_block[k_offset + d + 13];
                                score += Q[q_offset + d + 14] * K_block[k_offset + d + 14];
                                score += Q[q_offset + d + 15] * K_block[k_offset + d + 15];
                            }
                            for (; d < head_dim; d++) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                            }
                            score *= scale;
                            
                            // Online softmax
                            float old_max = row_max;
                            float new_max = fast_maxf(old_max, score);
                            float exp_factor, exp_score;
                            
                            if (old_max == NEG_INFINITY) {
                                exp_factor = 0.0f;
                                exp_score = fast_expf(score - new_max);
                            } else {
                                exp_factor = fast_expf(old_max - new_max);
                                exp_score = fast_expf(score - new_max);
                            }
                            
                            // Update output unrolled
                            int d2 = 0;
                            for (; d2 < head_dim - 15; d2 += 16) {
                                O[o_offset + d2] = exp_factor * O[o_offset + d2] + exp_score * V_block[k_offset + d2];
                                O[o_offset + d2 + 1] = exp_factor * O[o_offset + d2 + 1] + exp_score * V_block[k_offset + d2 + 1];
                                O[o_offset + d2 + 2] = exp_factor * O[o_offset + d2 + 2] + exp_score * V_block[k_offset + d2 + 2];
                                O[o_offset + d2 + 3] = exp_factor * O[o_offset + d2 + 3] + exp_score * V_block[k_offset + d2 + 3];
                                O[o_offset + d2 + 4] = exp_factor * O[o_offset + d2 + 4] + exp_score * V_block[k_offset + d2 + 4];
                                O[o_offset + d2 + 5] = exp_factor * O[o_offset + d2 + 5] + exp_score * V_block[k_offset + d2 + 5];
                                O[o_offset + d2 + 6] = exp_factor * O[o_offset + d2 + 6] + exp_score * V_block[k_offset + d2 + 6];
                                O[o_offset + d2 + 7] = exp_factor * O[o_offset + d2 + 7] + exp_score * V_block[k_offset + d2 + 7];
                                O[o_offset + d2 + 8] = exp_factor * O[o_offset + d2 + 8] + exp_score * V_block[k_offset + d2 + 8];
                                O[o_offset + d2 + 9] = exp_factor * O[o_offset + d2 + 9] + exp_score * V_block[k_offset + d2 + 9];
                                O[o_offset + d2 + 10] = exp_factor * O[o_offset + d2 + 10] + exp_score * V_block[k_offset + d2 + 10];
                                O[o_offset + d2 + 11] = exp_factor * O[o_offset + d2 + 11] + exp_score * V_block[k_offset + d2 + 11];
                                O[o_offset + d2 + 12] = exp_factor * O[o_offset + d2 + 12] + exp_score * V_block[k_offset + d2 + 12];
                                O[o_offset + d2 + 13] = exp_factor * O[o_offset + d2 + 13] + exp_score * V_block[k_offset + d2 + 13];
                                O[o_offset + d2 + 14] = exp_factor * O[o_offset + d2 + 14] + exp_score * V_block[k_offset + d2 + 14];
                                O[o_offset + d2 + 15] = exp_factor * O[o_offset + d2 + 15] + exp_score * V_block[k_offset + d2 + 15];
                            }
                            for (; d2 < head_dim; d2++) {
                                O[o_offset + d2] = exp_factor * O[o_offset + d2] + exp_score * V_block[k_offset + d2];
                            }
                            
                            row_sum = exp_factor * row_sum + exp_score;
                            row_max = new_max;
                        }
                        
                        m_local[bi] = row_max;
                        l_local[bi] = row_sum;
                    }
                }
            }
            
            // Normalize
            for (int i = 0; i < N; i++) {
                float inv_sum = 1.0f / (l_local[i] + EPSILON);
                int o_offset = batch_offset + i * D + head_offset;
                for (int d = 0; d < head_dim; d++) {
                    O[o_offset + d] *= inv_sum;
                }
            }

        cleanup_fa2:
            // CRITICAL FIX: Unified cleanup label to prevent memory leak
            if (K_block) aligned_free(K_block);
            if (V_block) aligned_free(V_block);
            if (l_local) free(l_local);
            if (m_local) free(m_local);
        }
    }
}

// ============================================================================
// FLASH ATTENTION 3 - AVX2 OPTIMIZED
// ============================================================================

#ifdef __AVX2__
static void flash_attention_3_avx2(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale
) {
    const int BLOCK_SIZE_N = BLOCK_SIZE_N_FA3;
    
    memset(O, 0, B * N * D * sizeof(float));
    
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offset = b * N * D;
            int head_offset = h * head_dim;
            
            float* l_local = (float*)calloc(N, sizeof(float));
            float* m_local = (float*)malloc(N * sizeof(float));
            if (!l_local || !m_local) continue;
            
            for (int i = 0; i < N; i++) m_local[i] = NEG_INFINITY;
            
            float* K_block = (float*)aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 32);
            float* V_block = (float*)aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 32);
            
            if (!K_block || !V_block) {
                if (K_block) aligned_free(K_block);
                if (V_block) aligned_free(V_block);
                free(l_local);
                free(m_local);
                continue;
            }
            
            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;
                int block_j_size = j_end - j;
                
                // Load K, V with AVX2
                for (int bj = j; bj < j_end; bj++) {
                    int src_offset = batch_offset + bj * D + head_offset;
                    int dst_offset = (bj - j) * head_dim;
                    
                    int d = 0;
                    for (; d < head_dim - 7; d += 8) {
                        __m256 k_vec = _mm256_loadu_ps(&K[src_offset + d]);
                        __m256 v_vec = _mm256_loadu_ps(&V[src_offset + d]);
                        _mm256_storeu_ps(&K_block[dst_offset + d], k_vec);
                        _mm256_storeu_ps(&V_block[dst_offset + d], v_vec);
                    }
                    for (; d < head_dim; d++) {
                        K_block[dst_offset + d] = K[src_offset + d];
                        V_block[dst_offset + d] = V[src_offset + d];
                    }
                }
                
                for (int i = 0; i < N; i += BLOCK_SIZE_N) {
                    int i_end = (i + BLOCK_SIZE_N < N) ? (i + BLOCK_SIZE_N) : N;
                    
                    for (int bi = i; bi < i_end; bi++) {
                        int q_offset = batch_offset + bi * D + head_offset;
                        int o_offset = batch_offset + bi * D + head_offset;
                        
                        float row_max = m_local[bi];
                        float row_sum = l_local[bi];
                        
                        for (int bj = j; bj < j_end; bj++) {
                            float score = 0.0f;
                            int k_offset = (bj - j) * head_dim;
                            
                            // AVX2 dot product with FMA
                            __m256 acc = _mm256_setzero_ps();
                            int d = 0;
                            for (; d < head_dim - 7; d += 8) {
                                __m256 q_vec = _mm256_loadu_ps(&Q[q_offset + d]);
                                __m256 k_vec = _mm256_loadu_ps(&K_block[k_offset + d]);
                                acc = _mm256_fmadd_ps(q_vec, k_vec, acc);
                            }
                            
                            // Horizontal sum
                            __m128 hi = _mm256_extractf128_ps(acc, 1);
                            __m128 lo = _mm256_castps256_ps128(acc);
                            hi = _mm_add_ps(hi, lo);
                            hi = _mm_hadd_ps(hi, hi);
                            hi = _mm_hadd_ps(hi, hi);
                            score = _mm_cvtss_f32(hi);
                            
                            for (; d < head_dim; d++) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                            }
                            score *= scale;
                            
                            float old_max = row_max;
                            float new_max = fast_maxf(old_max, score);
                            float exp_factor, exp_score;
                            
                            if (old_max == NEG_INFINITY) {
                                exp_factor = 0.0f;
                                exp_score = fast_expf(score - new_max);
                            } else {
                                exp_factor = fast_expf(old_max - new_max);
                                exp_score = fast_expf(score - new_max);
                            }
                            
                            // Update output with AVX2
                            __m256 exp_f_vec = _mm256_set1_ps(exp_factor);
                            __m256 exp_s_vec = _mm256_set1_ps(exp_score);
                            
                            int d2 = 0;
                            for (; d2 < head_dim - 7; d2 += 8) {
                                __m256 o_vec = _mm256_loadu_ps(&O[o_offset + d2]);
                                __m256 v_vec = _mm256_loadu_ps(&V_block[k_offset + d2]);
                                __m256 result = _mm256_add_ps(
                                    _mm256_mul_ps(o_vec, exp_f_vec),
                                    _mm256_mul_ps(v_vec, exp_s_vec)
                                );
                                _mm256_storeu_ps(&O[o_offset + d2], result);
                            }
                            for (; d2 < head_dim; d2++) {
                                O[o_offset + d2] = exp_factor * O[o_offset + d2] + exp_score * V_block[k_offset + d2];
                            }
                            
                            row_sum = exp_factor * row_sum + exp_score;
                            row_max = new_max;
                        }
                        
                        m_local[bi] = row_max;
                        l_local[bi] = row_sum;
                    }
                }
            }
            
            // Normalize
            for (int i = 0; i < N; i++) {
                float inv_sum = 1.0f / (l_local[i] + EPSILON);
                int o_offset = batch_offset + i * D + head_offset;
                
                __m256 inv_vec = _mm256_set1_ps(inv_sum);
                int d = 0;
                for (; d < head_dim - 7; d += 8) {
                    __m256 o_vec = _mm256_loadu_ps(&O[o_offset + d]);
                    __m256 result = _mm256_mul_ps(o_vec, inv_vec);
                    _mm256_storeu_ps(&O[o_offset + d], result);
                }
                for (; d < head_dim; d++) {
                    O[o_offset + d] *= inv_sum;
                }
            }
            
            aligned_free(K_block);
            aligned_free(V_block);
            free(l_local);
            free(m_local);
        }
    }
}
#endif

// ============================================================================
// FLASH ATTENTION 3 - AVX-512 OPTIMIZED
// ============================================================================

#ifdef __AVX512F__
static void flash_attention_3_avx512(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale
) {
    const int BLOCK_SIZE_N = BLOCK_SIZE_N_FA3;
    
    memset(O, 0, B * N * D * sizeof(float));
    
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offset = b * N * D;
            int head_offset = h * head_dim;
            
            float* l_local = (float*)calloc(N, sizeof(float));
            float* m_local = (float*)malloc(N * sizeof(float));
            if (!l_local || !m_local) continue;
            
            for (int i = 0; i < N; i++) m_local[i] = NEG_INFINITY;
            
            float* K_block = (float*)aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 64);
            float* V_block = (float*)aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 64);
            
            if (!K_block || !V_block) {
                if (K_block) aligned_free(K_block);
                if (V_block) aligned_free(V_block);
                free(l_local);
                free(m_local);
                continue;
            }
            
            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;
                
                // Load K, V with AVX-512
                for (int bj = j; bj < j_end; bj++) {
                    int src_offset = batch_offset + bj * D + head_offset;
                    int dst_offset = (bj - j) * head_dim;
                    
                    int d = 0;
                    for (; d < head_dim - 15; d += 16) {
                        __m512 k_vec = _mm512_loadu_ps(&K[src_offset + d]);
                        __m512 v_vec = _mm512_loadu_ps(&V[src_offset + d]);
                        _mm512_storeu_ps(&K_block[dst_offset + d], k_vec);
                        _mm512_storeu_ps(&V_block[dst_offset + d], v_vec);
                    }
                    for (; d < head_dim; d++) {
                        K_block[dst_offset + d] = K[src_offset + d];
                        V_block[dst_offset + d] = V[src_offset + d];
                    }
                }
                
                for (int i = 0; i < N; i += BLOCK_SIZE_N) {
                    int i_end = (i + BLOCK_SIZE_N < N) ? (i + BLOCK_SIZE_N) : N;
                    
                    for (int bi = i; bi < i_end; bi++) {
                        int q_offset = batch_offset + bi * D + head_offset;
                        int o_offset = batch_offset + bi * D + head_offset;
                        
                        float row_max = m_local[bi];
                        float row_sum = l_local[bi];
                        
                        for (int bj = j; bj < j_end; bj++) {
                            float score = 0.0f;
                            int k_offset = (bj - j) * head_dim;
                            
                            // AVX-512 dot product with FMA
                            __m512 acc = _mm512_setzero_ps();
                            int d = 0;
                            for (; d < head_dim - 15; d += 16) {
                                __m512 q_vec = _mm512_loadu_ps(&Q[q_offset + d]);
                                __m512 k_vec = _mm512_loadu_ps(&K_block[k_offset + d]);
                                acc = _mm512_fmadd_ps(q_vec, k_vec, acc);
                            }
                            score = _mm512_reduce_add_ps(acc);
                            
                            for (; d < head_dim; d++) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                            }
                            score *= scale;
                            
                            float old_max = row_max;
                            float new_max = fast_maxf(old_max, score);
                            float exp_factor, exp_score;
                            
                            if (old_max == NEG_INFINITY) {
                                exp_factor = 0.0f;
                                exp_score = fast_expf(score - new_max);
                            } else {
                                exp_factor = fast_expf(old_max - new_max);
                                exp_score = fast_expf(score - new_max);
                            }
                            
                            // Update output with AVX-512
                            __m512 exp_f_vec = _mm512_set1_ps(exp_factor);
                            __m512 exp_s_vec = _mm512_set1_ps(exp_score);
                            
                            int d2 = 0;
                            for (; d2 < head_dim - 15; d2 += 16) {
                                __m512 o_vec = _mm512_loadu_ps(&O[o_offset + d2]);
                                __m512 v_vec = _mm512_loadu_ps(&V_block[k_offset + d2]);
                                __m512 result = _mm512_add_ps(
                                    _mm512_mul_ps(o_vec, exp_f_vec),
                                    _mm512_mul_ps(v_vec, exp_s_vec)
                                );
                                _mm512_storeu_ps(&O[o_offset + d2], result);
                            }
                            for (; d2 < head_dim; d2++) {
                                O[o_offset + d2] = exp_factor * O[o_offset + d2] + exp_score * V_block[k_offset + d2];
                            }
                            
                            row_sum = exp_factor * row_sum + exp_score;
                            row_max = new_max;
                        }
                        
                        m_local[bi] = row_max;
                        l_local[bi] = row_sum;
                    }
                }
            }
            
            // Normalize with AVX-512
            for (int i = 0; i < N; i++) {
                float inv_sum = 1.0f / (l_local[i] + EPSILON);
                int o_offset = batch_offset + i * D + head_offset;
                
                __m512 inv_vec = _mm512_set1_ps(inv_sum);
                int d = 0;
                for (; d < head_dim - 15; d += 16) {
                    __m512 o_vec = _mm512_loadu_ps(&O[o_offset + d]);
                    __m512 result = _mm512_mul_ps(o_vec, inv_vec);
                    _mm512_storeu_ps(&O[o_offset + d], result);
                }
                for (; d < head_dim; d++) {
                    O[o_offset + d] *= inv_sum;
                }
            }
            
            aligned_free(K_block);
            aligned_free(V_block);
            free(l_local);
            free(m_local);
        }
    }
}
#endif

// ============================================================================
// FLASH ATTENTION 3 - DISPATCHER
// ============================================================================

EXPORT void flash_attention_3(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale
) {
#ifdef __AVX512F__
    flash_attention_3_avx512(Q, K, V, O, B, N, D, num_heads, head_dim, scale);
#else defined(__AVX2__)
    flash_attention_3_avx2(Q, K, V, O, B, N, D, num_heads, head_dim, scale);
#else
    flash_attention_2(Q, K, V, O, B, N, D, num_heads, head_dim, scale);
#endif
}

// ============================================================================
// FORWARD DECLARATIONS
// ============================================================================

EXPORT void flash_attention(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    int version
);

// ============================================================================
// FLASH ATTENTION WITH QKV PROJECTION
// ============================================================================

EXPORT void flash_attention_with_qkv(
    const float* hidden_states,
    const float* qkv_weight,
    const float* qkv_bias,
    const float* out_weight,
    const float* out_bias,
    float* output,
    int B, int N, int D, int num_heads,
    int version
) {
    int head_dim = D / num_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    
    // Allocate Q, K, V, attn_out
    float* Q = (float*)malloc(B * N * D * sizeof(float));
    float* K = (float*)malloc(B * N * D * sizeof(float));
    float* V = (float*)malloc(B * N * D * sizeof(float));
    float* attn_out = (float*)malloc(B * N * D * sizeof(float));
    
    if (!Q || !K || !V || !attn_out) {
        if (Q) free(Q); if (K) free(K); if (V) free(V); if (attn_out) free(attn_out);
        return;
    }
    
    // QKV Projection
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < N; n++) {
            int in_offset = (b * N + n) * D;
            
            for (int d = 0; d < D; d++) {
                float q_val = qkv_bias[d];
                float k_val = qkv_bias[D + d];
                float v_val = qkv_bias[2 * D + d];
                
                for (int d2 = 0; d2 < D; d2++) {
                    float h = hidden_states[in_offset + d2];
                    q_val += h * qkv_weight[d * D + d2];
                    k_val += h * qkv_weight[(D + d) * D + d2];
                    v_val += h * qkv_weight[(2 * D + d) * D + d2];
                }
                
                Q[in_offset + d] = q_val;
                K[in_offset + d] = k_val;
                V[in_offset + d] = v_val;
            }
        }
    }
    
    // Flash Attention
    flash_attention(Q, K, V, attn_out, B, N, D, num_heads, head_dim, version);
    
    // Output projection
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
    
    free(Q);
    free(K);
    free(V);
    free(attn_out);
}

// ============================================================================
// DISPATCHER AND UTILS
// ============================================================================

typedef void (*flash_attention_func_t)(
    const float*, const float*, const float*, float*,
    int, int, int, int, int, float
);

EXPORT flash_attention_func_t get_flash_attention_function(int version) {
    switch (version) {
        case 1: return flash_attention_1;
        case 2: return flash_attention_2;
        case 3: return flash_attention_3;
        default: return flash_attention_2;
    }
}

EXPORT void flash_attention(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    int version
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    flash_attention_func_t func = get_flash_attention_function(version);
    func(Q, K, V, O, B, N, D, num_heads, head_dim, scale);
}

EXPORT double get_timestamp_us() {
#ifdef _WIN32
    static LARGE_INTEGER frequency;
    static int initialized = 0;
    LARGE_INTEGER counter;
    if (!initialized) { QueryPerformanceFrequency(&frequency); initialized = 1; }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000000.0 / frequency.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000.0 + ts.tv_nsec / 1000.0;
#endif
}

EXPORT const char* get_flash_attention_version() { return "1.0.0"; }

EXPORT const char* get_flash_attention_features() {
#ifdef __AVX512F__
    return "AVX-512, AVX2, OpenMP, Tiling";
#else defined(__AVX2__)
    return "AVX2, OpenMP, Tiling";
#else
    return "OpenMP, Tiling";
#endif
}

EXPORT int get_recommended_version() {
#ifdef __AVX512F__
    return 3;
#else defined(__AVX2__)
    return 3;
#else
    return 2;
#endif
}
