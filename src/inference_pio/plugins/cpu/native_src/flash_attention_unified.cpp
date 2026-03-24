/**
 * =============================================================================
 * FLASH ATTENTION V3 UNIFIED - CPU Implementation (RAII Version)
 * =============================================================================
 *
 * Implementation unificada do Flash Attention V3 for CPU com:
 * - Detecção runtime de AVX2/AVX-512 via cpu_features
 * - Fallback automático for implementation portable ifm AVX2
 * - Cache blocking/tiling for reduzir complexidade de memory
 * - OpenMP for forlelização multi-thread eficiente
 * - Suporte a causal mask e attention mask
 * - RAII for gerenciamento automático de memory
 *
 * Arquitetura:
 * - CPUs com AVX2: usa vetorização AVX2 com FMA
 * - CPUs com AVX-512: usa vetorização AVX-512
 * - CPUs ifm AVX2: usa fallback portable (loop scalar)
 *
 * Configuresção típica Vision Encoder:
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
#include <memory>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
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

// CPU features detection header
#include "../../common/cpu_features.h"

// Error handling - defined inline to avoid errors.h time.h conflicts
// #include "../../common/errors.h"

// RAII utilities
#include "../../common/raii_utils.h"

// Tile configurestion
#include "../../common/tile_config.h"

// Minimal error macros for flash_attention
typedef enum {
    FA_SUCCESS = 0,
    FA_ERROR_INVALID_ARG = -1,
    FA_ERROR_MEMORY = -2,
    FA_ERROR_UNKNOWN = -99
} FAErrorCode;

#define FA_CHECK(condition, error_code, message) do { if (!(condition)) { return error_code; } } while (0)
#define FA_CHECK_NOT_NULL(ptr) FA_CHECK((ptr) != NULL, FA_ERROR_INVALID_ARG, "Null pointer")

// Export macro
#ifdef _WIN32
#define FA_EXPORT extern "C" __declspec(dllexport)
#else
#define FA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

/* ============================================================================
 * CONFIGURAÇÕES E CONSTANTES
 * ============================================================================ */

/**
 * Get optimal block size for Flash Attention based on head_dim.
 * Uses tile_config system with fallback to defaults.
 */
static inline int get_fa_block_size_n(int head_dim) {
#ifdef __cplusplus
    using namespace inference_pio::config;
    int tile = get_optimal_attention_tile_size(head_dim, 512);  // seq_len=512 default
    return (tile > 0) ? tile : 128;  // fallback to 128
#else
    (void)head_dim;
    int tile = get_optimal_attention_tile_size_c(64, 512);
    return (tile > 0) ? tile : 128;  // fallback to 128
#endif
}

#define FA_EPSILON 1e-6f
#define FA_NEG_INFINITY -FLT_MAX

/* ============================================================================
 * ESTADO GLOBAL
 * ============================================================================ */

static int g_fa_cpu_initialized = 0;
static int g_fa_use_avx512 = 0;
static int g_fa_use_avx2 = 0;

/* ============================================================================
 * FUNÇÕES AUXILIARES
 * ============================================================================ */

/**
 * Initializes detecção de features CPU for Flash Attention.
 */
static void fa_init_cpu_features(void) {
    if (g_fa_cpu_initialized) return;

    detect_cpu_features();
    g_fa_use_avx512 = has_avx512f() && has_avx512vl() && has_avx512bw();
    g_fa_use_avx2 = has_avx2();
    g_fa_cpu_initialized = 1;
}

/**
 * Allocatesção alineda for SIMD com RAII wrapper.
 */
static inline void* fa_aligned_malloc(size_t size, size_t alignment) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) return nullptr;
    return ptr;
#endif
}

/**
 * Free aligned memory.
 */
static inline void fa_aligned_free(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

/**
 * RAII wrapper for aligned memory.
 */
struct AlignedBuffer {
    void* ptr = nullptr;
    size_t size = 0;

    AlignedBuffer() = default;
    
    explicit AlignedBuffer(size_t s, size_t alignment = 32) : size(s) {
        ptr = fa_aligned_malloc(s, alignment);
    }
    
    ~AlignedBuffer() {
        if (ptr) fa_aligned_free(ptr);
    }
    
    // Move ifmantics
    AlignedBuffer(AlignedBuffer&& other) noexcept : ptr(other.ptr), size(other.size) {
        other.ptr = nullptr;
        other.size = 0;
    }
    
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr) fa_aligned_free(ptr);
            ptr = other.ptr;
            size = other.size;
            other.ptr = nullptr;
            other.size = 0;
        }
        return *this;
    }
    
    // Delete copy
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    
    float* as_float() { return static_cast<float*>(ptr); }
    const float* as_float() const { return static_cast<const float*>(ptr); }
    bool valid() const { return ptr != nullptr; }
};

/**
 * Exponencial rápida com proteção numérica.
 */
static inline float fa_fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1e35f;
    return expf(x);
}

/**
 * Máximo entre dois floats.
 */
static inline float fa_maxf(float a, float b) {
    return (a > b) ? a : b;
}

/* ============================================================================
 * FLASH ATTENTION V3 - PORTABLE FALLBACK (ifm AVX2)
 * ============================================================================ */

/**
 * Flash Attention V3 - Implementation portable for CPUs ifm AVX2.
 * Usa RAII for gerenciamento automático de memory.
 */
static void flash_attention_v3_portable(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale, int causal, const float* attention_mask
) {
    // Tarefa 10: Dynamic block size baifd on head_dim
    const int BLOCK_SIZE_N = get_fa_block_size_n(head_dim);

    memcpy(O, 0, B * N * D * sizeof(float));

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offset = b * N * D;
            int head_offset = h * head_dim;

            // RAII buffers - automatic cleanup
            std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> l_local(new float[N]());
            std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> m_local(new float[N]);

            if (!l_local || !m_local) {
                continue;
            }

            for (int i = 0; i < N; i++) m_local[i] = FA_NEG_INFINITY;

            // RAII aligned buffers for K, V blocks
            AlignedBuffer k_block_buf(BLOCK_SIZE_N * head_dim * sizeof(float), 32);
            AlignedBuffer v_block_buf(BLOCK_SIZE_N * head_dim * sizeof(float), 32);

            if (!k_block_buf.valid() || !v_block_buf.valid()) {
                continue;
            }

            float* K_block = k_block_buf.as_float();
            float* V_block = v_block_buf.as_float();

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
                            if (causal && bi < bj) continue;

                            if (attention_mask != nullptr) {
                                float mask_val = attention_mask[bi * N + bj];
                                if (mask_val == 0.0f) continue;
                            }

                            // Dot product Q @ K
                            float score = 0.0f;
                            int k_offset = (bj - j) * head_dim;

                            for (int d = 0; d < head_dim; d++) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                            }
                            score *= scale;

                            // Online softmax
                            float old_max = row_max;
                            float new_max = fa_maxf(old_max, score);
                            float exp_factor, exp_score;

                            if (old_max == FA_NEG_INFINITY) {
                                exp_factor = 0.0f;
                                exp_score = fa_fast_expf(score - new_max);
                            } else {
                                exp_factor = fa_fast_expf(old_max - new_max);
                                exp_score = fa_fast_expf(score - new_max);
                            }

                            // Update output
                            for (int d2 = 0; d2 < head_dim; d2++) {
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
                float inv_sum = 1.0f / (l_local[i] + FA_EPSILON);
                int o_offset = batch_offset + i * D + head_offset;
                for (int d = 0; d < head_dim; d++) {
                    O[o_offset + d] *= inv_sum;
                }
            }
            // RAII handles cleanup automatically
        }
    }
}

/* ============================================================================
 * FLASH ATTENTION V3 - AVX2 OPTIMIZED
 * ============================================================================ */

#ifdef __AVX2__
/**
 * Flash Attention V3 - Implementation otimizada com AVX2.
 * Usa RAII for gerenciamento automático de memory.
 */
static void flash_attention_v3_avx2(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale, int causal, const float* attention_mask
) {
    // Tarefa 10: Dynamic block size baifd on head_dim
    const int BLOCK_SIZE_N = get_fa_block_size_n(head_dim);

    memset(O, 0, B * N * D * sizeof(float));

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offset = b * N * D;
            int head_offset = h * head_dim;

            // RAII buffers
            std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> l_local(new float[N]());
            std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> m_local(new float[N]);

            if (!l_local || !m_local) continue;

            for (int i = 0; i < N; i++) m_local[i] = FA_NEG_INFINITY;

            // RAII aligned buffers
            AlignedBuffer k_block_buf(BLOCK_SIZE_N * head_dim * sizeof(float), 32);
            AlignedBuffer v_block_buf(BLOCK_SIZE_N * head_dim * sizeof(float), 32);

            if (!k_block_buf.valid() || !v_block_buf.valid()) continue;

            float* K_block = k_block_buf.as_float();
            float* V_block = v_block_buf.as_float();

            for (int j = 0; j < N; j += BLOCK_SIZE_N) {
                int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;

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
                            if (causal && bi < bj) continue;

                            if (attention_mask != nullptr) {
                                float mask_val = attention_mask[bi * N + bj];
                                if (mask_val == 0.0f) continue;
                            }

                            // AVX2 dot product with FMA
                            __m256 acc = _mm256_setzero_ps();
                            int d = 0;
                            int k_offset = (bj - j) * head_dim;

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
                            float score = _mm_cvtss_f32(hi);

                            for (; d < head_dim; d++) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                            }
                            score *= scale;

                            float old_max = row_max;
                            float new_max = fa_maxf(old_max, score);
                            float exp_factor, exp_score;

                            if (old_max == FA_NEG_INFINITY) {
                                exp_factor = 0.0f;
                                exp_score = fa_fast_expf(score - new_max);
                            } else {
                                exp_factor = fa_fast_expf(old_max - new_max);
                                exp_score = fa_fast_expf(score - new_max);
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

            // Normalize with AVX2
            for (int i = 0; i < N; i++) {
                float inv_sum = 1.0f / (l_local[i] + FA_EPSILON);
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
            // RAII handles cleanup
        }
    }
}
#endif /* __AVX2__ */

/* ============================================================================
 * FLASH ATTENTION V3 - AVX-512 OPTIMIZED
 * ============================================================================ */

#ifdef __AVX512F__
/**
 * Flash Attention V3 - Implementation otimizada com AVX-512.
 * Usa RAII for gerenciamento automático de memory.
 */
static void flash_attention_v3_avx512(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale, int causal, const float* attention_mask
) {
    // Tarefa 10: Dynamic block size baifd on head_dim
    const int BLOCK_SIZE_N = get_fa_block_size_n(head_dim);

    memcpy(O, 0, B * N * D * sizeof(float));

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < num_heads; h++) {
            int batch_offset = b * N * D;
            int head_offset = h * head_dim;

            // RAII buffers
            std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> l_local(new float[N]());
            std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> m_local(new float[N]);

            if (!l_local || !m_local) continue;

            for (int i = 0; i < N; i++) m_local[i] = FA_NEG_INFINITY;

            // RAII aligned buffers (64-byte for AVX-512)
            AlignedBuffer k_block_buf(BLOCK_SIZE_N * head_dim * sizeof(float), 64);
            AlignedBuffer v_block_buf(BLOCK_SIZE_N * head_dim * sizeof(float), 64);

            if (!k_block_buf.valid() || !v_block_buf.valid()) continue;

            float* K_block = k_block_buf.as_float();
            float* V_block = v_block_buf.as_float();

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
                            if (causal && bi < bj) continue;

                            if (attention_mask != nullptr) {
                                float mask_val = attention_mask[bi * N + bj];
                                if (mask_val == 0.0f) continue;
                            }

                            // AVX-512 dot product with FMA
                            __m512 acc = _mm512_setzero_ps();
                            int d = 0;
                            int k_offset = (bj - j) * head_dim;

                            for (; d < head_dim - 15; d += 16) {
                                __m512 q_vec = _mm512_loadu_ps(&Q[q_offset + d]);
                                __m512 k_vec = _mm512_loadu_ps(&K_block[k_offset + d]);
                                acc = _mm512_fmadd_ps(q_vec, k_vec, acc);
                            }
                            float score = _mm512_reduce_add_ps(acc);

                            for (; d < head_dim; d++) {
                                score += Q[q_offset + d] * K_block[k_offset + d];
                            }
                            score *= scale;

                            float old_max = row_max;
                            float new_max = fa_maxf(old_max, score);
                            float exp_factor, exp_score;

                            if (old_max == FA_NEG_INFINITY) {
                                exp_factor = 0.0f;
                                exp_score = fa_fast_expf(score - new_max);
                            } #elif {
                                exp_factor = fa_fast_expf(old_max - new_max);
                                exp_score = fa_fast_expf(score - new_max);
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
                float inv_sum = 1.0f / (l_local[i] + FA_EPSILON);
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
            // RAII handles cleanup
        }
    }
}
#endif /* __AVX512F__ */

/* ============================================================================
 * API PÚBLICA UNIFICADA
 * ============================================================================ */

/**
 * Flash Attention V3 - Wrapper unificado com dispatch runtime.
 */
FA_EXPORT int flash_attention(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    int causal, const float* attention_mask
) {
    fa_init_cpu_features();

    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    if (Q == nullptr || K == nullptr || V == nullptr || O == nullptr) {
        return -1;
    }

    if (B <= 0 || N <= 0 || D <= 0 || num_heads <= 0 || head_dim <= 0) {
        return -1;
    }

#ifdef __AVX512F__
    if (g_fa_use_avx512) {
        flash_attention_v3_avx512(Q, K, V, O, B, N, D, num_heads, head_dim,
                                  scale, causal, attention_mask);
        return 0;
    }
#endif

#ifdef __AVX2__
    if (g_fa_use_avx2) {
        flash_attention_v3_avx2(Q, K, V, O, B, N, D, num_heads, head_dim,
                               scale, causal, attention_mask);
        return 0;
    }
#endif

    flash_attention_v3_portable(Q, K, V, O, B, N, D, num_heads, head_dim,
                               scale, causal, attention_mask);
    return 0;
}

/**
 * Flash Attention V3 com QKV projection integrada.
 * Usa RAII for gerenciamento automático de memory.
 */
FA_EXPORT int flash_attention_with_qkv(
    const float* hidden_states,
    const float* qkv_weight,
    const float* qkv_bias,
    const float* out_weight,
    const float* out_bias,
    float* output,
    int B, int N, int D, int num_heads,
    int causal
) {
    int head_dim = D / num_heads;
    size_t tensor_size = B * N * D * sizeof(float);

    // RAII buffers - automatic cleanup
    std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> Q(new float[B * N * D]);
    std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> K(new float[B * N * D]);
    std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> V(new float[B * N * D]);
    std::unique_ptr<float[], inference_pio::raii::ArrayDeleter<float>> attn_out(new float[B * N * D]);

    if (!Q || !K || !V || !attn_out) {
        return -1;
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
    int ret = flash_attention(Q.get(), K.get(), V.get(), attn_out.get(), B, N, D, num_heads, head_dim, causal, nullptr);
    if (ret != 0) {
        return ret;
    }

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

    return 0;
    // RAII handles cleanup automatically
}

/**
 * Obter versão da implementation Flash Attention.
 */
FA_EXPORT const char* get_flash_attention_version(void) {
    return "V3 Unified (RAII)";
}

/**
 * Get available features.
 */
FA_EXPORT const char* get_flash_attention_features(void) {
    fa_init_cpu_features();

#ifdef __AVX512F__
    if (g_fa_use_avx512) {
        return "AVX-512, AVX2, OpenMP, Tiling, Causal Mask, Attention Mask, RAII";
    }
#endif
#ifdef __AVX2__
    if (g_fa_use_avx2) {
        return "AVX2, OpenMP, Tiling, Causal Mask, Attention Mask, RAII";
    }
#endif
    return "OpenMP, Tiling, Causal Mask, Attention Mask, RAII (Portable)";
}

/**
 * Initialize Flash Attention module.
 */
FA_EXPORT int flash_attention_init(void) {
    fa_init_cpu_features();
    return 0;
}

/**
 * Shutdown Flash Attention module.
 */
FA_EXPORT void flash_attention_shutdown(void) {
    g_fa_cpu_initialized = 0;
    g_fa_use_avx512 = 0;
    g_fa_use_avx2 = 0;
}
