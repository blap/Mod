/**
 * =============================================================================
 * DISTRIBUTED FLASH ATTENTION - Simplified OpenMP Implementation
 * =============================================================================
 *
 * Implementation simplificada de Flash Attention para CPU usando OpenMP.
 *
 * DECISÃO DE DESIGN (Tarefa 11):
 * - Work Stealing Queue foi REMOVIDA
 * - OpenMP com schedule(dynamic) é SUFICIENTE para balanceamento de carga
 * - Redução significativa de complexidade de código
 * - Mesma performance prática para cargas de trabalho típicas
 *
 * Otimizações mantidas:
 * 1. OpenMP parallel for com schedule dinâmico
 * 2. Cache-Aware Data Partitioning
 * 3. AVX2/AVX-512 Vectorization
 * 4. Thread-local buffers para evitar false sharing
 *
 * Otimizações removidas (desnecessárias):
 * - Work Stealing Queue (complexidade > benefício)
 * - Lock-Free Synchronization (OpenMP já gerencia)
 * - NUMA-Aware Allocation (raro ter múltiplos NUMA em consumer)
 *
 * Configuresção Vision Encoder (Qwen3-VL-2B):
 * - 24 transformer blocks
 * - 16 attention heads
 * - N = 576 patches (24x24 grid para 384x384)
 * - D = 1024 dimensões
 * - head_dim = 64
 *
 * Author: Inference PIO Team
 * Date: 2026-02-27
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
#include <intrin.h>
#else
#include <time.h>
#include <sys/mman.h>
#endif

// OpenMP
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

/* ============================================================================
 * CONFIGURAÇÕES E CONSTANTES
 * ============================================================================ */

// Block sizes otimizados para cache L2
#define BLOCK_SIZE_N 128
#define BLOCK_SIZE_D 64

// Cache line size para evitar false sharing
#define CACHE_LINE_SIZE 64

// Constantes numéricas
#define EPSILON 1e-6f
#define NEG_INFINITY -FLT_MAX

// Máximo de threads suportadas
#define MAX_THREADS 64

/* ============================================================================
 * FUNÇÕES AUXILIARES
 * ============================================================================ */

/**
 * Alinhamento de memory para cache line (64 bytes)
 */
static inline void* aligned_malloc(size_t size, size_t alignment) {
#ifdef _WIN32
    (void)alignment;
    return _aligned_malloc(size, 64);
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

/**
 * Fast exponential com proteção numérica
 */
static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1e35f;
    return expf(x);
}

/**
 * Fast max
 */
static inline float fast_maxf(float a, float b) {
    return (a > b) ? a : b;
}

/**
 * High-resolution timer para benchmarking
 */
EXPORT double get_timestamp_us(void) {
#ifdef _WIN32
    static LARGE_INTEGER frequency;
    static int initialized = 0;
    LARGE_INTEGER counter;
    if (!initialized) {
        QueryPerformanceFrequency(&frequency);
        initialized = 1;
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000000.0 / frequency.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000.0 + ts.tv_nsec / 1000.0;
#endif
}

/* ============================================================================
 * FLASH ATTENTION 3 - SINGLE HEAD KERNEL
 * ============================================================================ */

/**
 * Fallback single head attention kernel (sem SIMD)
 *
 * Implementation portable para CPUs sem AVX2.
 * Usa blocking/tiling para eficiência de cache.
 */
static void flash_attention_3_single_head_fallback(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int head_idx, int head_dim,
    float scale,
    float* l_buffer, float* m_buffer, float* K_block, float* V_block
) {
    (void)B;  // Unused in this implementation

    // Initialize local buffers
    for (int i = 0; i < N; i++) {
        m_buffer[i] = NEG_INFINITY;
        l_buffer[i] = 0.0f;
    }

    // Process in blocks
    for (int j = 0; j < N; j += BLOCK_SIZE_N) {
        int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;

        // Load K, V blocks
        for (int bj = j; bj < j_end; bj++) {
            int src_offset = bj * D + head_idx * head_dim;
            int dst_offset = (bj - j) * head_dim;
            memcpy(&K_block[dst_offset], &K[src_offset], head_dim * sizeof(float));
            memcpy(&V_block[dst_offset], &V[src_offset], head_dim * sizeof(float));
        }

        // Process Q blocks
        for (int i = 0; i < N; i += BLOCK_SIZE_N) {
            int i_end = (i + BLOCK_SIZE_N < N) ? (i + BLOCK_SIZE_N) : N;

            for (int bi = i; bi < i_end; bi++) {
                int q_offset = bi * D + head_idx * head_dim;
                int o_offset = bi * D + head_idx * head_dim;

                float row_max = m_buffer[bi];
                float row_sum = l_buffer[bi];

                for (int bj = j; bj < j_end; bj++) {
                    // Dot product
                    float score = 0.0f;
                    int k_offset = (bj - j) * head_dim;

                    for (int d = 0; d < head_dim; d++) {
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

                    // Update output
                    for (int d2 = 0; d2 < head_dim; d2++) {
                        O[o_offset + d2] = exp_factor * O[o_offset + d2] + exp_score * V_block[k_offset + d2];
                    }

                    row_sum = exp_factor * row_sum + exp_score;
                    row_max = new_max;
                }

                m_buffer[bi] = row_max;
                l_buffer[bi] = row_sum;
            }
        }
    }

    // Normalize output
    for (int i = 0; i < N; i++) {
        float inv_sum = 1.0f / (l_buffer[i] + EPSILON);
        int o_offset = i * D + head_idx * head_dim;
        for (int d = 0; d < head_dim; d++) {
            O[o_offset + d] *= inv_sum;
        }
    }
}

#ifdef __AVX2__
/**
 * AVX2 optimized single head attention kernel
 *
 * Usa instruções AVX2 com FMA para máxima performance.
 * Processes 8 floats por ciclo com vetorização.
 */
static void flash_attention_3_single_head_avx2(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int head_idx, int head_dim,
    float scale,
    float* l_buffer, float* m_buffer, float* K_block, float* V_block
) {
    (void)B;  // Unused in this implementation

    // Initialize local buffers
    for (int i = 0; i < N; i++) {
        m_buffer[i] = NEG_INFINITY;
        l_buffer[i] = 0.0f;
    }

    // Process in blocks
    for (int j = 0; j < N; j += BLOCK_SIZE_N) {
        int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;

        // Load K, V blocks with AVX2
        for (int bj = j; bj < j_end; bj++) {
            int src_offset = bj * D + head_idx * head_dim;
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

        // Process Q blocks
        for (int i = 0; i < N; i += BLOCK_SIZE_N) {
            int i_end = (i + BLOCK_SIZE_N < N) ? (i + BLOCK_SIZE_N) : N;

            for (int bi = i; bi < i_end; bi++) {
                int q_offset = bi * D + head_idx * head_dim;
                int o_offset = bi * D + head_idx * head_dim;

                float row_max = m_buffer[bi];
                float row_sum = l_buffer[bi];

                for (int bj = j; bj < j_end; bj++) {
                    // AVX2 dot product with FMA
                    __m256 acc = _mm256_setzero_ps();
                    int k_offset = (bj - j) * head_dim;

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
                    float score = _mm_cvtss_f32(hi);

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

                m_buffer[bi] = row_max;
                l_buffer[bi] = row_sum;
            }
        }
    }

    // Normalize output with AVX2
    for (int i = 0; i < N; i++) {
        float inv_sum = 1.0f / (l_buffer[i] + EPSILON);
        int o_offset = i * D + head_idx * head_dim;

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
}
#endif /* __AVX2__ */

#ifdef __AVX512F__
/**
 * AVX-512 optimized single head attention kernel
 *
 * Usa instruções AVX-512 para máxima performance.
 * Processes 16 floats por ciclo com vetorização.
 */
static void flash_attention_3_single_head_avx512(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int head_idx, int head_dim,
    float scale,
    float* l_buffer, float* m_buffer, float* K_block, float* V_block
) {
    (void)B;  // Unused in this implementation

    // Initialize local buffers
    for (int i = 0; i < N; i++) {
        m_buffer[i] = NEG_INFINITY;
        l_buffer[i] = 0.0f;
    }

    // Process in blocks
    for (int j = 0; j < N; j += BLOCK_SIZE_N) {
        int j_end = (j + BLOCK_SIZE_N < N) ? (j + BLOCK_SIZE_N) : N;

        // Load K, V blocks with AVX-512
        for (int bj = j; bj < j_end; bj++) {
            int src_offset = bj * D + head_idx * head_dim;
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

        // Process Q blocks
        for (int i = 0; i < N; i += BLOCK_SIZE_N) {
            int i_end = (i + BLOCK_SIZE_N < N) ? (i + BLOCK_SIZE_N) : N;

            for (int bi = i; bi < i_end; bi++) {
                int q_offset = bi * D + head_idx * head_dim;
                int o_offset = bi * D + head_idx * head_dim;

                float row_max = m_buffer[bi];
                float row_sum = l_buffer[bi];

                for (int bj = j; bj < j_end; bj++) {
                    // AVX-512 dot product
                    __m512 acc = _mm512_setzero_ps();
                    int k_offset = (bj - j) * head_dim;

                    int d = 0;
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

                m_buffer[bi] = row_max;
                l_buffer[bi] = row_sum;
            }
        }
    }

    // Normalize output with AVX-512
    for (int i = 0; i < N; i++) {
        float inv_sum = 1.0f / (l_buffer[i] + EPSILON);
        int o_offset = i * D + head_idx * head_dim;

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
}
#endif /* __AVX512F__ */

/**
 * Dispatcher para single head kernel
 *
 * Seleciona automaticamente a implementation baseada nas features da CPU.
 */
static void flash_attention_3_single_head(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int head_idx, int head_dim,
    float scale,
    float* l_buffer, float* m_buffer, float* K_block, float* V_block
) {
#ifdef __AVX512F__
    flash_attention_3_single_head_avx512(
        Q, K, V, O, B, N, D, head_idx, head_dim, scale,
        l_buffer, m_buffer, K_block, V_block
    );
#elif defined(__AVX2__)
    flash_attention_3_single_head_avx2(
        Q, K, V, O, B, N, D, head_idx, head_dim, scale,
        l_buffer, m_buffer, K_block, V_block
    );
#else
    flash_attention_3_single_head_fallback(
        Q, K, V, O, B, N, D, head_idx, head_dim, scale,
        l_buffer, m_buffer, K_block, V_block
    );
#endif
}

/* ============================================================================
 * DISTRIBUTED FLASH ATTENTION - MAIN IMPLEMENTATION
 * ============================================================================ */

/**
 * Distributed Flash Attention - Implementation Simplificada com OpenMP
 *
 * DECISÃO DE DESIGN (Tarefa 11):
 * - Work Stealing Queue foi REMOVIDA
 * - OpenMP com schedule(dynamic, 2) é SUFICIENTE
 * - Cada thread allocates seus próprios buffers (thread-local)
 * - Balanceamento de carga automático via OpenMP
 *
 * Divide heads entre threads usando OpenMP parallel for com
 * schedule dinâmico para balanceamento automático de carga.
 *
 * @param Q Query matrix [B, N, D]
 * @param K Key matrix [B, N, D]
 * @param V Value matrix [B, N, D]
 * @param O Output matrix [B, N, D]
 * @param B Batch size
 * @param N Sequence length
 * @param D Hidden dimension
 * @param num_heads Number of attention heads
 * @param head_dim Dimension per head (D / num_heads)
 * @param scale Scaling factor (1.0 / sqrt(head_dim))
 * @param num_threads Number of threads to use
 */
EXPORT void distributed_flash_attention(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale, int num_threads
) {
    // Limitar número de threads
    if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
    if (num_threads < 1) num_threads = 1;

    // Initializesr output com zeros
    memset((void*)O, 0, B * N * D * sizeof(float));

    // Calculatesr total de heads (batch * heads)
    int total_heads = B * num_heads;

    // CORREÇÃO #1: Mover allocatesção para DENTRO do parallel region (thread-local)
    // Cada thread terá seus próprios buffers para evitar race condition
    #ifdef _OPENMP
    #pragma omp parallel num_threads(num_threads)
    #endif
    {
        // Thread-local buffers - CADA thread tem seus próprios buffers
        // Usar _aligned_malloc no Windows, aligned_alloc no POSIX
        float* l_buffer = NULL;
        float* m_buffer = NULL;
        float* K_block = NULL;
        float* V_block = NULL;
        
#ifdef _WIN32
        l_buffer = (float*)_aligned_malloc(N * sizeof(float), 64);
        m_buffer = (float*)_aligned_malloc(N * sizeof(float), 64);
        K_block = (float*)_aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 64);
        V_block = (float*)_aligned_malloc(BLOCK_SIZE_N * head_dim * sizeof(float), 64);
#else
        l_buffer = (float*)aligned_alloc(64, N * sizeof(float));
        m_buffer = (float*)aligned_alloc(64, N * sizeof(float));
        K_block = (float*)aligned_alloc(64, BLOCK_SIZE_N * head_dim * sizeof(float));
        V_block = (float*)aligned_alloc(64, BLOCK_SIZE_N * head_dim * sizeof(float));
#endif

        // Checksr allocatesção
        int alloc_failed = (!l_buffer || !m_buffer || !K_block || !V_block);

        if (!alloc_failed) {
            // CORREÇÃO #2: Usar #pragma omp for schedule(dynamic, 2)
            // schedule(dynamic, 2) distribui chunks de 2 heads por vez
            // Isso proporciona balanceamento automático de carga
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 2)
            #endif
            for (int global_h = 0; global_h < total_heads; global_h++) {
                int b = global_h / num_heads;
                int h = global_h % num_heads;

                const float* Q_batch = Q + b * N * D;
                const float* K_batch = K + b * N * D;
                const float* V_batch = V + b * N * D;
                float* O_batch = O + b * N * D;

                flash_attention_3_single_head(
                    Q_batch, K_batch, V_batch, O_batch,
                    B, N, D, h, head_dim, scale,
                    l_buffer, m_buffer, K_block, V_block
                );
            }
        }

        // Freesr buffers dentro do parallel region
        if (l_buffer) aligned_free(l_buffer);
        if (m_buffer) aligned_free(m_buffer);
        if (K_block) aligned_free(K_block);
        if (V_block) aligned_free(V_block);
    }
}

/**
 * Distributed Flash Attention com Cache-Aware Partitioning
 *
 * Particiona dados por cache line para evitar false sharing
 * e melhorar localidade de cache.
 *
 * @param Q Query matrix [B, N, D]
 * @param K Key matrix [B, N, D]
 * @param V Value matrix [B, N, D]
 * @param O Output matrix [B, N, D]
 * @param B Batch size
 * @param N Sequence length
 * @param D Hidden dimension
 * @param num_heads Number of attention heads
 * @param head_dim Dimension per head
 * @param scale Scaling factor
 * @param num_threads Number of threads
 */
EXPORT void distributed_flash_attention_cache_aware(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale, int num_threads
) {
    // Limitar número de threads
    if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
    if (num_threads < 1) num_threads = 1;

    // Initializesr output com zeros
    memset((void*)O, 0, B * N * D * sizeof(float));

    // Calculatesr heads por thread
    int heads_per_thread = (num_heads + num_threads - 1) / num_threads;

    // Thread-local buffers com cache line padding
    size_t buffer_size = N * sizeof(float);
    size_t padded_buffer_size = ((buffer_size + CACHE_LINE_SIZE - 1) / CACHE_LINE_SIZE) * CACHE_LINE_SIZE;

#ifdef _WIN32
    float* all_l_buffers = (float*)_aligned_malloc(num_threads * padded_buffer_size, 64);
    float* all_m_buffers = (float*)_aligned_malloc(num_threads * padded_buffer_size, 64);
    float* all_K_blocks = (float*)_aligned_malloc(num_threads * BLOCK_SIZE_N * head_dim * sizeof(float), 64);
    float* all_V_blocks = (float*)_aligned_malloc(num_threads * BLOCK_SIZE_N * head_dim * sizeof(float), 64);
#else
    float* all_l_buffers = (float*)aligned_alloc(64, num_threads * padded_buffer_size);
    float* all_m_buffers = (float*)aligned_alloc(64, num_threads * padded_buffer_size);
    float* all_K_blocks = (float*)aligned_alloc(64, num_threads * BLOCK_SIZE_N * head_dim * sizeof(float));
    float* all_V_blocks = (float*)aligned_alloc(64, num_threads * BLOCK_SIZE_N * head_dim * sizeof(float));
#endif

    if (!all_l_buffers || !all_m_buffers || !all_K_blocks || !all_V_blocks) {
        if (all_l_buffers) aligned_free(all_l_buffers);
        if (all_m_buffers) aligned_free(all_m_buffers);
        if (all_K_blocks) aligned_free(all_K_blocks);
        if (all_V_blocks) aligned_free(all_V_blocks);
        return;
    }

    // Parallel region
    #ifdef _OPENMP
    #pragma omp parallel num_threads(num_threads)
    #endif
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif

        // Obter buffers com offset alinhado a cache line
        float* l_buf = (float*)((char*)all_l_buffers + tid * padded_buffer_size);
        float* m_buf = (float*)((char*)all_m_buffers + tid * padded_buffer_size);
        float* K_buf = (float*)((char*)all_K_blocks + tid * BLOCK_SIZE_N * head_dim * sizeof(float));
        float* V_buf = (float*)((char*)all_V_blocks + tid * BLOCK_SIZE_N * head_dim * sizeof(float));

        // Calculatesr range de heads para esta thread
        int h_start = tid * heads_per_thread;
        int h_end = (h_start + heads_per_thread < num_heads) ?
                    (h_start + heads_per_thread) : num_heads;

        // Processesr heads atribuídos
        for (int h = h_start; h < h_end; h++) {
            for (int b = 0; b < B; b++) {
                const float* Q_batch = Q + b * N * D;
                const float* K_batch = K + b * N * D;
                const float* V_batch = V + b * N * D;
                float* O_batch = O + b * N * D;

                flash_attention_3_single_head(
                    Q_batch, K_batch, V_batch, O_batch,
                    B, N, D, h, head_dim, scale,
                    l_buf, m_buf, K_buf, V_buf
                );
            }
        }
    }

    // Freesr memory
    aligned_free(all_l_buffers);
    aligned_free(all_m_buffers);
    aligned_free(all_K_blocks);
    aligned_free(all_V_blocks);
}

/**
 * Distributed Flash Attention - Dispatcher Automático
 *
 * Seleciona automaticamente a melhor implementation baseada
 * no número de threads.
 *
 * @param Q Query matrix [B, N, D]
 * @param K Key matrix [B, N, D]
 * @param V Value matrix [B, N, D]
 * @param O Output matrix [B, N, D]
 * @param B Batch size
 * @param N Sequence length
 * @param D Hidden dimension
 * @param num_heads Number of attention heads
 * @param head_dim Dimension per head
 * @param scale Scaling factor
 * @param num_threads Number of threads
 */
EXPORT void distributed_flash_attention_auto(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale, int num_threads
) {
    // Para esta implementation simplificada, sempre usa distributed_flash_attention
    // que já tem balanceamento dinâmico via OpenMP
    distributed_flash_attention(
        Q, K, V, O, B, N, D, num_heads, head_dim, scale, num_threads
    );
}

/* ============================================================================
 * UTILS E INFO
 * ============================================================================ */

EXPORT const char* get_distributed_attention_version(void) {
    return "2.0.0 (Simplified - OpenMP Only)";
}

EXPORT const char* get_distributed_attention_features(void) {
#ifdef __AVX512F__
    return "AVX-512, AVX2, OpenMP Dynamic Scheduling, Cache-Aware";
#elif defined(__AVX2__)
    return "AVX2, OpenMP Dynamic Scheduling, Cache-Aware";
#else
    return "OpenMP Dynamic Scheduling, Cache-Aware";
#endif
}

EXPORT int get_distributed_attention_max_threads(void) {
    return MAX_THREADS;
}

EXPORT int get_optimal_num_threads(int num_heads) {
    // Heurística: 1 thread por 2 heads, limitado por MAX_THREADS
    int optimal = num_heads / 2;
    if (optimal < 1) optimal = 1;
    if (optimal > MAX_THREADS) optimal = MAX_THREADS;
    return optimal;
}

EXPORT double benchmark_distributed_attention(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    float scale, int num_threads, int num_runs
) {
    double total_time = 0.0;

    // Warmup
    distributed_flash_attention_auto(Q, K, V, O, B, N, D, num_heads, head_dim, scale, num_threads);

    // Benchmark
    for (int i = 0; i < num_runs; i++) {
        double start = get_timestamp_us();
        distributed_flash_attention_auto(Q, K, V, O, B, N, D, num_heads, head_dim, scale, num_threads);
        double end = get_timestamp_us();
        total_time += (end - start);
    }

    return total_time / num_runs;  // Average time in microseconds
}
