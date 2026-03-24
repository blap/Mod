/**
 * =============================================================================
 * TENSOR CORES FALLBACK - CPU IMPLEMENTATION
 * =============================================================================
 *
 * Implementation 100% código próprio de fallback para CPUs sem Tensor Cores.
 *
 * Este módulo fornece:
 * - Fallback para multiplicação matricial sem Tensor Cores
 * - Otimizações AVX2/AVX512 quando disponíveis
 * - Tiled matrix multiplication como fallback universal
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

// Detectar suporte a instruções vetoriais
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef __AVX512F__
#include <immintrin.h>
#endif

// Export macro
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// ============================================================================
// CONFIGURAÇÕES E CONSTANTES
// ============================================================================

#define TILE_SIZE 32
#define CACHE_LINE_SIZE 64
#define PREFETCH_DISTANCE 4

// ============================================================================
// DETECÇÃO DE CPU
// ============================================================================

typedef enum {
    CPU_SCALAR,
    CPU_AVX2,
    CPU_AVX512
} CpuFeatureLevel;

static CpuFeatureLevel g_cpu_level = CPU_SCALAR;

/**
 * Detectar nível de features da CPU.
 */
static void detect_cpu_features(void) {
#ifdef _MSC_VER
    int cpu_info[4];
    __cpuid(cpu_info, 1);
    
    // Check AVX2
    if (cpu_info[2] & (1 << 5)) {
        g_cpu_level = CPU_AVX2;
    }
    
    // Check AVX512F
    if (cpu_info[2] & (1 << 16)) {
        __cpuid(cpu_info, 7);
        if (cpu_info[1] & (1 << 16)) {
            g_cpu_level = CPU_AVX512;
        }
    }
#else
    unsigned int eax, ebx, ecx, edx;
    
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        // Check AVX2
        if (ecx & (1 << 5)) {
            g_cpu_level = CPU_AVX2;
        }
        
        // Check AVX512F
        if (ecx & (1 << 27)) {
            if (__get_cpuid(7, &eax, &ebx, &ecx, &edx)) {
                if (ebx & (1 << 16)) {
                    g_cpu_level = CPU_AVX512;
                }
            }
        }
    }
#endif
}

/**
 * Obter nível de features detectado.
 */
EXPORT CpuFeatureLevel get_cpu_feature_level(void) {
    if (g_cpu_level == CPU_SCALAR) {
        detect_cpu_features();
    }
    return g_cpu_level;
}

// ============================================================================
// FASE 1: TILED MATRIX MULTIPLICATION (FALLBACK UNIVERSAL)
// ============================================================================

/**
 * Multiplicação de matrizes usando tiled algorithm.
 *
 * Estratégia:
 * - Divide matrizes em tiles de 32x32
 * - Cada tile cabe em cache L1/L2
 * - Reduz acessos à memory main
 *
 * @param A Matriz A [M, K]
 * @param B Matriz B [K, N]
 * @param C Matriz de saída [M, N]
 * @param M, K, N Dimensões
 */
static void tiled_matmul_scalar(
    const float* A, const float* B, float* C,
    int M, int K, int N
) {
    // Initializesr output com zero
    memset(C, 0, M * N * sizeof(float));

    // Tiled matrix multiplication
    for (int i0 = 0; i0 < M; i0 += TILE_SIZE) {
        for (int j0 = 0; j0 < N; j0 += TILE_SIZE) {
            for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                // Processesr tile
                int i_end = (i0 + TILE_SIZE < M) ? i0 + TILE_SIZE : M;
                int j_end = (j0 + TILE_SIZE < N) ? j0 + TILE_SIZE : N;
                int k_end = (k0 + TILE_SIZE < K) ? k0 + TILE_SIZE : K;

                for (int i = i0; i < i_end; i++) {
                    for (int j = j0; j < j_end; j++) {
                        float sum = 0.0f;
                        for (int k = k0; k < k_end; k++) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] += sum;
                    }
                }
            }
        }
    }
}

/**
 * Wrapper para tiled_matmul.
 */
EXPORT void tensor_core_matmul_fallback(
    const float* A, const float* B, float* C,
    int M, int K, int N
) {
    if (g_cpu_level == CPU_SCALAR) {
        detect_cpu_features();
    }

#ifdef __AVX2__
    if (g_cpu_level >= CPU_AVX2) {
        tiled_matmul_avx2(A, B, C, M, K, N);
        return;
    }
#endif

    tiled_matmul_scalar(A, B, C, M, K, N);
}

// ============================================================================
// FASE 2: AVX2 OPTIMIZED MATRIX MULTIPLICATION
// ============================================================================

#ifdef __AVX2__

/**
 * Multiplicação de matrizes otimizada com AVX2.
 *
 * Usa instruções FMA (Fused Multiply-Add) para melhor performance.
 * 8 floats processesdos por ciclo com AVX2.
 *
 * @param A Matriz A [M, K]
 * @param B Matriz B [K, N]
 * @param C Matriz de saída [M, N]
 * @param M, K, N Dimensões
 */
EXPORT void tiled_matmul_avx2(
    const float* A, const float* B, float* C,
    int M, int K, int N
) {
    // Initializesr output com zero
    memset(C, 0, M * N * sizeof(float));

    // Tiled matrix multiplication com AVX2
    for (int i0 = 0; i0 < M; i0 += TILE_SIZE) {
        for (int j0 = 0; j0 < N; j0 += TILE_SIZE) {
            for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                int i_end = (i0 + TILE_SIZE < M) ? i0 + TILE_SIZE : M;
                int j_end = (j0 + TILE_SIZE < N) ? j0 + TILE_SIZE : N;
                int k_end = (k0 + TILE_SIZE < K) ? k0 + TILE_SIZE : K;

                for (int i = i0; i < i_end; i++) {
                    for (int j = j0; j < j_end; j += 8) {
                        // Carregar acumuladores AVX2
                        __m256 sum = _mm256_setzero_ps();

                        for (int k = k0; k < k_end; k++) {
                            // Carregar 8 elementos de B
                            __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);
                            
                            // Broadcast elemento de A
                            __m256 a_vec = _mm256_set1_ps(A[i * K + k]);
                            
                            // FMA: sum += a * b
                            sum = _mm256_fmadd_ps(a_vec, b_vec, sum);
                        }

                        // Armazenar resultado
                        if (j + 8 <= N) {
                            __m256 c_vec = _mm256_loadu_ps(&C[i * N + j]);
                            c_vec = _mm256_add_ps(c_vec, sum);
                            _mm256_storeu_ps(&C[i * N + j], c_vec);
                        } else {
                            // Handle boundary
                            float temp[8];
                            _mm256_storeu_ps(temp, sum);
                            for (int jj = 0; jj < 8 && j + jj < N; jj++) {
                                C[i * N + j + jj] += temp[jj];
                            }
                        }
                    }
                }
            }
        }
    }
}

#endif // __AVX2__

// ============================================================================
// FASE 3: AVX512 OPTIMIZED MATRIX MULTIPLICATION
// ============================================================================

#ifdef __AVX512F__

/**
 * Multiplicação de matrizes otimizada com AVX512.
 *
 * Usa instruções FMA de 512 bits para máxima performance.
 * 16 floats processesdos por ciclo com AVX512.
 *
 * @param A Matriz A [M, K]
 * @param B Matriz B [K, N]
 * @param C Matriz de saída [M, N]
 * @param M, K, N Dimensões
 */
EXPORT void tiled_matmul_avx512(
    const float* A, const float* B, float* C,
    int M, int K, int N
) {
    // Initializesr output com zero
    memset(C, 0, M * N * sizeof(float));

    // Tiled matrix multiplication com AVX512
    for (int i0 = 0; i0 < M; i0 += TILE_SIZE) {
        for (int j0 = 0; j0 < N; j0 += TILE_SIZE) {
            for (int k0 = 0; k0 < K; k0 += TILE_SIZE) {
                int i_end = (i0 + TILE_SIZE < M) ? i0 + TILE_SIZE : M;
                int j_end = (j0 + TILE_SIZE < N) ? j0 + TILE_SIZE : N;
                int k_end = (k0 + TILE_SIZE < K) ? k0 + TILE_SIZE : K;

                for (int i = i0; i < i_end; i++) {
                    for (int j = j0; j < j_end; j += 16) {
                        // Carregar acumuladores AVX512
                        __m512 sum = _mm512_setzero_ps();

                        for (int k = k0; k < k_end; k++) {
                            // Carregar 16 elementos de B
                            __m512 b_vec = _mm512_loadu_ps(&B[k * N + j]);
                            
                            // Broadcast elemento de A
                            __m512 a_vec = _mm512_set1_ps(A[i * K + k]);
                            
                            // FMA: sum += a * b
                            sum = _mm512_fmadd_ps(a_vec, b_vec, sum);
                        }

                        // Armazenar resultado
                        if (j + 16 <= N) {
                            __m512 c_vec = _mm512_loadu_ps(&C[i * N + j]);
                            c_vec = _mm512_add_ps(c_vec, sum);
                            _mm512_storeu_ps(&C[i * N + j], c_vec);
                        } else {
                            // Handle boundary
                            float temp[16];
                            _mm512_storeu_ps(temp, sum);
                            for (int jj = 0; jj < 16 && j + jj < N; jj++) {
                                C[i * N + j + jj] += temp[jj];
                            }
                        }
                    }
                }
            }
        }
    }
}

#endif // __AVX512F__

// ============================================================================
// FASE 4: BATCHED MATRIX MULTIPLICATION
// ============================================================================

/**
 * Multiplicação de matrizes em batch.
 *
 * @param A Batch de matrizes A [batch, M, K]
 * @param B Batch de matrizes B [batch, K, N]
 * @param C Batch de matrizes de saída [batch, M, N]
 * @param batch Número de matrizes no batch
 * @param M, K, N Dimensões
 */
EXPORT void batched_tensor_core_matmul(
    const float* A, const float* B, float* C,
    int batch, int M, int K, int N
) {
    if (g_cpu_level == CPU_SCALAR) {
        detect_cpu_features();
    }

    for (int b = 0; b < batch; b++) {
        const float* A_batch = A + b * M * K;
        const float* B_batch = B + b * K * N;
        float* C_batch = C + b * M * N;

        tensor_core_matmul_fallback(A_batch, B_batch, C_batch, M, K, N);
    }
}

// ============================================================================
// FASE 5: TRANSPOSED MATRIX MULTIPLICATION
// ============================================================================

/**
 * Multiplicação de matrizes com B transposto.
 *
 * Quando B está armazenado como B^T, os acessos são mais coalescidos.
 *
 * @param A Matriz A [M, K]
 * @param B_T Matriz B transposta [N, K]
 * @param C Matriz de saída [M, N]
 * @param M, K, N Dimensões
 */
EXPORT void tensor_core_matmul_transposed(
    const float* A, const float* B_T, float* C,
    int M, int K, int N
) {
    // Initializesr output com zero
    memset(C, 0, M * N * sizeof(float));

    // Matrix multiplication com B transposto
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B_T[j * K + k];
            }
            C[i * N + j] = sum;
        }
    }
}

// ============================================================================
// FASE 6: FLASH ATTENTION CPU FALLBACK
// ============================================================================

/**
 * Flash Attention fallback para CPU.
 *
 * Implementation de referência O(S²) para validatesção.
 * NÃO usar em produção para sequências longas.
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param batch, heads, seq_len, head_dim Dimensões
 * @param causal Se true, aplica máscara causal
 */
EXPORT void flash_attention_cpu_fallback(
    const float* Q, const float* K, const float* V,
    float* O,
    int batch, int heads, int seq_len, int head_dim,
    int causal
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < heads; h++) {
            int base_offset = (b * heads + h) * seq_len * head_dim;

            for (int s = 0; s < seq_len; s++) {
                // Calculatesr scores de atenção
                float* scores = (float*)malloc(seq_len * sizeof(float));
                float max_score = -1e20f;

                for (int t = 0; t < seq_len; t++) {
                    // Máscara causal
                    if (causal && s < t) {
                        scores[t] = -1e20f;
                    } else {
                        float score = 0.0f;
                        for (int d = 0; d < head_dim; d++) {
                            score += Q[base_offset + s * head_dim + d] * 
                                     K[base_offset + t * head_dim + d];
                        }
                        score *= scale;
                        scores[t] = score;
                    }

                    if (scores[t] > max_score) {
                        max_score = scores[t];
                    }
                }

                // Softmax
                float sum = 0.0f;
                for (int t = 0; t < seq_len; t++) {
                    scores[t] = expf(scores[t] - max_score);
                    sum += scores[t];
                }

                float inv_sum = 1.0f / (sum + 1e-6f);

                // Aplicar atenção aos values
                for (int d = 0; d < head_dim; d++) {
                    O[base_offset + s * head_dim + d] = 0.0f;
                }

                for (int t = 0; t < seq_len; t++) {
                    float weight = scores[t] * inv_sum;
                    for (int d = 0; d < head_dim; d++) {
                        O[base_offset + s * head_dim + d] += 
                            weight * V[base_offset + t * head_dim + d];
                    }
                }

                free(scores);
            }
        }
    }
}

// ============================================================================
// FASE 7: PAGGED ATTENTION CPU FALLBACK
// ============================================================================

/**
 * Paged Attention fallback para CPU.
 *
 * @param Q Matriz Query
 * @param K_cache KV cache
 * @param V_cache KV cache
 * @param block_table Tabela de blocos
 * @param O Matriz de saída
 * @param B, H, S, D Dimensões
 * @param block_size Tamanho do bloco
 * @param causal Se true, aplica máscara causal
 */
EXPORT void paged_attention_cpu_fallback(
    const float* Q,
    const float* K_cache,
    const float* V_cache,
    const int* block_table,
    float* O,
    int B, int H, int S, int D,
    int block_size,
    int causal
) {
    float scale = 1.0f / sqrtf((float)D);
    int num_blocks = (S + block_size - 1) / block_size;

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            int base_offset = (b * H + h) * S * D;

            for (int s = 0; s < S; s++) {
                float* scores = (float*)malloc(S * sizeof(float));
                float max_score = -1e20f;

                // Calculatesr scores usando block table
                for (int t = 0; t < S; t++) {
                    int block_idx = t / block_size;
                    int physical_block = block_table[b * num_blocks + block_idx];
                    int offset_in_block = t % block_size;

                    if (causal && s < t) {
                        scores[t] = -1e20f;
                    } else {
                        float score = 0.0f;
                        for (int d = 0; d < D; d++) {
                            score += Q[base_offset + s * D + d] * 
                                     K_cache[(physical_block * block_size + offset_in_block) * H * D + h * D + d];
                        }
                        score *= scale;
                        scores[t] = score;
                    }

                    if (scores[t] > max_score) {
                        max_score = scores[t];
                    }
                }

                // Softmax
                float sum = 0.0f;
                for (int t = 0; t < S; t++) {
                    scores[t] = expf(scores[t] - max_score);
                    sum += scores[t];
                }

                float inv_sum = 1.0f / (sum + 1e-6f);

                // Aplicar atenção
                for (int d = 0; d < D; d++) {
                    O[base_offset + s * D + d] = 0.0f;
                }

                for (int t = 0; t < S; t++) {
                    int block_idx = t / block_size;
                    int physical_block = block_table[b * num_blocks + block_idx];
                    int offset_in_block = t % block_size;

                    float weight = scores[t] * inv_sum;
                    for (int d = 0; d < D; d++) {
                        O[base_offset + s * D + d] += 
                            weight * V_cache[(physical_block * block_size + offset_in_block) * H * D + h * D + d];
                    }
                }

                free(scores);
            }
        }
    }
}

// ============================================================================
// FASE 8: UTILITÁRIOS
// ============================================================================

/**
 * Preencher matriz com valor const.
 */
EXPORT void matrix_fill_cpu(float* data, float value, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = value;
    }
}

/**
 * Copiar matriz.
 */
EXPORT void matrix_copy_cpu(const float* src, float* dst, int size) {
    memcpy(dst, src, size * sizeof(float));
}

/**
 * Transpor matriz.
 */
EXPORT void matrix_transpose_cpu(const float* input, float* output, int M, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            output[j * M + i] = input[i * N + j];
        }
    }
}

/**
 * Initializesr módulo.
 */
EXPORT void init_tensor_core_fallback(void) {
    detect_cpu_features();
}

/**
 * Obter informação sobre CPU.
 */
EXPORT const char* get_cpu_info(void) {
    switch (g_cpu_level) {
        case CPU_AVX512:
            return "AVX512";
        case CPU_AVX2:
            return "AVX2";
        default:
            return "SCALAR";
    }
}
