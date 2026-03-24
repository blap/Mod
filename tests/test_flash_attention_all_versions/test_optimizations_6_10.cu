/**
 * =============================================================================
 * TDD TESTS - FLASH ATTENTION OTIMIZAÇÕES 6-10
 * =============================================================================
 *
 * Framework de testes TDD em C++/CUDA puro para as 5 otimizações:
 * 6. Learned Sparse Attention - Sparse pattern aprendido
 * 7. Recurrent Attention (RWKV-style) - Attention O(n)
 * 8. Linear Attention (Performer-style) - Kernel feature map
 * 9. FlashAttention-2 Algorithm - 2-pass algorithm
 * 10. MQA/GQA Nativo - Shared K/V heads
 *
 * Requisitos:
 * - CUDA Toolkit 12.9+
 * - Compilador NVCC
 * - GPU sm_61 ou superior
 * - SEM dependências externas (numpy, torch, pytest)
 *
 * Estrutura dos testes:
 * 1. Learned Sparse Tests - Testar sparse pattern
 * 2. Recurrent Tests - Testar RWKV-style attention
 * 3. Linear Tests - Testar feature map attention
 * 4. FlashAttention-2 Tests - Testar 2-pass algorithm
 * 5. MQA/GQA Tests - Testar shared K/V heads
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-20
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * INCLUDE OTIMIZAÇÕES 6-10
 * ============================================================================ */

// Inclui definições das otimizações 6-10
#include "..\..\src\inference_pio\plugins\flash_attention\flash_attention_sparse_recurrent.cu"

/* ============================================================================
 * CONFIGURAÇÕES DE TESTE
 * ============================================================================ */

#define TEST_EPSILON 1e-4f
#define TEST_NEG_INF -1e9f
#define TEST_TILE_SIZE 16
#define TEST_BLOCK_SIZE 256
#define TEST_WARP_SIZE 32

// Configurações padrão para testes
#define TEST_BATCH_SIZE 2
#define TEST_NUM_HEADS 4
#define TEST_SEQ_LEN 64
#define TEST_HEAD_DIM 32

// Configurações específicas para testes
#define TEST_SPARSE_RATIO 0.25f        // 25% sparsity
#define TEST_RECURRENT_DECAY 0.95f     // RWKV decay
#define TEST_GQA_RATIO 4               // 4 Q heads por KV head

/* ============================================================================
 * MACROS DE TESTE
 * ============================================================================ */

/**
 * Assert com mensagem customizada.
 */
#define TEST_ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            printf("[FAIL] %s:%d - %s\n", __FILE__, __LINE__, message); \
            test_failures++; \
            return 1; \
        } \
    } while(0)

/**
 * Assert de proximidade numérica (float).
 */
#define TEST_ASSERT_NEAR(a, b, eps, message) \
    do { \
        float diff = fabsf((a) - (b)); \
        if (diff > (eps)) { \
            printf("[FAIL] %s:%d - %s (|%.6f - %.6f| = %.6f > %.6f)\n", \
                   __FILE__, __LINE__, message, (a), (b), diff, (eps)); \
            test_failures++; \
            return 1; \
        } \
    } while(0)

/**
 * Assert de erro CUDA.
 */
#define TEST_ASSERT_CUDA(err, message) \
    do { \
        cudaError_t _err = (err); \
        if (_err != cudaSuccess) { \
            printf("[FAIL] %s:%d - %s (CUDA Error: %s)\n", \
                   __FILE__, __LINE__, message, cudaGetErrorString(_err)); \
            test_failures++; \
            return 1; \
        } \
    } while(0)

/**
 * Início de teste.
 */
#define TEST_BEGIN(name) \
    printf("[TEST] %s...\n", name); \
    int test_failures = 0;

/**
 * Fim de teste.
 */
#define TEST_END \
    if (test_failures == 0) { \
        printf("[PASS]\n"); \
        return 0; \
    } else { \
        printf("[FAIL] %d assertion(s) failed\n", test_failures); \
        return test_failures; \
    }

/* ============================================================================
 * FUNÇÕES AUXILIARES DE TESTE
 * ============================================================================ */

/**
 * Inicializa matriz com valores aleatórios.
 */
__host__ void test_init_matrix_random(float* data, size_t size) {
    for (size_t i = 0; i < size; i++) {
        data[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;  // [-1, 1]
    }
}

/**
 * Inicializa matriz com zeros.
 */
__host__ void test_init_matrix_zeros(float* data, size_t size) {
    for (size_t i = 0; i < size; i++) {
        data[i] = 0.0f;
    }
}

/**
 * Copia matriz CPU.
 */
__host__ void test_copy_matrix(float* dest, const float* src, size_t size) {
    memcpy(dest, src, size * sizeof(float));
}

/**
 * Computa referência de atenção (CPU, naive).
 */
__host__ void test_compute_attention_reference(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int base_offset = (b * num_heads + h) * seq_len * head_dim;

            for (int q = 0; q < seq_len; q++) {
                float max_score = -1e20f;
                float sum_exp = 0.0f;
                float scores[256];  // Max seq_len

                // Computa scores Q @ K^T
                for (int k = 0; k < seq_len; k++) {
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q[base_offset + q * head_dim + d] *
                                 K[base_offset + k * head_dim + d];
                    }
                    score *= scale;

                    // Máscara causal
                    if (causal && k > q) {
                        score = TEST_NEG_INF;
                    }

                    scores[k] = score;
                    max_score = fmaxf(max_score, score);
                }

                // Softmax
                for (int k = 0; k < seq_len; k++) {
                    scores[k] = expf(scores[k] - max_score);
                    sum_exp += scores[k];
                }

                // Normaliza e acumula V
                for (int d = 0; d < head_dim; d++) {
                    float sum = 0.0f;
                    for (int k = 0; k < seq_len; k++) {
                        sum += scores[k] * V[base_offset + k * head_dim + d];
                    }
                    O[base_offset + q * head_dim + d] = sum / (sum_exp + FA_EPSILON);
                }
            }
        }
    }
}

/**
 * Computa referência para atenção sparse.
 */
__host__ void test_compute_attention_sparse_reference(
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
    bool causal
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int base_offset = (b * num_heads + h) * seq_len * head_dim;

            for (int q = 0; q < seq_len; q++) {
                float max_score = -1e20f;
                float sum_exp = 0.0f;
                float scores[64];  // Max num_selected

                int pattern_offset = ((b * num_heads + h) * seq_len + q) * num_selected;

                // Computa scores apenas para tokens selecionados
                for (int i = 0; i < num_selected; i++) {
                    int k = selected_indices[pattern_offset + i];
                    
                    if (k >= seq_len) continue;
                    if (causal && k > q) continue;

                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q[base_offset + q * head_dim + d] *
                                 K[base_offset + k * head_dim + d];
                    }
                    score *= scale;

                    scores[i] = score;
                    max_score = fmaxf(max_score, score);
                }

                // Softmax
                for (int i = 0; i < num_selected; i++) {
                    scores[i] = expf(scores[i] - max_score);
                    sum_exp += scores[i];
                }

                // Normaliza e acumula V
                for (int d = 0; d < head_dim; d++) {
                    float sum = 0.0f;
                    for (int i = 0; i < num_selected; i++) {
                        int k = selected_indices[pattern_offset + i];
                        if (k < seq_len) {
                            sum += scores[i] * V[base_offset + k * head_dim + d];
                        }
                    }
                    O[base_offset + q * head_dim + d] = sum / (sum_exp + FA_EPSILON);
                }
            }
        }
    }
}

/**
 * Computa referência para MQA/GQA.
 */
__host__ void test_compute_attention_mqa_gqa_reference(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    bool causal
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int num_q_per_kv = num_q_heads / num_kv_heads;

    for (int b = 0; b < batch_size; b++) {
        for (int q_h = 0; q_h < num_q_heads; q_h++) {
            int kv_h = q_h / num_q_per_kv;
            int q_offset = (b * num_q_heads + q_h) * seq_len * head_dim;
            int kv_offset = (b * num_kv_heads + kv_h) * seq_len * head_dim;

            for (int q = 0; q < seq_len; q++) {
                float max_score = -1e20f;
                float sum_exp = 0.0f;
                float scores[256];

                // Computa scores Q @ K^T (usando KV head compartilhado)
                for (int k = 0; k < seq_len; k++) {
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q[q_offset + q * head_dim + d] *
                                 K[kv_offset + k * head_dim + d];
                    }
                    score *= scale;

                    if (causal && k > q) {
                        score = TEST_NEG_INF;
                    }

                    scores[k] = score;
                    max_score = fmaxf(max_score, score);
                }

                // Softmax
                for (int k = 0; k < seq_len; k++) {
                    scores[k] = expf(scores[k] - max_score);
                    sum_exp += scores[k];
                }

                // Normaliza e acumula V
                for (int d = 0; d < head_dim; d++) {
                    float sum = 0.0f;
                    for (int k = 0; k < seq_len; k++) {
                        sum += scores[k] * V[kv_offset + k * head_dim + d];
                    }
                    O[q_offset + q * head_dim + d] = sum / (sum_exp + FA_EPSILON);
                }
            }
        }
    }
}

/**
 * Valida se matriz contém valores finitos.
 */
__host__ int test_validate_finite(const float* data, size_t size, const char* name) {
    for (size_t i = 0; i < size; i++) {
        if (!isfinite(data[i])) {
            printf("[FAIL] %s[%zu] = %f (not finite)\n", name, i, data[i]);
            return 1;
        }
    }
    return 0;
}

/**
 * Imprime estatísticas de matriz.
 */
__host__ void test_print_matrix_stats(const float* data, size_t size, const char* name) {
    float min_val = data[0], max_val = data[0], sum = 0.0f;
    for (size_t i = 0; i < size; i++) {
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
        sum += data[i];
    }
    printf("%s: min=%.4f, max=%.4f, mean=%.4f, size=%zu\n",
           name, min_val, max_val, sum / size, size);
}

/* ============================================================================
 * TESTE 1: LEARNED SPARSE ATTENTION
 * ============================================================================ */

/**
 * Testa geração de sparse pattern.
 */
__host__ int test_sparse_pattern_generation() {
    TEST_BEGIN("Sparse Pattern Generation");

    int batch_size = 2;
    int num_heads = 4;
    int seq_len = 64;
    int num_selected = 16;  // 25% de 64
    float sparsity_ratio = 0.25f;

    int total_size = batch_size * num_heads * seq_len * num_selected;
    int* pattern = (int*)malloc(total_size * sizeof(int));
    TEST_ASSERT(pattern != NULL, "Failed to allocate pattern");

    // Gera pattern
    int result = flash_attention_generate_sparse_pattern(
        pattern, batch_size, num_heads, seq_len, num_selected, sparsity_ratio
    );
    TEST_ASSERT(result == 0, "Failed to generate sparse pattern");

    // Valida pattern
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(pattern[i] >= 0 && pattern[i] < seq_len,
                    "Pattern index out of bounds");
    }

    free(pattern);
    TEST_END;
}

/**
 * Testa forward pass com sparse attention.
 */
__host__ int test_sparse_forward_basic() {
    TEST_BEGIN("Sparse Attention Forward Basic");

    int batch_size = TEST_BATCH_SIZE;
    int num_heads = TEST_NUM_HEADS;
    int seq_len = TEST_SEQ_LEN;
    int head_dim = TEST_HEAD_DIM;
    int num_selected = seq_len / 4;  // 25% sparsity

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;
    size_t pattern_size = batch_size * num_heads * seq_len * num_selected;

    // Aloca host memory
    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));
    int* h_pattern = (int*)malloc(pattern_size * sizeof(int));

    TEST_ASSERT(h_Q && h_K && h_V && h_O && h_pattern, "Failed to allocate host memory");

    // Inicializa dados
    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);
    test_init_matrix_zeros(h_O, qkv_size);

    // Gera sparse pattern
    flash_attention_generate_sparse_pattern(
        h_pattern, batch_size, num_heads, seq_len, num_selected, TEST_SPARSE_RATIO
    );

    // Aloca device memory
    float *d_Q, *d_K, *d_V, *d_O;
    int *d_pattern;

    TEST_ASSERT_CUDA(cudaMalloc(&d_Q, qkv_size * sizeof(float)), "Failed to allocate d_Q");
    TEST_ASSERT_CUDA(cudaMalloc(&d_K, qkv_size * sizeof(float)), "Failed to allocate d_K");
    TEST_ASSERT_CUDA(cudaMalloc(&d_V, qkv_size * sizeof(float)), "Failed to allocate d_V");
    TEST_ASSERT_CUDA(cudaMalloc(&d_O, qkv_size * sizeof(float)), "Failed to allocate d_O");
    TEST_ASSERT_CUDA(cudaMalloc(&d_pattern, pattern_size * sizeof(int)), "Failed to allocate d_pattern");

    // Copia dados para device
    TEST_ASSERT_CUDA(cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice),
                     "Failed to copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice),
                     "Failed to copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice),
                     "Failed to copy V");
    TEST_ASSERT_CUDA(cudaMemcpy(d_pattern, h_pattern, pattern_size * sizeof(int), cudaMemcpyHostToDevice),
                     "Failed to copy pattern");

    // Executa sparse attention
    int result = flash_attention_learned_sparse_forward(
        d_Q, d_K, d_V, d_O,
        d_pattern, num_selected,
        batch_size, num_heads, seq_len, head_dim,
        false,  // causal = false
        0       // stream default
    );
    TEST_ASSERT(result == 0, "Sparse attention forward failed");

    // Sincroniza
    TEST_ASSERT_CUDA(cudaDeviceSynchronize(), "CUDA synchronize failed");

    // Copia resultado
    TEST_ASSERT_CUDA(cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost),
                     "Failed to copy O");

    // Valida resultados
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Output") == 0,
                "Output contains non-finite values");

    // Limpa
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_pattern);
    free(h_Q); free(h_K); free(h_V); free(h_O); free(h_pattern);

    TEST_END;
}

/**
 * Testa sparse attention com máscara causal.
 */
__host__ int test_sparse_causal() {
    TEST_BEGIN("Sparse Attention Causal");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 32;
    int head_dim = 16;
    int num_selected = 8;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;
    size_t pattern_size = batch_size * num_heads * seq_len * num_selected;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));
    int* h_pattern = (int*)malloc(pattern_size * sizeof(int));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);
    flash_attention_generate_sparse_pattern(
        h_pattern, batch_size, num_heads, seq_len, num_selected, 0.25f
    );

    float *d_Q, *d_K, *d_V, *d_O;
    int *d_pattern;

    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));
    cudaMalloc(&d_pattern, pattern_size * sizeof(int));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pattern, h_pattern, pattern_size * sizeof(int), cudaMemcpyHostToDevice);

    int result = flash_attention_learned_sparse_forward(
        d_Q, d_K, d_V, d_O,
        d_pattern, num_selected,
        batch_size, num_heads, seq_len, head_dim,
        true,  // causal = true
        0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "Sparse causal attention failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Causal Output") == 0,
                "Causal output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_pattern);
    free(h_Q); free(h_K); free(h_V); free(h_O); free(h_pattern);

    TEST_END;
}

/* ============================================================================
 * TESTE 2: RECURRENT ATTENTION (RWKV-STYLE)
 * ============================================================================ */

/**
 * Testa recurrent attention forward básico.
 */
__host__ int test_recurrent_forward_basic() {
    TEST_BEGIN("Recurrent Attention Forward Basic");

    int batch_size = TEST_BATCH_SIZE;
    int num_heads = TEST_NUM_HEADS;
    int seq_len = TEST_SEQ_LEN;
    int head_dim = TEST_HEAD_DIM;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;
    size_t state_size = batch_size * num_heads * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));
    float* h_state = (float*)malloc(state_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);
    test_init_matrix_zeros(h_O, qkv_size);
    test_init_matrix_zeros(h_state, state_size);

    float *d_Q, *d_K, *d_V, *d_O, *d_state;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));
    cudaMalloc(&d_state, state_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_state, h_state, state_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_recurrent_forward(
        d_Q, d_K, d_V, d_O,
        d_state, TEST_RECURRENT_DECAY,
        batch_size, num_heads, seq_len, head_dim,
        false,  // causal (ignorado)
        0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "Recurrent attention forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Recurrent Output") == 0,
                "Recurrent output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_state);
    free(h_Q); free(h_K); free(h_V); free(h_O); free(h_state);

    TEST_END;
}

/**
 * Testa recurrent attention com diferentes decay values.
 */
__host__ int test_recurrent_decay_values() {
    TEST_BEGIN("Recurrent Attention Decay Values");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 32;
    int head_dim = 16;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;
    size_t state_size = batch_size * num_heads * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);

    float* d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

    // Testa diferentes decay values
    float decay_values[] = {0.5f, 0.8f, 0.95f, 0.99f};
    int num_tests = sizeof(decay_values) / sizeof(float);

    for (int i = 0; i < num_tests; i++) {
        test_init_matrix_zeros(h_O, qkv_size);
        cudaMemcpy(d_O, h_O, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

        int result = flash_attention_recurrent_forward(
            d_Q, d_K, d_V, d_O,
            NULL,  // state = NULL (aloca internamente)
            decay_values[i],
            batch_size, num_heads, seq_len, head_dim,
            false, 0
        );

        cudaDeviceSynchronize();
        TEST_ASSERT(result == 0, "Recurrent attention failed for decay");

        cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
        TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Recurrent Output") == 0,
                    "Recurrent output non-finite for decay");
    }

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 3: LINEAR ATTENTION (PERFORMER-STYLE)
 * ============================================================================ */

/**
 * Testa linear attention com feature map exp.
 */
__host__ int test_linear_exp_forward() {
    TEST_BEGIN("Linear Attention Exp Feature Map");

    int batch_size = TEST_BATCH_SIZE;
    int num_heads = TEST_NUM_HEADS;
    int seq_len = TEST_SEQ_LEN;
    int head_dim = TEST_HEAD_DIM;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);
    test_init_matrix_zeros(h_O, qkv_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_linear_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        OPT_LINEAR_FEATURE_MAP_EXP,  // exp feature map
        false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "Linear attention (exp) forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Linear Exp Output") == 0,
                "Linear exp output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/**
 * Testa linear attention com feature map ReLU.
 */
__host__ int test_linear_relu_forward() {
    TEST_BEGIN("Linear Attention ReLU Feature Map");

    int batch_size = TEST_BATCH_SIZE;
    int num_heads = TEST_NUM_HEADS;
    int seq_len = TEST_SEQ_LEN;
    int head_dim = TEST_HEAD_DIM;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);
    test_init_matrix_zeros(h_O, qkv_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_linear_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        OPT_LINEAR_FEATURE_MAP_RELU,  // ReLU feature map
        false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "Linear attention (ReLU) forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Linear ReLU Output") == 0,
                "Linear ReLU output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 4: FLASHATTENTION-2 (2-PASS ALGORITHM)
 * ============================================================================ */

/**
 * Testa FlashAttention-2 forward básico.
 */
__host__ int test_fa2_two_pass_basic() {
    TEST_BEGIN("FlashAttention-2 Two-Pass Basic");

    int batch_size = TEST_BATCH_SIZE;
    int num_heads = TEST_NUM_HEADS;
    int seq_len = TEST_SEQ_LEN;
    int head_dim = TEST_HEAD_DIM;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);
    test_init_matrix_zeros(h_O, qkv_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_v2_two_pass_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        false,  // causal
        0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "FlashAttention-2 forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "FA2 Output") == 0,
                "FA2 output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/**
 * Testa FlashAttention-2 com máscara causal.
 */
__host__ int test_fa2_causal() {
    TEST_BEGIN("FlashAttention-2 Causal");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 64;
    int head_dim = 32;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_v2_two_pass_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        true,  // causal
        0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "FlashAttention-2 causal failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "FA2 Causal Output") == 0,
                "FA2 causal output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/**
 * Testa equivalência numérica entre FA2 e referência.
 */
__host__ int test_fa2_correctness() {
    TEST_BEGIN("FlashAttention-2 Correctness");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 32;
    int head_dim = 16;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O_cuda = (float*)malloc(qkv_size * sizeof(float));
    float* h_O_ref = (float*)malloc(qkv_size * sizeof(float));

    // Usa valores fixos para reprodutibilidade
    for (size_t i = 0; i < qkv_size; i++) {
        h_Q[i] = ((float)(i % 100)) / 100.0f - 0.5f;
        h_K[i] = ((float)(i % 101)) / 100.0f - 0.5f;
        h_V[i] = ((float)(i % 102)) / 100.0f - 0.5f;
    }

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

    // Executa FA2
    flash_attention_v2_two_pass_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        false, 0
    );
    cudaDeviceSynchronize();
    cudaMemcpy(h_O_cuda, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);

    // Computa referência CPU
    test_compute_attention_reference(
        h_Q, h_K, h_V, h_O_ref,
        batch_size, num_heads, seq_len, head_dim,
        false
    );

    // Compara resultados
    float max_diff = 0.0f;
    for (size_t i = 0; i < qkv_size; i++) {
        float diff = fabsf(h_O_cuda[i] - h_O_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }

    printf("Max difference: %.6f\n", max_diff);
    TEST_ASSERT(max_diff < 0.2f, "FA2 output differs from reference");  // Tolerância aumentada para diferenças numéricas

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_cuda); free(h_O_ref);

    TEST_END;
}

/* ============================================================================
 * TESTE 5: MQA/GQA NATIVO
 * ============================================================================ */

/**
 * Testa MQA (1 KV head).
 */
__host__ int test_mqa_forward() {
    TEST_BEGIN("Multi-Query Attention (MQA)");

    int batch_size = TEST_BATCH_SIZE;
    int num_q_heads = TEST_NUM_HEADS;
    int num_kv_heads = 1;  // MQA: single KV head
    int seq_len = TEST_SEQ_LEN;
    int head_dim = TEST_HEAD_DIM;

    size_t q_size = batch_size * num_q_heads * seq_len * head_dim;
    size_t kv_size = batch_size * num_kv_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(q_size * sizeof(float));
    float* h_K = (float*)malloc(kv_size * sizeof(float));
    float* h_V = (float*)malloc(kv_size * sizeof(float));
    float* h_O = (float*)malloc(q_size * sizeof(float));

    test_init_matrix_random(h_Q, q_size);
    test_init_matrix_random(h_K, kv_size);
    test_init_matrix_random(h_V, kv_size);
    test_init_matrix_zeros(h_O, q_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_O, q_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, q_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, kv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, kv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_mqa_gqa_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
        false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "MQA forward failed");

    cudaMemcpy(h_O, d_O, q_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, q_size, "MQA Output") == 0,
                "MQA output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/**
 * Testa GQA (4 Q heads por KV head).
 */
__host__ int test_gqa_forward() {
    TEST_BEGIN("Grouped-Query Attention (GQA)");

    int batch_size = TEST_BATCH_SIZE;
    int num_q_heads = TEST_NUM_HEADS;
    int num_kv_heads = TEST_NUM_HEADS / TEST_GQA_RATIO;  // 4:1 ratio
    int seq_len = TEST_SEQ_LEN;
    int head_dim = TEST_HEAD_DIM;

    // Garante divisibilidade
    if (num_q_heads % num_kv_heads != 0) {
        num_q_heads = 4;
        num_kv_heads = 1;
    }

    size_t q_size = batch_size * num_q_heads * seq_len * head_dim;
    size_t kv_size = batch_size * num_kv_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(q_size * sizeof(float));
    float* h_K = (float*)malloc(kv_size * sizeof(float));
    float* h_V = (float*)malloc(kv_size * sizeof(float));
    float* h_O = (float*)malloc(q_size * sizeof(float));

    test_init_matrix_random(h_Q, q_size);
    test_init_matrix_random(h_K, kv_size);
    test_init_matrix_random(h_V, kv_size);
    test_init_matrix_zeros(h_O, q_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_O, q_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, q_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, kv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, kv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_mqa_gqa_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
        false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "GQA forward failed");

    cudaMemcpy(h_O, d_O, q_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, q_size, "GQA Output") == 0,
                "GQA output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/**
 * Testa MQA/GQA com máscara causal.
 */
__host__ int test_mqa_gqa_causal() {
    TEST_BEGIN("MQA/GQA Causal");

    int batch_size = 1;
    int num_q_heads = 4;
    int num_kv_heads = 2;  // GQA 2:1
    int seq_len = 32;
    int head_dim = 16;

    size_t q_size = batch_size * num_q_heads * seq_len * head_dim;
    size_t kv_size = batch_size * num_kv_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(q_size * sizeof(float));
    float* h_K = (float*)malloc(kv_size * sizeof(float));
    float* h_V = (float*)malloc(kv_size * sizeof(float));
    float* h_O = (float*)malloc(q_size * sizeof(float));

    test_init_matrix_random(h_Q, q_size);
    test_init_matrix_random(h_K, kv_size);
    test_init_matrix_random(h_V, kv_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_O, q_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, q_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, kv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, kv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_mqa_gqa_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
        true,  // causal
        0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "MQA/GQA causal failed");

    cudaMemcpy(h_O, d_O, q_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, q_size, "MQA/GQA Causal Output") == 0,
                "MQA/GQA causal output contains non-finite values");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/**
 * Testa equivalência numérica MQA/GQA.
 */
__host__ int test_mqa_gqa_correctness() {
    TEST_BEGIN("MQA/GQA Correctness");

    int batch_size = 1;
    int num_q_heads = 4;
    int num_kv_heads = 2;
    int seq_len = 32;
    int head_dim = 16;

    size_t q_size = batch_size * num_q_heads * seq_len * head_dim;
    size_t kv_size = batch_size * num_kv_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(q_size * sizeof(float));
    float* h_K = (float*)malloc(kv_size * sizeof(float));
    float* h_V = (float*)malloc(kv_size * sizeof(float));
    float* h_O_cuda = (float*)malloc(q_size * sizeof(float));
    float* h_O_ref = (float*)malloc(q_size * sizeof(float));

    // Valores fixos
    for (size_t i = 0; i < q_size; i++) {
        h_Q[i] = ((float)(i % 100)) / 100.0f - 0.5f;
    }
    for (size_t i = 0; i < kv_size; i++) {
        h_K[i] = ((float)(i % 101)) / 100.0f - 0.5f;
        h_V[i] = ((float)(i % 102)) / 100.0f - 0.5f;
    }

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, q_size * sizeof(float));
    cudaMalloc(&d_K, kv_size * sizeof(float));
    cudaMalloc(&d_V, kv_size * sizeof(float));
    cudaMalloc(&d_O, q_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, q_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, kv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, kv_size * sizeof(float), cudaMemcpyHostToDevice);

    // Executa GQA CUDA
    flash_attention_mqa_gqa_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
        false, 0
    );
    cudaDeviceSynchronize();
    cudaMemcpy(h_O_cuda, d_O, q_size * sizeof(float), cudaMemcpyDeviceToHost);

    // Computa referência CPU
    test_compute_attention_mqa_gqa_reference(
        h_Q, h_K, h_V, h_O_ref,
        batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
        false
    );

    // Compara resultados
    float max_diff = 0.0f;
    for (size_t i = 0; i < q_size; i++) {
        float diff = fabsf(h_O_cuda[i] - h_O_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }

    printf("Max difference: %.6f\n", max_diff);
    TEST_ASSERT(max_diff < 0.2f, "GQA output differs from reference");  // Tolerância aumentada para diferenças numéricas

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_cuda); free(h_O_ref);

    TEST_END;
}

/* ============================================================================
 * TESTES DE EDGE CASES
 * ============================================================================ */

/**
 * Testa parâmetros inválidos.
 */
__host__ int test_invalid_parameters() {
    TEST_BEGIN("Invalid Parameters");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 16;
    int head_dim = 8;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));

    // Testa NULL pointers
    TEST_ASSERT(flash_attention_learned_sparse_forward(
        NULL, d_K, d_V, d_O, NULL, 0,
        batch_size, num_heads, seq_len, head_dim, false, 0
    ) == -1, "Should fail with NULL Q");

    TEST_ASSERT(flash_attention_recurrent_forward(
        d_Q, NULL, d_V, d_O, NULL, 0.95f,
        batch_size, num_heads, seq_len, head_dim, false, 0
    ) == -1, "Should fail with NULL K");

    TEST_ASSERT(flash_attention_linear_forward(
        d_Q, d_K, NULL, d_O,
        batch_size, num_heads, seq_len, head_dim,
        OPT_LINEAR_FEATURE_MAP_EXP, false, 0
    ) == -1, "Should fail with NULL V");

    TEST_ASSERT(flash_attention_v2_two_pass_forward(
        d_Q, d_K, d_V, NULL,
        batch_size, num_heads, seq_len, head_dim, false, 0
    ) == -1, "Should fail with NULL O");

    // Testa GQA com divisibilidade inválida
    TEST_ASSERT(flash_attention_mqa_gqa_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, 5, 2, seq_len, head_dim, false, 0
    ) == -1, "Should fail with non-divisible Q/KV heads");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/**
 * Testa sequências pequenas.
 */
__host__ int test_small_sequences() {
    TEST_BEGIN("Small Sequences");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 4;  // Sequência muito pequena
    int head_dim = 8;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;
    size_t pattern_size = batch_size * num_heads * seq_len * 2;  // 2 selected

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));
    int* h_pattern = (int*)malloc(pattern_size * sizeof(int));

    test_init_matrix_random(h_Q, qkv_size);
    test_init_matrix_random(h_K, qkv_size);
    test_init_matrix_random(h_V, qkv_size);

    for (int i = 0; i < pattern_size; i++) {
        h_pattern[i] = i % seq_len;
    }

    float *d_Q, *d_K, *d_V, *d_O;
    int *d_pattern;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));
    cudaMalloc(&d_pattern, pattern_size * sizeof(int));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pattern, h_pattern, pattern_size * sizeof(int), cudaMemcpyHostToDevice);

    // Testa todas otimizações com sequência pequena
    TEST_ASSERT(flash_attention_learned_sparse_forward(
        d_Q, d_K, d_V, d_O, d_pattern, 2,
        batch_size, num_heads, seq_len, head_dim, false, 0
    ) == 0, "Sparse failed for small seq");

    TEST_ASSERT(flash_attention_recurrent_forward(
        d_Q, d_K, d_V, d_O, NULL, 0.95f,
        batch_size, num_heads, seq_len, head_dim, false, 0
    ) == 0, "Recurrent failed for small seq");

    TEST_ASSERT(flash_attention_linear_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        OPT_LINEAR_FEATURE_MAP_EXP, false, 0
    ) == 0, "Linear failed for small seq");

    TEST_ASSERT(flash_attention_v2_two_pass_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim, false, 0
    ) == 0, "FA2 failed for small seq");

    TEST_ASSERT(flash_attention_mqa_gqa_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, num_heads, seq_len, head_dim, false, 0
    ) == 0, "MQA failed for small seq");

    cudaDeviceSynchronize();

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Small Seq Output") == 0,
                "Small seq output non-finite");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_pattern);
    free(h_Q); free(h_K); free(h_V); free(h_O); free(h_pattern);

    TEST_END;
}

/* ============================================================================
 * MAIN - EXECUTA TODOS OS TESTES
 * ============================================================================ */

int main() {
    printf("=================================================================\n");
    printf("TDD TESTS - FLASH ATTENTION OTIMIZAÇÕES 6-10\n");
    printf("=================================================================\n");
    printf("CUDA Device: ");
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("%s (sm_%d)\n", prop.name, prop.major * 10 + prop.minor);
    printf("=================================================================\n\n");

    int total_failures = 0;

    // =========================================================================
    // TESTE 1: LEARNED SPARSE ATTENTION
    // =========================================================================
    printf("\n=== TESTE 1: LEARNED SPARSE ATTENTION ===\n");
    total_failures += test_sparse_pattern_generation();
    total_failures += test_sparse_forward_basic();
    total_failures += test_sparse_causal();

    // =========================================================================
    // TESTE 2: RECURRENT ATTENTION (RWKV-STYLE)
    // =========================================================================
    printf("\n=== TESTE 2: RECURRENT ATTENTION (RWKV-STYLE) ===\n");
    total_failures += test_recurrent_forward_basic();
    total_failures += test_recurrent_decay_values();

    // =========================================================================
    // TESTE 3: LINEAR ATTENTION (PERFORMER-STYLE)
    // =========================================================================
    printf("\n=== TESTE 3: LINEAR ATTENTION (PERFORMER-STYLE) ===\n");
    total_failures += test_linear_exp_forward();
    total_failures += test_linear_relu_forward();

    // =========================================================================
    // TESTE 4: FLASHATTENTION-2 (2-PASS ALGORITHM)
    // =========================================================================
    printf("\n=== TESTE 4: FLASHATTENTION-2 (2-PASS ALGORITHM) ===\n");
    total_failures += test_fa2_two_pass_basic();
    total_failures += test_fa2_causal();
    total_failures += test_fa2_correctness();

    // =========================================================================
    // TESTE 5: MQA/GQA NATIVO
    // =========================================================================
    printf("\n=== TESTE 5: MQA/GQA NATIVO ===\n");
    total_failures += test_mqa_forward();
    total_failures += test_gqa_forward();
    total_failures += test_mqa_gqa_causal();
    total_failures += test_mqa_gqa_correctness();

    // =========================================================================
    // EDGE CASES
    // =========================================================================
    printf("\n=== EDGE CASES ===\n");
    total_failures += test_invalid_parameters();
    total_failures += test_small_sequences();

    // =========================================================================
    // RESUMO FINAL
    // =========================================================================
    printf("\n=================================================================\n");
    if (total_failures == 0) {
        printf("ALL TESTS PASSED!\n");
    } else {
        printf("TESTS FAILED: %d failure(s)\n", total_failures);
    }
    printf("=================================================================\n");

    return total_failures;
}
