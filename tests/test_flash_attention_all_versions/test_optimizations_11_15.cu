/**
 * =============================================================================
 * TESTES TDD - FLASH ATTENTION OTIMIZAÇÕES 11-15
 * =============================================================================
 *
 * Testes unitários para as 5 otimizações de memória e scheduling:
 * 11. Chunked KV Cache
 * 12. Tensor Core Emulation (FP16)
 * 13. Texture Memory para K/V
 * 14. Constant Memory para Scale
 * 15. Grid-Stride Loop
 *
 * Arquitetura alvo: sm_61 (Pascal)
 * CUDA: 12.9+
 *
 * Metodologia: TDD (Test-Driven Development)
 * - Testes escritos antes da implementação
 * - Cobertura de casos normais e edge cases
 * - Validação de corretude numérica
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-20
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

// Forward declarations das funções otimizadas
#ifdef __cplusplus
extern "C" {
#endif

// Otimização 11: Chunked KV Cache
extern int flash_attention_chunked_kv_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, int chunk_size, cudaStream_t stream
);

// Otimização 12: Tensor Core Emulation (FP16)
extern int flash_attention_fp16_emulated_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);

// Otimização 13: Texture Memory
extern int flash_attention_texture_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);

// Otimização 14: Constant Memory
extern int flash_attention_constant_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);

// Otimização 15: Grid-Stride Loop
extern int flash_attention_grid_stride_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);

// Wrapper unificado
extern int flash_attention_memory_optimized_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, int optimization_id, int chunk_size, cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * CONSTANTES E UTILITÁRIOS DE TESTE
 * ============================================================================ */

#define FA_EPSILON 1e-5f
#define FA_NEG_INF -1e20f

// Tolerância para comparação numérica
#define TEST_TOLERANCE 1e-3f
#define TEST_PASSED 0
#define TEST_FAILED -1

// Macros de teste
#define TEST_ASSERT(condition, message) \
    if (!(condition)) { \
        printf("[FALHOU] %s:%d - %s\n", __FILE__, __LINE__, message); \
        return TEST_FAILED; \
    }

#define TEST_ASSERT_CLOSE(a, b, tol, message) \
    if (fabsf((a) - (b)) > (tol)) { \
        printf("[FALHOU] %s:%d - %s (diff=%f, a=%f, b=%f)\n", \
               __FILE__, __LINE__, message, fabsf((a) - (b)), (a), (b)); \
        return TEST_FAILED; \
    }

/**
 * Inicializa matriz com valores aleatórios.
 */
void init_random_matrix(float* mat, int size, float scale) {
    for (int i = 0; i < size; i++) {
        mat[i] = ((float)rand() / RAND_MAX) * scale;
    }
}

/**
 * Inicializa matriz com zeros.
 */
void init_zero_matrix(float* mat, int size) {
    for (int i = 0; i < size; i++) {
        mat[i] = 0.0f;
    }
}

/**
 * Computa atenção naive (referência para testes).
 */
void reference_attention(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int base_offset = (b * num_heads + h) * seq_len * head_dim;

            for (int q = 0; q < seq_len; q++) {
                float m_i = -1e20f;
                float d_i = 0.0f;

                // First pass: compute max
                for (int k = 0; k < seq_len; k++) {
                    if (causal && k > q) continue;

                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q[base_offset + q * head_dim + d] *
                                 K[base_offset + k * head_dim + d];
                    }
                    score *= scale;
                    m_i = fmaxf(m_i, score);
                }

                // Second pass: compute softmax and output
                for (int d = 0; d < head_dim; d++) {
                    O[base_offset + q * head_dim + d] = 0.0f;
                }

                for (int k = 0; k < seq_len; k++) {
                    if (causal && k > q) continue;

                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q[base_offset + q * head_dim + d] *
                                 K[base_offset + k * head_dim + d];
                    }
                    score *= scale;

                    float exp_score = expf(score - m_i);
                    d_i += exp_score;

                    for (int d = 0; d < head_dim; d++) {
                        O[base_offset + q * head_dim + d] +=
                            exp_score * V[base_offset + k * head_dim + d];
                    }
                }

                // Normalize
                float inv_d = 1.0f / (d_i + FA_EPSILON);
                for (int d = 0; d < head_dim; d++) {
                    O[base_offset + q * head_dim + d] *= inv_d;
                }
            }
        }
    }
}

/**
 * Compara duas matrizes com tolerância.
 */
int compare_matrices(const float* a, const float* b, int size, float tol) {
    int errors = 0;
    for (int i = 0; i < size; i++) {
        float diff = fabsf(a[i] - b[i]);
        if (diff > tol) {
            errors++;
            if (errors <= 5) {
                printf("  Mismatch at [%d]: expected=%f, got=%f, diff=%f\n",
                       i, a[i], b[i], diff);
            }
        }
    }
    return errors;
}

/* ============================================================================
 * TESTE 11: CHUNKED KV CACHE
 * ============================================================================ */

/**
 * Teste 11.1: Teste básico de compilação e execução.
 */
int test_11_1_basic_execution() {
    printf("[TESTE 11.1] Chunked KV Cache - Execução básica\n");

    // Parâmetros pequenos para teste rápido
    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 16;
    int head_dim = 8;
    int chunk_size = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    // Aloca host memory
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    // Aloca device memory
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    // Copia para device
    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    // Executa kernel
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_chunked_kv_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, chunk_size, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    // Sincroniza e copia resultado
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    // Verifica se output não é NaN ou Inf
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(!isnan(h_O[i]), "Output contains NaN");
        TEST_ASSERT(!isinf(h_O[i]), "Output contains Inf");
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 11.1\n\n");
    return TEST_PASSED;
}

/**
 * Teste 11.2: Validação de corretude numérica.
 */
int test_11_2_numerical_correctness() {
    printf("[TESTE 11.2] Chunked KV Cache - Corretude numérica\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 32;
    int head_dim = 16;
    int chunk_size = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_cuda = (float*)malloc(bytes);
    float* h_O_ref = (float*)malloc(bytes);

    // Usa seed fixa para reprodutibilidade
    srand(42);
    init_random_matrix(h_Q, total_size, 0.5f);
    init_random_matrix(h_K, total_size, 0.5f);
    init_random_matrix(h_V, total_size, 0.5f);

    // Computa referência
    reference_attention(h_Q, h_K, h_V, h_O_ref,
                       batch_size, num_heads, seq_len, head_dim, causal);

    // Executa CUDA
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_chunked_kv_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, chunk_size, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_cuda, d_O, bytes, cudaMemcpyDeviceToHost);

    // Compara com referência
    int errors = compare_matrices(h_O_ref, h_O_cuda, total_size, TEST_TOLERANCE);
    printf("  Erros de comparação: %d / %d\n", errors, total_size);

    TEST_ASSERT(errors < total_size * 0.01, "Muitos erros de comparação (>1%%)");

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_cuda); free(h_O_ref);

    printf("[PASSOU] Teste 11.2\n\n");
    return TEST_PASSED;
}

/**
 * Teste 11.3: Edge case - seq_len não divisível por chunk_size.
 */
int test_11_3_non_divisible_seq_len() {
    printf("[TESTE 11.3] Chunked KV Cache - Seq len não divisível\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 17;  // Não divisível por 8
    int head_dim = 8;
    int chunk_size = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_chunked_kv_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, chunk_size, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    // Verifica NaN/Inf
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(!isnan(h_O[i]), "Output contains NaN");
        TEST_ASSERT(!isinf(h_O[i]), "Output contains Inf");
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 11.3\n\n");
    return TEST_PASSED;
}

/**
 * Teste 11.4: Causal masking.
 */
int test_11_4_causal_masking() {
    printf("[TESTE 11.4] Chunked KV Cache - Causal masking\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 16;
    int head_dim = 8;
    int chunk_size = 8;
    bool causal = true;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_cuda = (float*)malloc(bytes);
    float* h_O_ref = (float*)malloc(bytes);

    srand(42);
    init_random_matrix(h_Q, total_size, 0.5f);
    init_random_matrix(h_K, total_size, 0.5f);
    init_random_matrix(h_V, total_size, 0.5f);

    // Referência causal
    reference_attention(h_Q, h_K, h_V, h_O_ref,
                       batch_size, num_heads, seq_len, head_dim, true);

    // CUDA causal
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_chunked_kv_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        true, chunk_size, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_cuda, d_O, bytes, cudaMemcpyDeviceToHost);

    int errors = compare_matrices(h_O_ref, h_O_cuda, total_size, TEST_TOLERANCE);
    printf("  Erros de comparação: %d / %d\n", errors, total_size);

    TEST_ASSERT(errors < total_size * 0.01, "Muitos erros de comparação");

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_cuda); free(h_O_ref);

    printf("[PASSOU] Teste 11.4\n\n");
    return TEST_PASSED;
}

/* ============================================================================
 * TESTE 12: TENSOR CORE EMULATION (FP16)
 * ============================================================================ */

/**
 * Teste 12.1: Execução básica.
 */
int test_12_1_basic_execution() {
    printf("[TESTE 12.1] Tensor Core Emulation - Execução básica\n");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 16;
    int head_dim = 8;  // Deve ser par para half2
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_fp16_emulated_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    // Verifica NaN/Inf
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(!isnan(h_O[i]), "Output contains NaN");
        TEST_ASSERT(!isinf(h_O[i]), "Output contains Inf");
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 12.1\n\n");
    return TEST_PASSED;
}

/**
 * Teste 12.2: Validação head_dim par.
 */
int test_12_2_even_head_dim_validation() {
    printf("[TESTE 12.2] Tensor Core Emulation - Validação head_dim par\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 16;
    int head_dim = 7;  // Ímpar - deve falhar
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_fp16_emulated_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == -1, "Deveria falhar para head_dim ímpar");

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 12.2\n\n");
    return TEST_PASSED;
}

/**
 * Teste 12.3: Corretude numérica (tolerância maior para FP16).
 */
int test_12_3_numerical_correctness() {
    printf("[TESTE 12.3] Tensor Core Emulation - Corretude numérica\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 16;
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_cuda = (float*)malloc(bytes);
    float* h_O_ref = (float*)malloc(bytes);

    srand(42);
    init_random_matrix(h_Q, total_size, 0.5f);
    init_random_matrix(h_K, total_size, 0.5f);
    init_random_matrix(h_V, total_size, 0.5f);

    reference_attention(h_Q, h_K, h_V, h_O_ref,
                       batch_size, num_heads, seq_len, head_dim, causal);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_fp16_emulated_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_cuda, d_O, bytes, cudaMemcpyDeviceToHost);

    // Tolerância maior para FP16
    int errors = compare_matrices(h_O_ref, h_O_cuda, total_size, TEST_TOLERANCE * 10);
    printf("  Erros de comparação: %d / %d\n", errors, total_size);

    TEST_ASSERT(errors < total_size * 0.05, "Muitos erros de comparação");

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_cuda); free(h_O_ref);

    printf("[PASSOU] Teste 12.3\n\n");
    return TEST_PASSED;
}

/* ============================================================================
 * TESTE 13: TEXTURE MEMORY PARA K/V
 * ============================================================================ */

/**
 * Teste 13.1: Execução básica.
 */
int test_13_1_basic_execution() {
    printf("[TESTE 13.1] Texture Memory - Execução básica\n");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 16;
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_texture_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    // Verifica NaN/Inf
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(!isnan(h_O[i]), "Output contains NaN");
        TEST_ASSERT(!isinf(h_O[i]), "Output contains Inf");
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 13.1\n\n");
    return TEST_PASSED;
}

/**
 * Teste 13.2: Corretude numérica.
 */
int test_13_2_numerical_correctness() {
    printf("[TESTE 13.2] Texture Memory - Corretude numérica\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 16;
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_cuda = (float*)malloc(bytes);
    float* h_O_ref = (float*)malloc(bytes);

    srand(42);
    init_random_matrix(h_Q, total_size, 0.5f);
    init_random_matrix(h_K, total_size, 0.5f);
    init_random_matrix(h_V, total_size, 0.5f);

    reference_attention(h_Q, h_K, h_V, h_O_ref,
                       batch_size, num_heads, seq_len, head_dim, causal);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_texture_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_cuda, d_O, bytes, cudaMemcpyDeviceToHost);

    int errors = compare_matrices(h_O_ref, h_O_cuda, total_size, TEST_TOLERANCE);
    printf("  Erros de comparação: %d / %d\n", errors, total_size);

    TEST_ASSERT(errors < total_size * 0.01, "Muitos erros de comparação");

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_cuda); free(h_O_ref);

    printf("[PASSOU] Teste 13.2\n\n");
    return TEST_PASSED;
}

/* ============================================================================
 * TESTE 14: CONSTANT MEMORY PARA SCALE
 * ============================================================================ */

/**
 * Teste 14.1: Execução básica.
 */
int test_14_1_basic_execution() {
    printf("[TESTE 14.1] Constant Memory - Execução básica\n");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 16;
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_constant_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    // Verifica NaN/Inf
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(!isnan(h_O[i]), "Output contains NaN");
        TEST_ASSERT(!isinf(h_O[i]), "Output contains Inf");
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 14.1\n\n");
    return TEST_PASSED;
}

/**
 * Teste 14.2: Corretude numérica.
 */
int test_14_2_numerical_correctness() {
    printf("[TESTE 14.2] Constant Memory - Corretude numérica\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 16;
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_cuda = (float*)malloc(bytes);
    float* h_O_ref = (float*)malloc(bytes);

    srand(42);
    init_random_matrix(h_Q, total_size, 0.5f);
    init_random_matrix(h_K, total_size, 0.5f);
    init_random_matrix(h_V, total_size, 0.5f);

    reference_attention(h_Q, h_K, h_V, h_O_ref,
                       batch_size, num_heads, seq_len, head_dim, causal);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_constant_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_cuda, d_O, bytes, cudaMemcpyDeviceToHost);

    int errors = compare_matrices(h_O_ref, h_O_cuda, total_size, TEST_TOLERANCE);
    printf("  Erros de comparação: %d / %d\n", errors, total_size);

    TEST_ASSERT(errors < total_size * 0.01, "Muitos erros de comparação");

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_cuda); free(h_O_ref);

    printf("[PASSOU] Teste 14.2\n\n");
    return TEST_PASSED;
}

/* ============================================================================
 * TESTE 15: GRID-STRIDE LOOP
 * ============================================================================ */

/**
 * Teste 15.1: Execução básica.
 */
int test_15_1_basic_execution() {
    printf("[TESTE 15.1] Grid-Stride Loop - Execução básica\n");

    int batch_size = 1;
    int num_heads = 2;
    int seq_len = 16;
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_grid_stride_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    // Verifica NaN/Inf
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(!isnan(h_O[i]), "Output contains NaN");
        TEST_ASSERT(!isinf(h_O[i]), "Output contains Inf");
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 15.1\n\n");
    return TEST_PASSED;
}

/**
 * Teste 15.2: Escalabilidade para seq_len grande.
 */
int test_15_2_large_seq_len() {
    printf("[TESTE 15.2] Grid-Stride Loop - Seq len grande\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 256;  // Grande para testar grid-stride
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);
    init_random_matrix(h_K, total_size, 1.0f);
    init_random_matrix(h_V, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    int result = flash_attention_grid_stride_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    TEST_ASSERT(result == 0, "Kernel execution failed");

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    // Verifica NaN/Inf
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(!isnan(h_O[i]), "Output contains NaN");
        TEST_ASSERT(!isinf(h_O[i]), "Output contains Inf");
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste 15.2\n\n");
    return TEST_PASSED;
}

/* ============================================================================
 * TESTE DE INTEGRAÇÃO: WRAPPER UNIFICADO
 * ============================================================================ */

/**
 * Teste de integração: Wrapper unificado.
 */
int test_integration_unified_wrapper() {
    printf("[TESTE INTEGRAÇÃO] Wrapper unificado\n");

    int batch_size = 1;
    int num_heads = 1;
    int seq_len = 16;
    int head_dim = 8;
    bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_random_matrix(h_Q, total_size, 1.0f);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Testa todas as otimizações via wrapper
    int optimizations[] = {11, 12, 13, 14, 15};
    for (int i = 0; i < 5; i++) {
        int result = flash_attention_memory_optimized_forward(
            d_Q, d_K, d_V, d_O,
            batch_size, num_heads, seq_len, head_dim,
            causal, optimizations[i], 8, stream
        );

        TEST_ASSERT(result == 0, "Wrapper failed para otimização %d", optimizations[i]);

        cudaStreamSynchronize(stream);
        cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

        // Verifica NaN/Inf
        for (int j = 0; j < total_size; j++) {
            TEST_ASSERT(!isnan(h_O[j]), "NaN na otimização %d", optimizations[i]);
            TEST_ASSERT(!isinf(h_O[j]), "Inf na otimização %d", optimizations[i]);
        }
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("[PASSOU] Teste de integração\n\n");
    return TEST_PASSED;
}

/* ============================================================================
 * MAIN: EXECUTA TODOS OS TESTES
 * ============================================================================ */

int main() {
    printf("============================================================\n");
    printf("TESTES TDD - FLASH ATTENTION OTIMIZAÇÕES 11-15\n");
    printf("============================================================\n\n");

    // Verifica dispositivo CUDA
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    printf("Dispositivo: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("============================================================\n\n");

    int passed = 0;
    int failed = 0;

    // Testes Otimização 11: Chunked KV Cache
    if (test_11_1_basic_execution() == TEST_PASSED) passed++; else failed++;
    if (test_11_2_numerical_correctness() == TEST_PASSED) passed++; else failed++;
    if (test_11_3_non_divisible_seq_len() == TEST_PASSED) passed++; else failed++;
    if (test_11_4_causal_masking() == TEST_PASSED) passed++; else failed++;

    // Testes Otimização 12: Tensor Core Emulation
    if (test_12_1_basic_execution() == TEST_PASSED) passed++; else failed++;
    if (test_12_2_even_head_dim_validation() == TEST_PASSED) passed++; else failed++;
    if (test_12_3_numerical_correctness() == TEST_PASSED) passed++; else failed++;

    // Testes Otimização 13: Texture Memory
    if (test_13_1_basic_execution() == TEST_PASSED) passed++; else failed++;
    if (test_13_2_numerical_correctness() == TEST_PASSED) passed++; else failed++;

    // Testes Otimização 14: Constant Memory
    if (test_14_1_basic_execution() == TEST_PASSED) passed++; else failed++;
    if (test_14_2_numerical_correctness() == TEST_PASSED) passed++; else failed++;

    // Testes Otimização 15: Grid-Stride Loop
    if (test_15_1_basic_execution() == TEST_PASSED) passed++; else failed++;
    if (test_15_2_large_seq_len() == TEST_PASSED) passed++; else failed++;

    // Teste de integração
    if (test_integration_unified_wrapper() == TEST_PASSED) passed++; else failed++;

    // Resumo
    printf("============================================================\n");
    printf("RESUMO DOS TESTES\n");
    printf("============================================================\n");
    printf("Passaram: %d\n", passed);
    printf("Falharam: %d\n", failed);
    printf("Total: %d\n", passed + failed);
    printf("============================================================\n");

    if (failed == 0) {
        printf("TODOS OS TESTES PASSARAM!\n");
        return 0;
    } else {
        printf("ALGUNS TESTES FALHARAM!\n");
        return 1;
    }
}
