/**
 * =============================================================================
 * TESTES - FLASH ATTENTION OTIMIZAÇÕES 16-20 (SINCRONIZAÇÃO E MEMÓRIA)
 * =============================================================================
 *
 * Testes unitários para as 5 otimizações de sincronização e memória:
 * 16. Cooperative Groups - API moderna de sync
 * 17. Device-Side Launch - Kernels lançam kernels
 * 18. Peer-to-Peer Memory Copy - GPU-direct P2P
 * 19. L1 Cache Hint (__ldg) - Read-only cache
 * 20. Shared Memory Banking Otimizado - Padding anti-conflicts
 *
 * Arquitetura alvo: sm_61 (Pascal)
 * CUDA: 12.9+
 *
 * Princípios:
 * - TDD (testes antes da implementação)
 * - SEM dependências externas
 * - Cobertura de edge cases
 * - Validação de corretude numérica
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-20
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <assert.h>

#ifdef _WIN32
    #define TEST_EXPORT __declspec(dllimport)
#else
    #define TEST_EXPORT __attribute__((visibility("default")))
#endif

namespace cg = cooperative_groups;

/* ============================================================================
 * CONSTANTES DE TESTE
 * ============================================================================ */

#define TEST_BATCH_SIZE 2
#define TEST_NUM_HEADS 4
#define TEST_SEQ_LEN 64
#define TEST_HEAD_DIM 32
#define TEST_EPSILON 1e-4f
#define TEST_TOLERANCE 5e-3f  // Tolerância para erro relativo

#define TEST_SEQ_LEN_SMALL 16
#define TEST_HEAD_DIM_SMALL 8

#define TEST_MAX_GPU_DEVICES 8

/* ============================================================================
 * FORWARD DECLARATIONS DAS FUNÇÕES SOB TESTE
 * ============================================================================ */

// Otimização 16: Cooperative Groups
extern "C" {
    __host__ int flash_attention_cooperative_forward(
        const float* Q,
        const float* K,
        const float* V,
        float* O,
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim,
        bool causal,
        cudaStream_t stream
    );
}

// Otimização 17: Device-Side Launch
extern "C" {
    __host__ int flash_attention_device_launch_forward(
        const float* Q,
        const float* K,
        const float* V,
        float* O,
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim,
        bool causal,
        cudaStream_t stream
    );
}

// Otimização 18: P2P Memory Copy
extern "C" {
    __host__ int flash_attention_p2p_forward(
        const float* Q,
        const float* K,
        const float* V,
        float* O,
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim,
        bool causal,
        int src_device,
        int dst_device,
        cudaStream_t stream
    );
}

// Otimização 19: L1 Cache Hint (__ldg)
extern "C" {
    __host__ int flash_attention_ldg_forward(
        const float* Q,
        const float* K,
        const float* V,
        float* O,
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim,
        bool causal,
        cudaStream_t stream
    );
}

// Otimização 20: Shared Memory Banking Otimizado
extern "C" {
    __host__ int flash_attention_smem_banked_forward(
        const float* Q,
        const float* K,
        const float* V,
        float* O,
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim,
        bool causal,
        cudaStream_t stream
    );
}

// Função unificada
extern "C" {
    __host__ int flash_attention_sync_memory_optimized_forward(
        const float* Q,
        const float* K,
        const float* V,
        float* O,
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim,
        bool causal,
        int optimization_id,
        cudaStream_t stream
    );
}

/* ============================================================================
 * FUNÇÕES AUXILIARES DE TESTE
 * ============================================================================ */

/**
 * Inicializa matriz com valores sequenciais para teste.
 */
__host__ void init_matrix_sequential(float* mat, int size, float start_val) {
    for (int i = 0; i < size; i++) {
        mat[i] = start_val + (float)i * 0.01f;
    }
}

/**
 * Inicializa matriz com valores aleatórios determinísticos.
 */
__host__ void init_matrix_random(float* mat, int size, unsigned int seed) {
    unsigned int state = seed;
    for (int i = 0; i < size; i++) {
        // LCG simple para reproducibilidade
        state = state * 1103515245 + 12345;
        float val = ((float)(state & 0xFFFF)) / 65535.0f - 0.5f;
        mat[i] = val * 0.1f;  // Escala para valores pequenos
    }
}

/**
 * Zera matriz.
 */
__host__ void init_matrix_zero(float* mat, int size) {
    for (int i = 0; i < size; i++) {
        mat[i] = 0.0f;
    }
}

/**
 * Calcula referência de atenção naive (CPU).
 */
__host__ void attention_naive_reference(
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

                // Primeiro pass: computa max para estabilidade numérica
                for (int k = 0; k < seq_len; k++) {
                    if (causal && k > q) continue;

                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q[base_offset + q * head_dim + d] *
                                 K[base_offset + k * head_dim + d];
                    }
                    score *= scale;
                    max_score = fmaxf(max_score, score);
                }

                // Segundo pass: computa softmax e acumula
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

                    float exp_score = expf(score - max_score);
                    sum_exp += exp_score;

                    for (int d = 0; d < head_dim; d++) {
                        O[base_offset + q * head_dim + d] +=
                            exp_score * V[base_offset + k * head_dim + d];
                    }
                }

                // Normaliza
                for (int d = 0; d < head_dim; d++) {
                    O[base_offset + q * head_dim + d] /= (sum_exp + 1e-6f);
                }
            }
        }
    }
}

/**
 * Compara duas matrizes com tolerância.
 */
__host__ bool compare_matrices(
    const float* expected,
    const float* actual,
    int size,
    float tolerance,
    char* error_msg,
    int error_msg_size
) {
    int max_error_idx = -1;
    float max_error = 0.0f;

    for (int i = 0; i < size; i++) {
        float diff = fabsf(expected[i] - actual[i]);
        float rel_diff = (fabsf(expected[i]) > 1e-6f) ?
                         diff / fabsf(expected[i]) : diff;

        if (rel_diff > tolerance) {
            if (rel_diff > max_error) {
                max_error = rel_diff;
                max_error_idx = i;
            }
        }
    }

    if (max_error_idx >= 0) {
        snprintf(error_msg, error_msg_size,
                 "Maior erro: idx=%d, expected=%.6f, actual=%.6f, rel_error=%.6f",
                 max_error_idx, expected[max_error_idx], actual[max_error_idx], max_error);
        return false;
    }

    return true;
}

/**
 * Verifica se valores são finitos (não NaN, não Inf).
 */
__host__ bool check_finite(const float* mat, int size, char* error_msg, int error_msg_size) {
    for (int i = 0; i < size; i++) {
        if (!isfinite(mat[i])) {
            snprintf(error_msg, error_msg_size,
                     "Valor não-finito no índice %d: %f", i, mat[i]);
            return false;
        }
    }
    return true;
}

/* ============================================================================
 * TESTE 16: COOPERATIVE GROUPS
 * ============================================================================ */

__host__ bool test_cooperative_groups_basic(void) {
    printf("Teste 16.1: Cooperative Groups - Básico... ");

    const int batch_size = TEST_BATCH_SIZE;
    const int num_heads = TEST_NUM_HEADS;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    // Aloca host
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    // Inicializa
    init_matrix_random(h_Q, total_size, 42);
    init_matrix_random(h_K, total_size, 43);
    init_matrix_random(h_V, total_size, 44);

    // Computa referência CPU
    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
                              batch_size, num_heads, seq_len, head_dim, causal);

    // Aloca device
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

    int result = flash_attention_cooperative_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);

    // Copia resultado
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    // Valida
    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_cooperative_groups_causal(void) {
    printf("Teste 16.2: Cooperative Groups - Causal Mask... ");

    const int batch_size = 1;
    const int num_heads = 2;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = true;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 100);
    init_matrix_random(h_K, total_size, 101);
    init_matrix_random(h_V, total_size, 102);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_cooperative_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_cooperative_groups_large_tile(void) {
    printf("Teste 16.3: Cooperative Groups - Tile Grande... ");

    const int batch_size = 1;
    const int num_heads = 1;
    const int seq_len = TEST_SEQ_LEN;
    const int head_dim = TEST_HEAD_DIM;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 200);
    init_matrix_random(h_K, total_size, 201);
    init_matrix_random(h_V, total_size, 202);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_cooperative_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

/* ============================================================================
 * TESTE 17: DEVICE-SIDE LAUNCH
 * ============================================================================ */

__host__ bool test_device_launch_basic(void) {
    printf("Teste 17.1: Device-Side Launch - Básico... ");

    const int batch_size = TEST_BATCH_SIZE;
    const int num_heads = TEST_NUM_HEADS;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 300);
    init_matrix_random(h_K, total_size, 301);
    init_matrix_random(h_V, total_size, 302);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_device_launch_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_device_launch_multiple_batches(void) {
    printf("Teste 17.2: Device-Side Launch - Múltiplos Batches... ");

    const int batch_size = 4;
    const int num_heads = 2;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 400);
    init_matrix_random(h_K, total_size, 401);
    init_matrix_random(h_V, total_size, 402);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_device_launch_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

/* ============================================================================
 * TESTE 18: P2P MEMORY COPY (Multi-GPU)
 * ============================================================================ */

__host__ bool test_p2p_single_gpu(void) {
    printf("Teste 18.1: P2P Memory Copy - Single GPU (fallback)... ");

    const int batch_size = TEST_BATCH_SIZE;
    const int num_heads = TEST_NUM_HEADS;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;
    const int device = 0;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 500);
    init_matrix_random(h_K, total_size, 501);
    init_matrix_random(h_V, total_size, 502);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    // Testa com mesmo device (fallback)
    int result = flash_attention_p2p_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, device, device, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_p2p_null_pointers(void) {
    printf("Teste 18.2: P2P Memory Copy - Null Pointers... ");

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Testa com ponteiros NULL
    int result = flash_attention_p2p_forward(
        NULL, NULL, NULL, NULL,
        TEST_BATCH_SIZE, TEST_NUM_HEADS, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, 0, 0, stream
    );

    cudaStreamDestroy(stream);

    bool pass = (result == -1);  // Deve retornar erro

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: Esperado retorno -1 para NULL pointers\n");
    }

    return pass;
}

/* ============================================================================
 * TESTE 19: L1 CACHE HINT (__ldg)
 * ============================================================================ */

__host__ bool test_ldg_basic(void) {
    printf("Teste 19.1: L1 Cache Hint (__ldg) - Básico... ");

    const int batch_size = TEST_BATCH_SIZE;
    const int num_heads = TEST_NUM_HEADS;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 600);
    init_matrix_random(h_K, total_size, 601);
    init_matrix_random(h_V, total_size, 602);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_ldg_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_ldg_causal(void) {
    printf("Teste 19.2: L1 Cache Hint (__ldg) - Causal Mask... ");

    const int batch_size = 1;
    const int num_heads = 2;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = true;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 700);
    init_matrix_random(h_K, total_size, 701);
    init_matrix_random(h_V, total_size, 702);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_ldg_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_ldg_read_only_cache(void) {
    printf("Teste 19.3: L1 Cache Hint - Read-Only Cache Path... ");

    const int batch_size = 1;
    const int num_heads = 1;
    const int seq_len = TEST_SEQ_LEN;
    const int head_dim = TEST_HEAD_DIM;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 800);
    init_matrix_random(h_K, total_size, 801);
    init_matrix_random(h_V, total_size, 802);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_ldg_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

/* ============================================================================
 * TESTE 20: SHARED MEMORY BANKING OTIMIZADO
 * ============================================================================ */

__host__ bool test_smem_banked_basic(void) {
    printf("Teste 20.1: Shared Memory Banking - Básico... ");

    const int batch_size = TEST_BATCH_SIZE;
    const int num_heads = TEST_NUM_HEADS;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 900);
    init_matrix_random(h_K, total_size, 901);
    init_matrix_random(h_V, total_size, 902);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_smem_banked_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_smem_banked_padding(void) {
    printf("Teste 20.2: Shared Memory Banking - Padding Anti-Conflicts... ");

    const int batch_size = 1;
    const int num_heads = 1;
    const int seq_len = 32;
    const int head_dim = 32;  // head_dim = 32 causa bank conflicts sem padding
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 1000);
    init_matrix_random(h_K, total_size, 1001);
    init_matrix_random(h_V, total_size, 1002);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_smem_banked_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

__host__ bool test_smem_banked_large_seq(void) {
    printf("Teste 20.3: Shared Memory Banking - Sequência Longa... ");

    const int batch_size = 1;
    const int num_heads = 1;
    const int seq_len = TEST_SEQ_LEN;
    const int head_dim = TEST_HEAD_DIM;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 1100);
    init_matrix_random(h_K, total_size, 1101);
    init_matrix_random(h_V, total_size, 1102);

    attention_naive_reference(h_Q, h_K, h_V, h_O_cpu,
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

    int result = flash_attention_smem_banked_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, stream
    );

    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

    char error_msg[256];
    bool pass = (result == 0);

    if (pass) {
        pass = check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg));
    }

    if (pass) {
        pass = compare_matrices(h_O_cpu, h_O_gpu, total_size, TEST_TOLERANCE,
                                error_msg, sizeof(error_msg));
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: %s\n", error_msg);
    }

    return pass;
}

/* ============================================================================
 * TESTE UNIFICADO: DISPATCHER
 * ============================================================================ */

__host__ bool test_unified_dispatcher(void) {
    printf("Teste 21.1: Unified Dispatcher - Todas Otimizações... ");

    const int batch_size = 1;
    const int num_heads = 2;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 1200);
    init_matrix_random(h_K, total_size, 1201);
    init_matrix_random(h_V, total_size, 1202);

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

    bool all_pass = true;

    // Testa todas as 5 otimizações
    for (int opt_id = 16; opt_id <= 20; opt_id++) {
        int result = flash_attention_sync_memory_optimized_forward(
            d_Q, d_K, d_V, d_O,
            batch_size, num_heads, seq_len, head_dim,
            causal, opt_id, stream
        );

        cudaStreamSynchronize(stream);

        if (result != 0) {
            printf("FAIL (optimização %d retornou erro)\n", opt_id);
            all_pass = false;
            break;
        }

        float* h_O_gpu = (float*)malloc(bytes);
        cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);

        char error_msg[256];
        if (!check_finite(h_O_gpu, total_size, error_msg, sizeof(error_msg))) {
            printf("FAIL (optimização %d: %s)\n", opt_id, error_msg);
            all_pass = false;
            free(h_O_gpu);
            break;
        }

        free(h_O_gpu);
    }

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    printf("%s\n", all_pass ? "PASS" : "FAIL");

    return all_pass;
}

__host__ bool test_unified_dispatcher_invalid_id(void) {
    printf("Teste 21.2: Unified Dispatcher - ID Inválido... ");

    const int batch_size = 1;
    const int num_heads = 1;
    const int seq_len = TEST_SEQ_LEN_SMALL;
    const int head_dim = TEST_HEAD_DIM_SMALL;
    const bool causal = false;

    int total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    init_matrix_random(h_Q, total_size, 1300);
    init_matrix_random(h_K, total_size, 1301);
    init_matrix_random(h_V, total_size, 1302);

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

    // Testa ID inválido (deve retornar erro)
    int result = flash_attention_sync_memory_optimized_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        causal, 99, stream  // ID inválido
    );

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    bool pass = (result == -1);  // Deve retornar erro

    printf("%s\n", pass ? "PASS" : "FAIL");
    if (!pass) {
        printf("  Erro: Esperado retorno -1 para ID inválido\n");
    }

    return pass;
}

/* ============================================================================
 * MAIN - EXECUTA TODOS OS TESTES
 * ============================================================================ */

int main(int argc, char** argv) {
    printf("=============================================================\n");
    printf("TESTES - FLASH ATTENTION OTIMIZAÇÕES 16-20\n");
    printf("=============================================================\n\n");

    // Verifica dispositivo CUDA
    int device_count = 0;
    cudaGetDeviceCount(&device_count);

    if (device_count == 0) {
        printf("ERRO: Nenhum dispositivo CUDA encontrado\n");
        return 1;
    }

    printf("Dispositivos CUDA encontrados: %d\n", (int)device_count);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Device 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf("Shared Memory: %d KB\n", prop.sharedMemPerBlock / 1024);
    printf("Warp Size: %d\n", prop.warpSize);
    printf("\n");

    int total_tests = 0;
    int passed_tests = 0;

    // Teste 16: Cooperative Groups
    printf("--- Teste 16: Cooperative Groups ---\n");
    total_tests += 3;
    if (test_cooperative_groups_basic()) passed_tests++;
    if (test_cooperative_groups_causal()) passed_tests++;
    if (test_cooperative_groups_large_tile()) passed_tests++;
    printf("\n");

    // Teste 17: Device-Side Launch
    printf("--- Teste 17: Device-Side Launch ---\n");
    total_tests += 2;
    if (test_device_launch_basic()) passed_tests++;
    if (test_device_launch_multiple_batches()) passed_tests++;
    printf("\n");

    // Teste 18: P2P Memory Copy
    printf("--- Teste 18: P2P Memory Copy ---\n");
    total_tests += 2;
    if (test_p2p_single_gpu()) passed_tests++;
    if (test_p2p_null_pointers()) passed_tests++;
    printf("\n");

    // Teste 19: L1 Cache Hint (__ldg)
    printf("--- Teste 19: L1 Cache Hint (__ldg) ---\n");
    total_tests += 3;
    if (test_ldg_basic()) passed_tests++;
    if (test_ldg_causal()) passed_tests++;
    if (test_ldg_read_only_cache()) passed_tests++;
    printf("\n");

    // Teste 20: Shared Memory Banking Otimizado
    printf("--- Teste 20: Shared Memory Banking Otimizado ---\n");
    total_tests += 3;
    if (test_smem_banked_basic()) passed_tests++;
    if (test_smem_banked_padding()) passed_tests++;
    if (test_smem_banked_large_seq()) passed_tests++;
    printf("\n");

    // Teste Unificado: Dispatcher
    printf("--- Teste 21: Unified Dispatcher ---\n");
    total_tests += 2;
    if (test_unified_dispatcher()) passed_tests++;
    if (test_unified_dispatcher_invalid_id()) passed_tests++;
    printf("\n");

    // Resumo
    printf("=============================================================\n");
    printf("RESUMO: %d/%d testes passaram\n", passed_tests, total_tests);
    printf("=============================================================\n");

    return (passed_tests == total_tests) ? 0 : 1;
}
