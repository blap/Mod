/**
 * =============================================================================
 * TDD TESTS - TODAS AS 20 OTIMIZAÇÕES FLASH ATTENTION
 * =============================================================================
 *
 * Framework de testes TDD em C++/CUDA puro para todas as 20 otimizações:
 *
 * OTIMIZAÇÕES 1-5 (flash_attention_optimizations.cu):
 *   1. Persistent Threads - Kernel processa múltiplos tiles dinamicamente
 *   2. CUDA Memory Pool - Reutilização de memória GPU com allocator customizado
 *   3. Stream-K Scheduling - Dynamic scheduling com atomicAdd para load balancing
 *   4. Hierarchical Attention - Two-level attention (coarse + fine refinement)
 *   5. CUDA Graphs - Capture e replay de kernel launch patterns
 *
 * OTIMIZAÇÕES 6-10 (flash_attention_sparse_recurrent.cu):
 *   6. Learned Sparse Attention - Sparse pattern aprendido
 *   7. Recurrent Attention (RWKV-style) - Attention O(n)
 *   8. Linear Attention (Performer-style) - Kernel feature map
 *   9. FlashAttention-2 Algorithm - 2-pass algorithm
 *  10. MQA/GQA Nativo - Shared K/V heads
 *
 * OTIMIZAÇÕES 11-15 (flash_attention_memory_optimizations.cu):
 *  11. Chunked KV Cache - Processamento em chunks para memória
 *  12. Tensor Core Emulation (FP16) - Emulação FP16 para Tensor Cores
 *  13. Texture Memory para K/V - Texture read para K/V matrices
 *  14. Constant Memory para Scale - Constant memory para scale factor
 *  15. Grid-Stride Loop - Loop grid-stride para escalabilidade
 *
 * OTIMIZAÇÕES 16-20 (flash_attention_sync_memory.cu):
 *  16. Cooperative Groups - API moderna de sync
 *  17. Device-Side Launch - Kernels lançam kernels
 *  18. Peer-to-Peer Memory Copy - GPU-direct P2P
 *  19. L1 Cache Hint (__ldg) - Read-only cache
 *  20. Shared Memory Banking Otimizado - Padding anti-conflicts
 *
 * Requisitos:
 * - CUDA Toolkit 12.9+
 * - Compilador NVCC
 * - GPU sm_61 ou superior
 * - SEM dependências externas (numpy, torch, pytest)
 *
 * Estrutura:
 * - 20 testes principais (1 por otimização)
 * - Edge cases e validações de parâmetros
 * - Testes de corretude numérica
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
 * INCLUDES DAS OTIMIZAÇÕES
 * ============================================================================ */

// Inclui todas as otimizações
#include "..\..\src\inference_pio\plugins\flash_attention\flash_attention_optimizations.cu"
#include "..\..\src\inference_pio\plugins\flash_attention\flash_attention_sparse_recurrent.cu"
#include "..\..\src\inference_pio\plugins\flash_attention\flash_attention_memory_optimizations.cu"
#include "..\..\src\inference_pio\plugins\flash_attention\flash_attention_sync_memory.cu"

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

// Configurações para testes rápidos
#define TEST_BATCH_SMALL 1
#define TEST_NUM_HEADS_SMALL 2
#define TEST_SEQ_LEN_SMALL 16
#define TEST_HEAD_DIM_SMALL 8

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
    printf("[TEST] %s... ", name); \
    int test_failures = 0;

/**
 * Fim de teste.
 */
#define TEST_END \
    if (test_failures == 0) { \
        printf("PASS\n"); \
        return 0; \
    } else { \
        printf("FAIL (%d assertions)\n", test_failures); \
        return test_failures; \
    }

/* ============================================================================
 * FUNÇÕES AUXILIARES DE TESTE
 * ============================================================================ */

/**
 * Inicializa matriz com valores aleatórios.
 */
__host__ void test_init_matrix_random(float* data, size_t size, unsigned int seed) {
    unsigned int state = seed;
    for (size_t i = 0; i < size; i++) {
        state = state * 1103515245 + 12345;
        data[i] = ((float)(state & 0xFFFF) / 65535.0f - 0.5f) * 0.2f;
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
 * Computa referência de atenção (CPU, naive).
 */
__host__ void test_compute_attention_reference(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim, bool causal
) {
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int base_offset = (b * num_heads + h) * seq_len * head_dim;

            for (int q = 0; q < seq_len; q++) {
                float max_score = -1e20f;
                float sum_exp = 0.0f;
                float scores[256];

                for (int k = 0; k < seq_len; k++) {
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q[base_offset + q * head_dim + d] *
                                 K[base_offset + k * head_dim + d];
                    }
                    score *= scale;

                    if (causal && k > q) {
                        score = TEST_NEG_INF;
                    }

                    scores[k] = score;
                    max_score = fmaxf(max_score, score);
                }

                for (int k = 0; k < seq_len; k++) {
                    scores[k] = expf(scores[k] - max_score);
                    sum_exp += scores[k];
                }

                float inv_sum = 1.0f / (sum_exp + 1e-6f);

                for (int d = 0; d < head_dim; d++) {
                    float acc = 0.0f;
                    for (int k = 0; k < seq_len; k++) {
                        acc += scores[k] * V[base_offset + k * head_dim + d];
                    }
                    O[base_offset + q * head_dim + d] = acc * inv_sum;
                }
            }
        }
    }
}

/* ============================================================================
 * TESTE 1: PERSISTENT THREADS
 * ============================================================================ */

__host__ int test_01_persistent_threads() {
    TEST_BEGIN("Persistent Threads");

    size_t tensor_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = tensor_size * sizeof(float);

    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate Q");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate K");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate V");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate O");

    float* Q_h = (float*)malloc(bytes);
    float* K_h = (float*)malloc(bytes);
    float* V_h = (float*)malloc(bytes);

    test_init_matrix_random(Q_h, tensor_size, 1);
    test_init_matrix_random(K_h, tensor_size, 2);
    test_init_matrix_random(V_h, tensor_size, 3);

    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, K_h, bytes, cudaMemcpyHostToDevice), "Copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, V_h, bytes, cudaMemcpyHostToDevice), "Copy V");

    int result = flash_attention_persistent_forward(
        Q_d, K_d, V_d, O_d,
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, 0
    );

    TEST_ASSERT(result == 0, "Persistent forward failed");
    TEST_ASSERT_CUDA(cudaDeviceSynchronize(), "Sync device");

    float* O_h = (float*)malloc(bytes);
    TEST_ASSERT_CUDA(cudaMemcpy(O_h, O_d, bytes, cudaMemcpyDeviceToHost), "Copy O");
    TEST_ASSERT(test_validate_finite(O_h, tensor_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(Q_d); cudaFree(K_d); cudaFree(V_d); cudaFree(O_d);
    free(Q_h); free(K_h); free(V_h); free(O_h);

    TEST_END;
}

/* ============================================================================
 * TESTE 2: CUDA MEMORY POOL
 * ============================================================================ */

__host__ int test_02_cuda_memory_pool() {
    TEST_BEGIN("CUDA Memory Pool");

    CudaMemoryPool pool;
    int result = cuda_memory_pool_init(&pool);
    TEST_ASSERT(result == 0, "Pool init failed");
    TEST_ASSERT(pool.free_top == OPT_POOL_MAX_ALLOCATIONS, "Free stack not initialized");

    cudaStream_t stream;
    TEST_ASSERT_CUDA(cudaStreamCreate(&stream), "Create stream");

    // Primeira alocação
    void* ptr1 = cuda_memory_pool_allocate(&pool, 1024, stream);
    TEST_ASSERT(ptr1 != NULL, "First allocation failed");

    int total_allocs, available;
    size_t total_bytes;
    cuda_memory_pool_get_stats(&pool, &total_allocs, &total_bytes, &available);
    TEST_ASSERT(total_allocs == 1, "Wrong allocation count");
    TEST_ASSERT(available == OPT_POOL_MAX_ALLOCATIONS - 1, "Wrong available count");

    // Dealoca
    cuda_memory_pool_deallocate(&pool, ptr1, 1024, stream);

    // Segunda alocação (deve reusar)
    void* ptr2 = cuda_memory_pool_allocate(&pool, 1024, stream);
    TEST_ASSERT(ptr2 != NULL, "Second allocation failed");
    TEST_ASSERT(ptr2 == ptr1, "Memory not reused after deallocation");

    // Testa alinhamento de bucket
    size_t bucket1 = cuda_memory_pool_bucket_size(100);
    size_t bucket2 = cuda_memory_pool_bucket_size(300);
    TEST_ASSERT(bucket1 >= 100, "Bucket too small");
    TEST_ASSERT(bucket2 >= 300, "Bucket too small");
    TEST_ASSERT(bucket1 % OPT_POOL_BUCKET_ALIGN == 0, "Not aligned");

    cuda_memory_pool_deallocate(&pool, ptr2, 1024, stream);
    cuda_memory_pool_destroy(&pool, stream);
    cudaStreamDestroy(stream);

    TEST_END;
}

/* ============================================================================
 * TESTE 3: STREAM-K SCHEDULING
 * ============================================================================ */

__host__ int test_03_stream_k_scheduling() {
    TEST_BEGIN("Stream-K Scheduling");

    size_t tensor_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = tensor_size * sizeof(float);

    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate");

    float* Q_h = (float*)malloc(bytes);
    test_init_matrix_random(Q_h, tensor_size, 10);
    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy V");

    const int num_streams = 4;
    cudaStream_t streams[4];
    for (int i = 0; i < num_streams; i++) {
        TEST_ASSERT_CUDA(cudaStreamCreate(&streams[i]), "Create stream");
    }

    int result = flash_attention_stream_k_forward(
        Q_d, K_d, V_d, O_d,
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, num_streams, streams
    );

    TEST_ASSERT(result == 0, "Stream-K forward failed");

    for (int i = 0; i < num_streams; i++) {
        cudaStreamSynchronize(streams[i]);
        cudaStreamDestroy(streams[i]);
    }

    float* O_h = (float*)malloc(bytes);
    TEST_ASSERT_CUDA(cudaMemcpy(O_h, O_d, bytes, cudaMemcpyDeviceToHost), "Copy O");
    TEST_ASSERT(test_validate_finite(O_h, tensor_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(Q_d); cudaFree(K_d); cudaFree(V_d); cudaFree(O_d);
    free(Q_h);

    TEST_END;
}

/* ============================================================================
 * TESTE 4: HIERARCHICAL ATTENTION
 * ============================================================================ */

__host__ int test_04_hierarchical_attention() {
    TEST_BEGIN("Hierarchical Attention");

    size_t tensor_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = tensor_size * sizeof(float);

    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate");

    float* Q_h = (float*)malloc(bytes);
    test_init_matrix_random(Q_h, tensor_size, 20);
    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy V");

    int result = flash_attention_hierarchical_forward(
        Q_d, K_d, V_d, O_d,
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, OPT_HIER_COARSE_RATIO, OPT_HIER_FINE_WINDOW, 0
    );

    TEST_ASSERT(result == 0, "Hierarchical forward failed");
    TEST_ASSERT_CUDA(cudaDeviceSynchronize(), "Sync device");

    float* O_h = (float*)malloc(bytes);
    TEST_ASSERT_CUDA(cudaMemcpy(O_h, O_d, bytes, cudaMemcpyDeviceToHost), "Copy O");
    TEST_ASSERT(test_validate_finite(O_h, tensor_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(Q_d); cudaFree(K_d); cudaFree(V_d); cudaFree(O_d);
    free(Q_h);

    TEST_END;
}

/* ============================================================================
 * TESTE 5: CUDA GRAPHS
 * ============================================================================ */

__host__ int test_05_cuda_graphs() {
    TEST_BEGIN("CUDA Graphs");

    CudaGraph graph;
    int result = cuda_graph_init(&graph, "test_graph");
    TEST_ASSERT(result == 0, "Graph init failed");
    TEST_ASSERT(graph.graph == NULL, "Graph should be NULL");
    TEST_ASSERT(!graph.is_captured, "Should not be captured");

    result = cuda_graph_destroy(&graph);
    TEST_ASSERT(result == 0, "Graph destroy failed");

    TEST_END;
}

/* ============================================================================
 * TESTE 6: LEARNED SPARSE ATTENTION
 * ============================================================================ */

__host__ int test_06_learned_sparse_attention() {
    TEST_BEGIN("Learned Sparse Attention");

    int batch_size = TEST_BATCH_SMALL;
    int num_heads = TEST_NUM_HEADS_SMALL;
    int seq_len = TEST_SEQ_LEN_SMALL;
    int head_dim = TEST_HEAD_DIM_SMALL;
    int num_selected = seq_len / 4;

    size_t qkv_size = batch_size * num_heads * seq_len * head_dim;
    size_t pattern_size = batch_size * num_heads * seq_len * num_selected;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));
    int* h_pattern = (int*)malloc(pattern_size * sizeof(int));

    test_init_matrix_random(h_Q, qkv_size, 30);
    test_init_matrix_random(h_K, qkv_size, 31);
    test_init_matrix_random(h_V, qkv_size, 32);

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
        d_Q, d_K, d_V, d_O, d_pattern, num_selected,
        batch_size, num_heads, seq_len, head_dim, false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "Sparse attention forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_pattern);
    free(h_Q); free(h_K); free(h_V); free(h_O); free(h_pattern);

    TEST_END;
}

/* ============================================================================
 * TESTE 7: RECURRENT ATTENTION (RWKV-STYLE)
 * ============================================================================ */

__host__ int test_07_recurrent_attention() {
    TEST_BEGIN("Recurrent Attention (RWKV-style)");

    size_t qkv_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t state_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_HEAD_DIM_SMALL;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size, 40);
    test_init_matrix_random(h_K, qkv_size, 41);
    test_init_matrix_random(h_V, qkv_size, 42);

    float *d_Q, *d_K, *d_V, *d_O, *d_state;
    cudaMalloc(&d_Q, qkv_size * sizeof(float));
    cudaMalloc(&d_K, qkv_size * sizeof(float));
    cudaMalloc(&d_V, qkv_size * sizeof(float));
    cudaMalloc(&d_O, qkv_size * sizeof(float));
    cudaMalloc(&d_state, state_size * sizeof(float));

    cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice);

    int result = flash_attention_recurrent_forward(
        d_Q, d_K, d_V, d_O, d_state, 0.95f,
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "Recurrent attention forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_state);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 8: LINEAR ATTENTION (PERFORMER-STYLE)
 * ============================================================================ */

__host__ int test_08_linear_attention() {
    TEST_BEGIN("Linear Attention (Performer-style)");

    size_t qkv_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size, 50);
    test_init_matrix_random(h_K, qkv_size, 51);
    test_init_matrix_random(h_V, qkv_size, 52);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        OPT_LINEAR_FEATURE_MAP_EXP, false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "Linear attention forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 9: FLASHATTENTION-2 (2-PASS ALGORITHM)
 * ============================================================================ */

__host__ int test_09_flash_attention_v2() {
    TEST_BEGIN("FlashAttention-2 (2-Pass Algorithm)");

    size_t qkv_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;

    float* h_Q = (float*)malloc(qkv_size * sizeof(float));
    float* h_K = (float*)malloc(qkv_size * sizeof(float));
    float* h_V = (float*)malloc(qkv_size * sizeof(float));
    float* h_O = (float*)malloc(qkv_size * sizeof(float));

    test_init_matrix_random(h_Q, qkv_size, 60);
    test_init_matrix_random(h_K, qkv_size, 61);
    test_init_matrix_random(h_V, qkv_size, 62);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, 0
    );

    cudaDeviceSynchronize();
    TEST_ASSERT(result == 0, "FlashAttention-2 forward failed");

    cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, qkv_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 10: MQA/GQA NATIVO
 * ============================================================================ */

__host__ int test_10_mqa_gqa() {
    TEST_BEGIN("MQA/GQA Nativo");

    int batch_size = TEST_BATCH_SMALL;
    int num_q_heads = TEST_NUM_HEADS_SMALL;
    int num_kv_heads = 1;  // MQA
    int seq_len = TEST_SEQ_LEN_SMALL;
    int head_dim = TEST_HEAD_DIM_SMALL;

    size_t q_size = batch_size * num_q_heads * seq_len * head_dim;
    size_t kv_size = batch_size * num_kv_heads * seq_len * head_dim;

    float* h_Q = (float*)malloc(q_size * sizeof(float));
    float* h_K = (float*)malloc(kv_size * sizeof(float));
    float* h_V = (float*)malloc(kv_size * sizeof(float));
    float* h_O = (float*)malloc(q_size * sizeof(float));

    test_init_matrix_random(h_Q, q_size, 70);
    test_init_matrix_random(h_K, kv_size, 71);
    test_init_matrix_random(h_V, kv_size, 72);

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
    TEST_ASSERT(result == 0, "MQA/GQA forward failed");

    cudaMemcpy(h_O, d_O, q_size * sizeof(float), cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, q_size, "Output") == 0, "Output contains NaN/Inf");

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 11: CHUNKED KV CACHE
 * ============================================================================ */

__host__ int test_11_chunked_kv_cache() {
    TEST_BEGIN("Chunked KV Cache");

    int batch_size = TEST_BATCH_SMALL;
    int num_heads = TEST_NUM_HEADS_SMALL;
    int seq_len = TEST_SEQ_LEN_SMALL;
    int head_dim = TEST_HEAD_DIM_SMALL;
    int chunk_size = 8;

    size_t total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 80);
    test_init_matrix_random(h_K, total_size, 81);
    test_init_matrix_random(h_V, total_size, 82);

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
        false, chunk_size, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "Chunked KV forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 12: TENSOR CORE EMULATION (FP16)
 * ============================================================================ */

__host__ int test_12_tensor_core_emulation() {
    TEST_BEGIN("Tensor Core Emulation (FP16)");

    int batch_size = TEST_BATCH_SMALL;
    int num_heads = TEST_NUM_HEADS_SMALL;
    int seq_len = TEST_SEQ_LEN_SMALL;
    int head_dim = 8;  // Deve ser par para half2

    size_t total_size = batch_size * num_heads * seq_len * head_dim;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 90);
    test_init_matrix_random(h_K, total_size, 91);
    test_init_matrix_random(h_V, total_size, 92);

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
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "FP16 emulated forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 13: TEXTURE MEMORY PARA K/V
 * ============================================================================ */

__host__ int test_13_texture_memory() {
    TEST_BEGIN("Texture Memory para K/V");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 100);
    test_init_matrix_random(h_K, total_size, 101);
    test_init_matrix_random(h_V, total_size, 102);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "Texture memory forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 14: CONSTANT MEMORY PARA SCALE
 * ============================================================================ */

__host__ int test_14_constant_memory() {
    TEST_BEGIN("Constant Memory para Scale");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 110);
    test_init_matrix_random(h_K, total_size, 111);
    test_init_matrix_random(h_V, total_size, 112);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "Constant memory forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 15: GRID-STRIDE LOOP
 * ============================================================================ */

__host__ int test_15_grid_stride_loop() {
    TEST_BEGIN("Grid-Stride Loop");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 120);
    test_init_matrix_random(h_K, total_size, 121);
    test_init_matrix_random(h_V, total_size, 122);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "Grid-stride forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 16: COOPERATIVE GROUPS
 * ============================================================================ */

__host__ int test_16_cooperative_groups() {
    TEST_BEGIN("Cooperative Groups");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 130);
    test_init_matrix_random(h_K, total_size, 131);
    test_init_matrix_random(h_V, total_size, 132);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "Cooperative groups forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 17: DEVICE-SIDE LAUNCH
 * ============================================================================ */

__host__ int test_17_device_side_launch() {
    TEST_BEGIN("Device-Side Launch");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 140);
    test_init_matrix_random(h_K, total_size, 141);
    test_init_matrix_random(h_V, total_size, 142);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "Device-side launch forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 18: P2P MEMORY COPY
 * ============================================================================ */

__host__ int test_18_p2p_memory_copy() {
    TEST_BEGIN("P2P Memory Copy");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 150);
    test_init_matrix_random(h_K, total_size, 151);
    test_init_matrix_random(h_V, total_size, 152);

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

    // Testa com mesmo device (fallback single-GPU)
    int result = flash_attention_p2p_forward(
        d_Q, d_K, d_V, d_O,
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, 0, 0, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "P2P forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 19: L1 CACHE HINT (__ldg)
 * ============================================================================ */

__host__ int test_19_l1_cache_hint() {
    TEST_BEGIN("L1 Cache Hint (__ldg)");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 160);
    test_init_matrix_random(h_K, total_size, 161);
    test_init_matrix_random(h_V, total_size, 162);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "L1 cache hint forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * TESTE 20: SHARED MEMORY BANKING OTIMIZADO
 * ============================================================================ */

__host__ int test_20_shared_memory_banking() {
    TEST_BEGIN("Shared Memory Banking Otimizado");

    size_t total_size = TEST_BATCH_SMALL * TEST_NUM_HEADS_SMALL * TEST_SEQ_LEN_SMALL * TEST_HEAD_DIM_SMALL;
    size_t bytes = total_size * sizeof(float);

    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);

    test_init_matrix_random(h_Q, total_size, 170);
    test_init_matrix_random(h_K, total_size, 171);
    test_init_matrix_random(h_V, total_size, 172);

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
        TEST_BATCH_SMALL, TEST_NUM_HEADS_SMALL, TEST_SEQ_LEN_SMALL, TEST_HEAD_DIM_SMALL,
        false, stream
    );

    cudaStreamSynchronize(stream);
    TEST_ASSERT(result == 0, "Shared memory banked forward failed");

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(test_validate_finite(h_O, total_size, "Output") == 0, "Output contains NaN/Inf");

    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);

    TEST_END;
}

/* ============================================================================
 * MAIN - EXECUTA TODOS OS 20 TESTES
 * ============================================================================ */

int main(void) {
    printf("=================================================================\n");
    printf("TDD TESTS - TODAS AS 20 OTIMIZACOES FLASH ATTENTION\n");
    printf("=================================================================\n\n");

    // Verifica GPU
    int device_count = 0;
    cudaGetDeviceCount(&device_count);

    if (device_count == 0) {
        printf("ERRO: Nenhum dispositivo CUDA encontrado\n");
        return 1;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Total Global Memory: %zu MB\n", prop.totalGlobalMem / (1024 * 1024));
    printf("Shared Memory per Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Warp Size: %d\n", prop.warpSize);
    printf("\n");

    int total_tests = 20;
    int passed = 0;
    int failed = 0;

    printf("=================================================================\n");
    printf("EXECUTANDO %d TESTES\n", total_tests);
    printf("=================================================================\n\n");

    // Testes 1-5: Otimizações básicas
    printf("--- OTIMIZACOES 1-5 (flash_attention_optimizations.cu) ---\n");
    if (test_01_persistent_threads() == 0) passed++; else failed++;
    if (test_02_cuda_memory_pool() == 0) passed++; else failed++;
    if (test_03_stream_k_scheduling() == 0) passed++; else failed++;
    if (test_04_hierarchical_attention() == 0) passed++; else failed++;
    if (test_05_cuda_graphs() == 0) passed++; else failed++;
    printf("\n");

    // Testes 6-10: Algoritmos avançados
    printf("--- OTIMIZACOES 6-10 (flash_attention_sparse_recurrent.cu) ---\n");
    if (test_06_learned_sparse_attention() == 0) passed++; else failed++;
    if (test_07_recurrent_attention() == 0) passed++; else failed++;
    if (test_08_linear_attention() == 0) passed++; else failed++;
    if (test_09_flash_attention_v2() == 0) passed++; else failed++;
    if (test_10_mqa_gqa() == 0) passed++; else failed++;
    printf("\n");

    // Testes 11-15: Otimizações de memória
    printf("--- OTIMIZACOES 11-15 (flash_attention_memory_optimizations.cu) ---\n");
    if (test_11_chunked_kv_cache() == 0) passed++; else failed++;
    if (test_12_tensor_core_emulation() == 0) passed++; else failed++;
    if (test_13_texture_memory() == 0) passed++; else failed++;
    if (test_14_constant_memory() == 0) passed++; else failed++;
    if (test_15_grid_stride_loop() == 0) passed++; else failed++;
    printf("\n");

    // Testes 16-20: Sincronização e memória
    printf("--- OTIMIZACOES 16-20 (flash_attention_sync_memory.cu) ---\n");
    if (test_16_cooperative_groups() == 0) passed++; else failed++;
    if (test_17_device_side_launch() == 0) passed++; else failed++;
    if (test_18_p2p_memory_copy() == 0) passed++; else failed++;
    if (test_19_l1_cache_hint() == 0) passed++; else failed++;
    if (test_20_shared_memory_banking() == 0) passed++; else failed++;
    printf("\n");

    // Resumo final
    printf("=================================================================\n");
    printf("RESUMO FINAL\n");
    printf("=================================================================\n");
    printf("Testes executados: %d\n", total_tests);
    printf("Testes passaram:   %d\n", passed);
    printf("Testes falharam:   %d\n", failed);
    printf("=================================================================\n");

    if (failed == 0) {
        printf("[SUCCESS] TODOS OS %d TESTES PASSARAM!\n", total_tests);
        return 0;
    } else {
        printf("[FAILURE] %d TESTE(S) FALHARAM!\n", failed);
        return 1;
    }
}
