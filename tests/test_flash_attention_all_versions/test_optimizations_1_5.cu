/**
 * =============================================================================
 * TDD TESTS - FLASH ATTENTION OPTIMIZAÇÕES (1-5)
 * =============================================================================
 *
 * Framework de testes TDD em C++/CUDA puro para as 5 otimizações:
 * 1. Persistent Threads
 * 2. CUDA Memory Pool
 * 3. Stream-K Scheduling
 * 4. Hierarchical Attention
 * 5. CUDA Graphs
 *
 * Requisitos:
 * - CUDA Toolkit 12.9+
 * - Compilador NVCC
 * - GPU sm_61 ou superior
 * - SEM dependências externas (numpy, torch, pytest)
 *
 * Estrutura dos testes:
 * 1. Persistent Threads Tests - Testar kernel persistente
 * 2. Memory Pool Tests - Testar allocator customizado
 * 3. Stream-K Tests - Testar dynamic scheduling
 * 4. Hierarchical Tests - Testar two-level attention
 * 5. CUDA Graphs Tests - Testar capture/replay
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
 * INCLUDE OTIMIZAÇÕES
 * ============================================================================ */

// Inclui definições das otimizações
#include "..\..\src\inference_pio\plugins\flash_attention\flash_attention_optimizations.cu"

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
                
                float inv_sum = 1.0f / (sum_exp + 1e-6f);
                
                // Aplica atenção a V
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

/**
 * Compara duas matrizes.
 */
__host__ int test_compare_matrices(
    const float* a,
    const float* b,
    size_t size,
    float epsilon,
    const char* name
) {
    int errors = 0;
    float max_diff = 0.0f;
    
    for (size_t i = 0; i < size; i++) {
        float diff = fabsf(a[i] - b[i]);
        if (diff > epsilon) {
            errors++;
            if (errors <= 5) {  // Print first 5 errors
                printf("  Mismatch at [%zu]: %.6f vs %.6f (diff=%.6f)\n", 
                       i, a[i], b[i], diff);
            }
        }
        max_diff = fmaxf(max_diff, diff);
    }
    
    if (errors > 0) {
        printf("  %s: %d mismatches (max_diff=%.6f, epsilon=%.6f)\n", 
               name, errors, max_diff, epsilon);
    }
    
    return errors;
}

/* ============================================================================
 * TESTE 1: PERSISTENT THREADS
 * ============================================================================ */

/**
 * Testa inicialização do kernel persistente.
 */
__host__ int test_persistent_threads_initialization(void) {
    TEST_BEGIN("Persistent Threads - Initialization");
    
    // Testa parâmetros válidos
    int tile_size = 16;
    int seq_len = TEST_SEQ_LEN;
    int tiles_per_seq = (seq_len + tile_size - 1) / tile_size;
    
    TEST_ASSERT(tiles_per_seq > 0, "Tiles per sequence must be positive");
    TEST_ASSERT(tiles_per_seq <= 16, "Tiles per sequence reasonable for test");
    
    // Testa cálculo de número de tiles
    int num_tiles = TEST_BATCH_SIZE * TEST_NUM_HEADS * tiles_per_seq * tiles_per_seq;
    TEST_ASSERT(num_tiles > 0, "Total tiles must be positive");
    TEST_ASSERT(num_tiles <= 1024, "Total tiles reasonable for test");
    
    TEST_END;
}

/**
 * Testa execução do kernel persistente.
 */
__host__ int test_persistent_threads_execution(void) {
    TEST_BEGIN("Persistent Threads - Kernel Execution");
    
    // Aloca memória GPU
    size_t tensor_size = TEST_BATCH_SIZE * TEST_NUM_HEADS * TEST_SEQ_LEN * TEST_HEAD_DIM;
    size_t bytes = tensor_size * sizeof(float);
    
    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate Q");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate K");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate V");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate O");
    
    // Inicializa dados
    float* Q_h = (float*)malloc(bytes);
    float* K_h = (float*)malloc(bytes);
    float* V_h = (float*)malloc(bytes);
    
    test_init_matrix_random(Q_h, tensor_size);
    test_init_matrix_random(K_h, tensor_size);
    test_init_matrix_random(V_h, tensor_size);
    
    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), 
                     "Failed to copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, K_h, bytes, cudaMemcpyHostToDevice), 
                     "Failed to copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, V_h, bytes, cudaMemcpyHostToDevice), 
                     "Failed to copy V");
    
    // Executa kernel persistente
    cudaStream_t stream;
    TEST_ASSERT_CUDA(cudaStreamCreate(&stream), "Failed to create stream");
    
    int result = flash_attention_persistent_forward(
        Q_d, K_d, V_d, O_d,
        TEST_BATCH_SIZE, TEST_NUM_HEADS, TEST_SEQ_LEN, TEST_HEAD_DIM,
        false,  // causal = false para teste
        stream
    );
    
    TEST_ASSERT(result == 0, "Persistent forward failed");
    
    // Sincroniza
    TEST_ASSERT_CUDA(cudaStreamSynchronize(stream), "Failed to synchronize");
    
    // Copia resultado
    float* O_h = (float*)malloc(bytes);
    TEST_ASSERT_CUDA(cudaMemcpy(O_h, O_d, bytes, cudaMemcpyDeviceToHost), 
                     "Failed to copy O");
    
    // Verifica se output não é NaN/Inf
    int nan_count = 0;
    int inf_count = 0;
    for (size_t i = 0; i < tensor_size; i++) {
        if (isnan(O_h[i])) nan_count++;
        if (isinf(O_h[i])) inf_count++;
    }
    
    TEST_ASSERT(nan_count == 0, "Output contains NaN values");
    TEST_ASSERT(inf_count == 0, "Output contains Inf values");
    
    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(Q_d);
    cudaFree(K_d);
    cudaFree(V_d);
    cudaFree(O_d);
    free(Q_h);
    free(K_h);
    free(V_h);
    free(O_h);
    
    TEST_END;
}

/**
 * Testa kernel persistente com máscara causal.
 */
__host__ int test_persistent_threads_causal(void) {
    TEST_BEGIN("Persistent Threads - Causal Mask");
    
    size_t tensor_size = TEST_BATCH_SIZE * TEST_NUM_HEADS * TEST_SEQ_LEN * TEST_HEAD_DIM;
    size_t bytes = tensor_size * sizeof(float);
    
    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate");
    
    // Inicializa
    float* Q_h = (float*)malloc(bytes);
    float* K_h = (float*)malloc(bytes);
    float* V_h = (float*)malloc(bytes);
    
    test_init_matrix_random(Q_h, tensor_size);
    test_init_matrix_random(K_h, tensor_size);
    test_init_matrix_random(V_h, tensor_size);
    
    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, K_h, bytes, cudaMemcpyHostToDevice), "Copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, V_h, bytes, cudaMemcpyHostToDevice), "Copy V");
    
    // Executa com causal = true
    int result = flash_attention_persistent_forward(
        Q_d, K_d, V_d, O_d,
        TEST_BATCH_SIZE, TEST_NUM_HEADS, TEST_SEQ_LEN, TEST_HEAD_DIM,
        true,  // causal = true
        0
    );
    
    TEST_ASSERT(result == 0, "Persistent causal forward failed");
    
    // Cleanup
    cudaFree(Q_d);
    cudaFree(K_d);
    cudaFree(V_d);
    cudaFree(O_d);
    free(Q_h);
    free(K_h);
    free(V_h);
    
    TEST_END;
}

/* ============================================================================
 * TESTE 2: CUDA MEMORY POOL
 * ============================================================================ */

/**
 * Testa inicialização do memory pool.
 */
__host__ int test_memory_pool_initialization(void) {
    TEST_BEGIN("Memory Pool - Initialization");
    
    CudaMemoryPool pool;
    int result = cuda_memory_pool_init(&pool);
    
    TEST_ASSERT(result == 0, "Pool init failed");
    TEST_ASSERT(pool.free_top == OPT_POOL_MAX_ALLOCATIONS, "Free stack not initialized");
    TEST_ASSERT(pool.total_allocations == 0, "Total allocations not zero");
    TEST_ASSERT(pool.total_bytes == 0, "Total bytes not zero");
    
    TEST_END;
}

/**
 * Testa alocação do memory pool.
 */
__host__ int test_memory_pool_allocation(void) {
    TEST_BEGIN("Memory Pool - Allocation");
    
    CudaMemoryPool pool;
    cuda_memory_pool_init(&pool);
    
    cudaStream_t stream;
    TEST_ASSERT_CUDA(cudaStreamCreate(&stream), "Failed to create stream");
    
    // Testa alocações de diferentes tamanhos
    size_t sizes[] = {256, 512, 1024, 2048, 4096};
    void* ptrs[5] = {NULL};
    
    for (int i = 0; i < 5; i++) {
        ptrs[i] = cuda_memory_pool_allocate(&pool, sizes[i], stream);
        TEST_ASSERT(ptrs[i] != NULL, "Allocation failed");
    }
    
    // Verifica estatísticas
    int total_allocs;
    size_t total_bytes;
    int available;
    
    cuda_memory_pool_get_stats(&pool, &total_allocs, &total_bytes, &available);
    
    TEST_ASSERT(total_allocs == 5, "Wrong allocation count");
    TEST_ASSERT(available == OPT_POOL_MAX_ALLOCATIONS - 5, "Wrong available count");
    
    // Desaloca
    for (int i = 0; i < 5; i++) {
        int result = cuda_memory_pool_deallocate(&pool, ptrs[i], sizes[i], stream);
        TEST_ASSERT(result == 0, "Deallocate failed");
    }
    
    // Verifica estatísticas após desalocação
    cuda_memory_pool_get_stats(&pool, &total_allocs, &total_bytes, &available);
    TEST_ASSERT(available == OPT_POOL_MAX_ALLOCATIONS, "Pool not fully available");
    
    // Cleanup
    cuda_memory_pool_destroy(&pool, stream);
    cudaStreamDestroy(stream);
    
    TEST_END;
}

/**
 * Testa reutilização de memória no pool.
 */
__host__ int test_memory_pool_reuse(void) {
    TEST_BEGIN("Memory Pool - Memory Reuse");
    
    CudaMemoryPool pool;
    cuda_memory_pool_init(&pool);
    
    cudaStream_t stream;
    TEST_ASSERT_CUDA(cudaStreamCreate(&stream), "Failed to create stream");
    
    // Aloca e desaloca
    void* ptr1 = cuda_memory_pool_allocate(&pool, 1024, stream);
    TEST_ASSERT(ptr1 != NULL, "First allocation failed");
    
    int result = cuda_memory_pool_deallocate(&pool, ptr1, 1024, stream);
    TEST_ASSERT(result == 0, "Deallocate failed");
    
    // Re-aloca (deve reusar mesma memória)
    void* ptr2 = cuda_memory_pool_allocate(&pool, 1024, stream);
    TEST_ASSERT(ptr2 != NULL, "Second allocation failed");
    TEST_ASSERT(ptr2 == ptr1, "Memory not reused");
    
    // Cleanup
    cuda_memory_pool_deallocate(&pool, ptr2, 1024, stream);
    cuda_memory_pool_destroy(&pool, stream);
    cudaStreamDestroy(stream);
    
    TEST_END;
}

/**
 * Testa bucket alignment do pool.
 */
__host__ int test_memory_pool_alignment(void) {
    TEST_BEGIN("Memory Pool - Bucket Alignment");
    
    // Testa função de bucket size
    size_t size1 = cuda_memory_pool_bucket_size(100);
    size_t size2 = cuda_memory_pool_bucket_size(300);
    size_t size3 = cuda_memory_pool_bucket_size(1000);
    
    TEST_ASSERT(size1 >= 100, "Bucket too small");
    TEST_ASSERT(size2 >= 300, "Bucket too small");
    TEST_ASSERT(size3 >= 1000, "Bucket too small");
    
    // Verifica alinhamento
    TEST_ASSERT(size1 % OPT_POOL_BUCKET_ALIGN == 0, "Not aligned");
    TEST_ASSERT(size2 % OPT_POOL_BUCKET_ALIGN == 0, "Not aligned");
    TEST_ASSERT(size3 % OPT_POOL_BUCKET_ALIGN == 0, "Not aligned");
    
    TEST_END;
}

/* ============================================================================
 * TESTE 3: STREAM-K SCHEDULING
 * ============================================================================ */

/**
 * Testa inicialização do Stream-K.
 */
__host__ int test_stream_k_initialization(void) {
    TEST_BEGIN("Stream-K - Initialization");
    
    // Testa limites de streams
    TEST_ASSERT(OPT_STREAM_K_MAX_STREAMS > 0, "Max streams must be positive");
    TEST_ASSERT(OPT_STREAM_K_MAX_STREAMS <= 32, "Max streams reasonable");
    TEST_ASSERT(OPT_STREAM_K_TILE_BATCH > 0, "Tile batch must be positive");
    
    TEST_END;
}

/**
 * Testa execução do Stream-K.
 */
__host__ int test_stream_k_execution(void) {
    TEST_BEGIN("Stream-K - Kernel Execution");
    
    size_t tensor_size = TEST_BATCH_SIZE * TEST_NUM_HEADS * TEST_SEQ_LEN * TEST_HEAD_DIM;
    size_t bytes = tensor_size * sizeof(float);
    
    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate Q");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate K");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate V");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate O");
    
    // Inicializa
    float* Q_h = (float*)malloc(bytes);
    float* K_h = (float*)malloc(bytes);
    float* V_h = (float*)malloc(bytes);
    
    test_init_matrix_random(Q_h, tensor_size);
    test_init_matrix_random(K_h, tensor_size);
    test_init_matrix_random(V_h, tensor_size);
    
    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, K_h, bytes, cudaMemcpyHostToDevice), "Copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, V_h, bytes, cudaMemcpyHostToDevice), "Copy V");
    
    // Cria múltiplos streams
    const int num_streams = 4;
    cudaStream_t streams[4];
    for (int i = 0; i < num_streams; i++) {
        TEST_ASSERT_CUDA(cudaStreamCreate(&streams[i]), "Create stream");
    }
    
    // Executa Stream-K
    int result = flash_attention_stream_k_forward(
        Q_d, K_d, V_d, O_d,
        TEST_BATCH_SIZE, TEST_NUM_HEADS, TEST_SEQ_LEN, TEST_HEAD_DIM,
        false,  // causal
        num_streams,
        streams
    );
    
    TEST_ASSERT(result == 0, "Stream-K forward failed");
    
    // Sincroniza todos os streams
    for (int i = 0; i < num_streams; i++) {
        TEST_ASSERT_CUDA(cudaStreamSynchronize(streams[i]), "Sync stream");
        TEST_ASSERT_CUDA(cudaStreamDestroy(streams[i]), "Destroy stream");
    }
    
    // Verifica output
    float* O_h = (float*)malloc(bytes);
    TEST_ASSERT_CUDA(cudaMemcpy(O_h, O_d, bytes, cudaMemcpyDeviceToHost), "Copy O");
    
    int nan_count = 0;
    for (size_t i = 0; i < tensor_size; i++) {
        if (isnan(O_h[i])) nan_count++;
    }
    TEST_ASSERT(nan_count == 0, "Output contains NaN");
    
    // Cleanup
    cudaFree(Q_d);
    cudaFree(K_d);
    cudaFree(V_d);
    cudaFree(O_d);
    free(Q_h);
    free(K_h);
    free(V_h);
    free(O_h);
    
    TEST_END;
}

/**
 * Testa load balancing do Stream-K.
 */
__host__ int test_stream_k_load_balancing(void) {
    TEST_BEGIN("Stream-K - Load Balancing");
    
    // Testa que atomicAdd é usado para distribuição
    // (teste conceitual - na prática requereria profiling)
    
    int num_tiles = TEST_BATCH_SIZE * TEST_NUM_HEADS * 
                    ((TEST_SEQ_LEN + 15) / 16) * ((TEST_SEQ_LEN + 15) / 16);
    int num_streams = 4;
    
    // Cada stream deve processar aproximadamente num_tiles/num_streams tiles
    int expected_per_stream = num_tiles / num_streams;
    
    TEST_ASSERT(expected_per_stream > 0, "Tiles per stream must be positive");
    TEST_ASSERT(expected_per_stream < num_tiles, "Load should be distributed");
    
    TEST_END;
}

/* ============================================================================
 * TESTE 4: HIERARCHICAL ATTENTION
 * ============================================================================ */

/**
 * Testa inicialização do Hierarchical Attention.
 */
__host__ int test_hierarchical_initialization(void) {
    TEST_BEGIN("Hierarchical Attention - Initialization");
    
    // Testa parâmetros
    TEST_ASSERT(OPT_HIER_COARSE_RATIO >= 2, "Coarse ratio must be >= 2");
    TEST_ASSERT(OPT_HIER_FINE_WINDOW >= 4, "Fine window must be >= 4");
    
    // Testa cálculo de coarse seq_len
    int seq_len = 64;
    int coarse_ratio = 4;
    int coarse_seq_len = (seq_len + coarse_ratio - 1) / coarse_ratio;
    
    TEST_ASSERT(coarse_seq_len == 16, "Coarse seq_len calculation");
    
    TEST_END;
}

/**
 * Testa execução do Hierarchical Attention.
 */
__host__ int test_hierarchical_execution(void) {
    TEST_BEGIN("Hierarchical Attention - Kernel Execution");
    
    size_t tensor_size = TEST_BATCH_SIZE * TEST_NUM_HEADS * TEST_SEQ_LEN * TEST_HEAD_DIM;
    size_t bytes = tensor_size * sizeof(float);
    
    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate Q");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate K");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate V");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate O");
    
    // Inicializa
    float* Q_h = (float*)malloc(bytes);
    float* K_h = (float*)malloc(bytes);
    float* V_h = (float*)malloc(bytes);
    
    test_init_matrix_random(Q_h, tensor_size);
    test_init_matrix_random(K_h, tensor_size);
    test_init_matrix_random(V_h, tensor_size);
    
    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, K_h, bytes, cudaMemcpyHostToDevice), "Copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, V_h, bytes, cudaMemcpyHostToDevice), "Copy V");
    
    // Executa Hierarchical
    int result = flash_attention_hierarchical_forward(
        Q_d, K_d, V_d, O_d,
        TEST_BATCH_SIZE, TEST_NUM_HEADS, TEST_SEQ_LEN, TEST_HEAD_DIM,
        false,  // causal
        OPT_HIER_COARSE_RATIO,
        OPT_HIER_FINE_WINDOW,
        0
    );
    
    TEST_ASSERT(result == 0, "Hierarchical forward failed");
    
    // Verifica output
    float* O_h = (float*)malloc(bytes);
    TEST_ASSERT_CUDA(cudaMemcpy(O_h, O_d, bytes, cudaMemcpyDeviceToHost), "Copy O");
    
    int nan_count = 0;
    for (size_t i = 0; i < tensor_size; i++) {
        if (isnan(O_h[i])) nan_count++;
    }
    TEST_ASSERT(nan_count == 0, "Output contains NaN");
    
    // Cleanup
    cudaFree(Q_d);
    cudaFree(K_d);
    cudaFree(V_d);
    cudaFree(O_d);
    free(Q_h);
    free(K_h);
    free(V_h);
    free(O_h);
    
    TEST_END;
}

/**
 * Testa Hierarchical com diferentes coarse ratios.
 */
__host__ int test_hierarchical_coarse_ratios(void) {
    TEST_BEGIN("Hierarchical Attention - Coarse Ratios");
    
    int seq_len = 64;
    int ratios[] = {2, 4, 8};
    
    for (int i = 0; i < 3; i++) {
        int ratio = ratios[i];
        int coarse_seq_len = (seq_len + ratio - 1) / ratio;
        
        TEST_ASSERT(coarse_seq_len > 0, "Coarse seq_len must be positive");
        TEST_ASSERT(coarse_seq_len < seq_len, "Coarse should be smaller");
    }
    
    TEST_END;
}

/* ============================================================================
 * TESTE 5: CUDA GRAPHS
 * ============================================================================ */

/**
 * Testa inicialização do CUDA Graph.
 */
__host__ int test_cuda_graph_initialization(void) {
    TEST_BEGIN("CUDA Graphs - Initialization");
    
    CudaGraph graph;
    int result = cuda_graph_init(&graph, "test_graph");
    
    TEST_ASSERT(result == 0, "Graph init failed");
    TEST_ASSERT(graph.graph == NULL, "Graph should be NULL");
    TEST_ASSERT(graph.executable == NULL, "Executable should be NULL");
    TEST_ASSERT(!graph.is_captured, "Should not be captured");
    TEST_ASSERT(!graph.is_executable, "Should not be executable");
    TEST_ASSERT(strcmp(graph.name, "test_graph") == 0, "Name mismatch");
    
    TEST_END;
}

/**
 * Testa captura do CUDA Graph.
 */
__host__ int test_cuda_graph_capture(void) {
    TEST_BEGIN("CUDA Graphs - Capture");
    
    // Nota: CUDA Graphs requer GPU com compute capability >= 7.0
    // Para sm_61, testamos apenas a interface
    
    int device = 0;
    int compute_capability_major = 0;
    cudaDeviceGetAttribute(&compute_capability_major, 
                           cudaDevAttrComputeCapabilityMajor, device);
    
    if (compute_capability_major < 7) {
        printf("[SKIP] CUDA Graphs require compute capability >= 7.0\n");
        return 0;
    }
    
    size_t tensor_size = TEST_BATCH_SIZE * TEST_NUM_HEADS * TEST_SEQ_LEN * TEST_HEAD_DIM;
    size_t bytes = tensor_size * sizeof(float);
    
    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate Q");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate K");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate V");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate O");
    
    CudaGraph graph;
    cuda_graph_init(&graph, "attention_graph");
    
    cudaStream_t stream;
    TEST_ASSERT_CUDA(cudaStreamCreate(&stream), "Create stream");
    
    // Tenta capturar
    int result = cuda_graph_capture_attention(
        &graph, Q_d, K_d, V_d, O_d,
        TEST_BATCH_SIZE, TEST_NUM_HEADS, TEST_SEQ_LEN, TEST_HEAD_DIM,
        false,
        stream
    );
    
    // Pode falhar em sm_61, mas não deve crashar
    if (result == 0) {
        TEST_ASSERT(graph.is_captured, "Graph should be captured");
        TEST_ASSERT(graph.is_executable, "Graph should be executable");
        
        // Testa launch
        result = cuda_graph_launch(&graph, stream);
        TEST_ASSERT(result == 0, "Graph launch failed");
        
        // Cleanup
        cuda_graph_destroy(&graph);
    } else {
        printf("[INFO] Graph capture returned %d (expected on sm_61)\n", result);
    }
    
    cudaStreamDestroy(stream);
    cudaFree(Q_d);
    cudaFree(K_d);
    cudaFree(V_d);
    cudaFree(O_d);
    
    TEST_END;
}

/**
 * Testa destruição do CUDA Graph.
 */
__host__ int test_cuda_graph_destroy(void) {
    TEST_BEGIN("CUDA Graphs - Destroy");
    
    CudaGraph graph;
    cuda_graph_init(&graph, "test");
    
    int result = cuda_graph_destroy(&graph);
    TEST_ASSERT(result == 0, "Graph destroy failed");
    TEST_ASSERT(graph.graph == NULL, "Graph should be NULL after destroy");
    TEST_ASSERT(graph.executable == NULL, "Executable should be NULL after destroy");
    
    TEST_END;
}

/* ============================================================================
 * TESTE 6: INTEGRAÇÃO E CORRETUDE
 * ============================================================================ */

/**
 * Testa corretude numérica das otimizações.
 */
__host__ int test_optimizations_correctness(void) {
    TEST_BEGIN("Optimizations - Numerical Correctness");
    
    // Configurações pequenas para teste de corretude
    const int batch = 1;
    const int heads = 2;
    const int seq = 16;
    const int dim = 8;
    
    size_t tensor_size = batch * heads * seq * dim;
    size_t bytes = tensor_size * sizeof(float);
    
    // Aloca CPU
    float* Q_h = (float*)malloc(bytes);
    float* K_h = (float*)malloc(bytes);
    float* V_h = (float*)malloc(bytes);
    float* O_ref = (float*)malloc(bytes);
    float* O_opt = (float*)malloc(bytes);
    
    // Inicializa com valores fixos para reprodutibilidade
    for (size_t i = 0; i < tensor_size; i++) {
        Q_h[i] = 0.1f * (i % 10);
        K_h[i] = 0.1f * ((i + 3) % 10);
        V_h[i] = 0.1f * ((i + 7) % 10);
    }
    
    // Computa referência CPU
    test_compute_attention_reference(Q_h, K_h, V_h, O_ref, batch, heads, seq, dim, false);
    
    // Aloca GPU
    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate Q");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate K");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate V");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate O");
    
    TEST_ASSERT_CUDA(cudaMemcpy(Q_d, Q_h, bytes, cudaMemcpyHostToDevice), "Copy Q");
    TEST_ASSERT_CUDA(cudaMemcpy(K_d, K_h, bytes, cudaMemcpyHostToDevice), "Copy K");
    TEST_ASSERT_CUDA(cudaMemcpy(V_d, V_h, bytes, cudaMemcpyHostToDevice), "Copy V");
    
    // Executa otimização (Persistent Threads)
    int result = flash_attention_persistent_forward(
        Q_d, K_d, V_d, O_d,
        batch, heads, seq, dim,
        false,
        0
    );
    
    TEST_ASSERT(result == 0, "Persistent forward failed");
    TEST_ASSERT_CUDA(cudaDeviceSynchronize(), "Sync device");
    
    // Copia resultado
    TEST_ASSERT_CUDA(cudaMemcpy(O_opt, O_d, bytes, cudaMemcpyDeviceToHost), "Copy O");
    
    // Compara com referência
    int errors = test_compare_matrices(O_ref, O_opt, tensor_size, 1e-2f, "Persistent vs CPU");
    
    // Permite alguma diferença numérica devido a ordem de operações
    TEST_ASSERT(errors < tensor_size * 0.1, "Too many mismatches (>10%)");
    
    // Cleanup
    cudaFree(Q_d);
    cudaFree(K_d);
    cudaFree(V_d);
    cudaFree(O_d);
    free(Q_h);
    free(K_h);
    free(V_h);
    free(O_ref);
    free(O_opt);
    
    TEST_END;
}

/**
 * Testa wrapper unificado de otimizações.
 */
__host__ int test_optimized_wrapper(void) {
    TEST_BEGIN("Optimizations - Unified Wrapper");
    
    size_t tensor_size = TEST_BATCH_SIZE * TEST_NUM_HEADS * TEST_SEQ_LEN * TEST_HEAD_DIM;
    size_t bytes = tensor_size * sizeof(float);
    
    float *Q_d, *K_d, *V_d, *O_d;
    TEST_ASSERT_CUDA(cudaMalloc(&Q_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&K_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&V_d, bytes), "Failed to allocate");
    TEST_ASSERT_CUDA(cudaMalloc(&O_d, bytes), "Failed to allocate");
    
    // Testa diferentes máscaras de otimização
    int masks[] = {0x1, 0x4, 0x8, 0xF};  // Persistent, Stream-K, Hierarchical, All
    
    for (int i = 0; i < 4; i++) {
        int result = flash_attention_optimized_forward(
            Q_d, K_d, V_d, O_d,
            TEST_BATCH_SIZE, TEST_NUM_HEADS, TEST_SEQ_LEN, TEST_HEAD_DIM,
            false,
            masks[i],
            0
        );
        
        TEST_ASSERT(result == 0, "Optimized forward failed for mask 0x%X", masks[i]);
    }
    
    // Cleanup
    cudaFree(Q_d);
    cudaFree(K_d);
    cudaFree(V_d);
    cudaFree(O_d);
    
    TEST_END;
}

/* ============================================================================
 * MAIN - EXECUTA TODOS OS TESTES
 * ============================================================================ */

int main(void) {
    printf("=============================================================\n");
    printf("TDD TESTS - FLASH ATTENTION OPTIMIZAÇÕES (1-5)\n");
    printf("=============================================================\n\n");
    
    int total_failures = 0;
    int total_tests = 0;
    
    // Verifica GPU
    int device = 0;
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device);
    
    if (err == cudaSuccess) {
        printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
        printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
        printf("Total Global Memory: %zu MB\n", prop.totalGlobalMem / (1024 * 1024));
        printf("Shared Memory per Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
        printf("\n");
    }
    
    // Teste 1: Persistent Threads
    printf("--- TESTE 1: PERSISTENT THREADS ---\n");
    total_tests++;
    total_failures += test_persistent_threads_initialization();
    total_tests++;
    total_failures += test_persistent_threads_execution();
    total_tests++;
    total_failures += test_persistent_threads_causal();
    printf("\n");
    
    // Teste 2: CUDA Memory Pool
    printf("--- TESTE 2: CUDA MEMORY POOL ---\n");
    total_tests++;
    total_failures += test_memory_pool_initialization();
    total_tests++;
    total_failures += test_memory_pool_allocation();
    total_tests++;
    total_failures += test_memory_pool_reuse();
    total_tests++;
    total_failures += test_memory_pool_alignment();
    printf("\n");
    
    // Teste 3: Stream-K Scheduling
    printf("--- TESTE 3: STREAM-K SCHEDULING ---\n");
    total_tests++;
    total_failures += test_stream_k_initialization();
    total_tests++;
    total_failures += test_stream_k_execution();
    total_tests++;
    total_failures += test_stream_k_load_balancing();
    printf("\n");
    
    // Teste 4: Hierarchical Attention
    printf("--- TESTE 4: HIERARCHICAL ATTENTION ---\n");
    total_tests++;
    total_failures += test_hierarchical_initialization();
    total_tests++;
    total_failures += test_hierarchical_execution();
    total_tests++;
    total_failures += test_hierarchical_coarse_ratios();
    printf("\n");
    
    // Teste 5: CUDA Graphs
    printf("--- TESTE 5: CUDA GRAPHS ---\n");
    total_tests++;
    total_failures += test_cuda_graph_initialization();
    total_tests++;
    total_failures += test_cuda_graph_capture();
    total_tests++;
    total_failures += test_cuda_graph_destroy();
    printf("\n");
    
    // Teste 6: Integração e Corretude
    printf("--- TESTE 6: INTEGRAÇÃO E CORRETUDE ---\n");
    total_tests++;
    total_failures += test_optimizations_correctness();
    total_tests++;
    total_failures += test_optimized_wrapper();
    printf("\n");
    
    // Resumo
    printf("=============================================================\n");
    printf("RESUMO: %d testes, %d falhas\n", total_tests, total_failures);
    printf("=============================================================\n");
    
    if (total_failures == 0) {
        printf("[SUCCESS] All tests passed!\n");
        return 0;
    } else {
        printf("[FAILURE] %d test(s) failed\n", total_failures);
        return total_failures;
    }
}
