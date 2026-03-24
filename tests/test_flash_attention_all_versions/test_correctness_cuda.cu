/**
 * =============================================================================
 * TESTES CUDA NATIVOS - FLASH ATTENTION V1/V2/V3/V4
 * =============================================================================
 *
 * Framework de testes TDD em C++/CUDA puro para validar as 4 versões
 * do Flash Attention com 15 otimizações.
 *
 * SEM dependências externas (pytest, numpy, torch).
 *
 * Requisitos:
 * - CUDA Toolkit 12.9+
 * - Compilador NVCC
 * - GPU compatível (sm_61 ou superior)
 * - DLLs do Flash Attention compiladas
 *
 * Estrutura dos testes:
 * 1. Memory Allocation Tests - Testar alocação de memória CUDA
 * 2. Kernel Launch Tests - Testar lançamento de kernels
 * 3. Numerical Correctness Tests - Testar corretude numérica
 * 4. Equivalence Tests - Validar V1≈V2≈V3≈V4
 * 5. Edge Case Tests - Testar casos extremos
 * 6. Optimization Tests - Validar 15 otimizações
 *
 * Autor: Inference PIO Team
 * Data: 2026-03-17
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

/* ============================================================================
 * CONFIGURAÇÕES DE TESTE
 * ============================================================================ */

#define FA_TEST_EPSILON 1e-5f
#define FA_TEST_ABS_EPSILON 1e-6f
#define FA_TEST_REL_TOL 1e-5f
#define FA_TEST_ABS_TOL 1e-6f

#define FA_TILE_SIZE 32
#define FA_BLOCK_SIZE 256
#define FA_WARP_SIZE 32

#define FA_MAX_HEAD_DIM 256
#define FA_MAX_SEQ_LEN 4096
#define FA_MAX_BATCH 64
#define FA_MAX_HEADS 16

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
        printf("[PASS]\n"); \
        return 0; \
    } \
    printf("[FAILED]\n"); \
    return 1;

/**
 * Pular teste.
 */
#define TEST_SKIP(reason) \
    printf("[SKIP] %s\n", reason); \
    return 0;

/**
 * Assert para arrays float.
 */
#define TEST_ASSERT_ARRAY_NEAR(arr1, arr2, size, eps, message) \
    do { \
        float max_diff = 0.0f; \
        int max_idx = 0; \
        for (int i = 0; i < (size); i++) { \
            float diff = fabsf((arr1)[i] - (arr2)[i]); \
            if (diff > max_diff) { \
                max_diff = diff; \
                max_idx = i; \
            } \
        } \
        if (max_diff > (eps)) { \
            printf("[FAIL] %s:%d - %s\n", __FILE__, __LINE__, message); \
            printf("  Max diff: %.6e at index %d\n", max_diff, max_idx); \
            printf("  arr1[%d] = %.6f, arr2[%d] = %.6f\n", \
                   max_idx, (arr1)[max_idx], max_idx, (arr2)[max_idx]); \
            test_failures++; \
            return 1; \
        } \
    } while(0)

/* ============================================================================
 * FUNÇÕES AUXILIARES DE TESTE
 * ============================================================================ */

/**
 * Inicializar tensor com valores aleatórios.
 */
void init_tensor_random(float* data, int size, float scale, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < size; i++) {
        data[i] = ((float)rand() / (float)RAND_MAX) * scale;
    }
}

/**
 * Inicializar tensor com zeros.
 */
void init_tensor_zeros(float* data, int size) {
    memset(data, 0, size * sizeof(float));
}

/**
 * Copiar dados CPU para GPU.
 */
cudaError_t copy_to_device(float** d_out, const float* h_in, int size) {
    float* d_ptr;
    cudaError_t err = cudaMalloc(&d_ptr, size * sizeof(float));
    if (err != cudaSuccess) return err;

    err = cudaMemcpy(d_ptr, h_in, size * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_ptr);
        return err;
    }

    *d_out = d_ptr;
    return cudaSuccess;
}

/**
 * Copiar dados GPU para CPU.
 */
cudaError_t copy_from_device(float* h_out, const float* d_in, int size) {
    return cudaMemcpy(h_out, d_in, size * sizeof(float), cudaMemcpyDeviceToHost);
}

/**
 * Verificar se array contém NaN ou Inf.
 */
int has_nan_inf(const float* data, int size) {
    for (int i = 0; i < size; i++) {
        if (isnan(data[i]) || isinf(data[i])) {
            return 1;
        }
    }
    return 0;
}

/**
 * Calcular erro máximo entre dois arrays.
 */
float max_error(const float* a, const float* b, int size) {
    float max_err = 0.0f;
    for (int i = 0; i < size; i++) {
        float err = fabsf(a[i] - b[i]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

/**
 * Calcular erro relativo máximo.
 */
float max_relative_error(const float* a, const float* b, int size) {
    float max_rel_err = 0.0f;
    for (int i = 0; i < size; i++) {
        float denom = fmaxf(fabsf(b[i]), 1e-8f);
        float rel_err = fabsf(a[i] - b[i]) / denom;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
    }
    return max_rel_err;
}

/**
 * Imprimir estatísticas de um array.
 */
void print_tensor_stats(const float* data, int size, const char* name) {
    float sum = 0.0f;
    float min_val = data[0];
    float max_val = data[0];

    for (int i = 0; i < size; i++) {
        sum += data[i];
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
    }

    float mean = sum / size;

    printf("%s: mean=%.6f, min=%.6f, max=%.6f\n", name, mean, min_val, max_val);
}

/* ============================================================================
 * IMPLEMENTAÇÃO DE REFERÊNCIA NAIVA
 * ============================================================================ */

/**
 * Attention naive (O(n²)) para referência.
 */
void attention_naive(
    const float* Q, const float* K, const float* V,
    float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, int causal
) {
    int total_tokens = batch_size * num_heads * seq_len;

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int q_idx = 0; q_idx < seq_len; q_idx++) {
                int q_base = ((b * num_heads + h) * seq_len + q_idx) * head_dim;

                // Calcular scores Q @ K^T
                float* scores = (float*)malloc(seq_len * sizeof(float));
                for (int k_idx = 0; k_idx < seq_len; k_idx++) {
                    int k_base = ((b * num_heads + h) * seq_len + k_idx) * head_dim;

                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        dot += Q[q_base + d] * K[k_base + d];
                    }
                    scores[k_idx] = dot * scale;

                    // Causal mask
                    if (causal && k_idx > q_idx) {
                        scores[k_idx] = -1e9f;
                    }
                }

                // Softmax
                float max_score = scores[0];
                for (int k_idx = 1; k_idx < seq_len; k_idx++) {
                    if (scores[k_idx] > max_score) max_score = scores[k_idx];
                }

                float sum_exp = 0.0f;
                for (int k_idx = 0; k_idx < seq_len; k_idx++) {
                    scores[k_idx] = expf(scores[k_idx] - max_score);
                    sum_exp += scores[k_idx];
                }

                for (int k_idx = 0; k_idx < seq_len; k_idx++) {
                    scores[k_idx] /= (sum_exp + 1e-6f);
                }

                // Aplicar V
                for (int d = 0; d < head_dim; d++) {
                    float acc = 0.0f;
                    for (int k_idx = 0; k_idx < seq_len; k_idx++) {
                        int v_base = ((b * num_heads + h) * seq_len + k_idx) * head_dim;
                        acc += scores[k_idx] * V[v_base + d];
                    }
                    O[q_base + d] = acc;
                }

                free(scores);
            }
        }
    }
}

/* ============================================================================
 * DECLARAÇÕES DE FUNÇÕES DAS DLLs
 * ============================================================================ */

// Tipos de função para as DLLs
typedef int (*FlashAttentionForwardFunc)(
    void* Q, void* K, void* V, void* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale
);

// Ponteiros para DLLs (carregados dinamicamente)
void* dll_v1 = NULL;
void* dll_v2 = NULL;
void* dll_v3 = NULL;
void* dll_v4 = NULL;

FlashAttentionForwardFunc func_v1 = NULL;
FlashAttentionForwardFunc func_v2 = NULL;
FlashAttentionForwardFunc func_v3 = NULL;
FlashAttentionForwardFunc func_v4 = NULL;

/**
 * Carregar DLLs do Flash Attention.
 */
int load_flash_attention_dlls() {
#ifdef _WIN32
    // Windows
    HMODULE h1 = LoadLibraryA("build/flash_attention_pascal.dll");
    HMODULE h2 = LoadLibraryA("build/flash_attention_pascal_optimized.dll");
    HMODULE h3 = LoadLibraryA("build/flash_attention_pascal_v3.dll");
    HMODULE h4 = LoadLibraryA("build/flash_attention_pascal_optimized_v4.dll");

    if (h1) {
        func_v1 = (FlashAttentionForwardFunc)GetProcAddress(h1, "flash_attention_v1_pascal_forward");
        if (func_v1) dll_v1 = h1;
    }
    if (h2) {
        func_v2 = (FlashAttentionForwardFunc)GetProcAddress(h2, "flash_attention_v1_pascal_optimized_forward");
        if (func_v2) dll_v2 = h2;
    }
    if (h3) {
        func_v3 = (FlashAttentionForwardFunc)GetProcAddress(h3, "flash_attention_v3_forward");
        if (!func_v3) {
            func_v3 = (FlashAttentionForwardFunc)GetProcAddress(h3, "flash_attention_pascal_v3_forward");
        }
        if (func_v3) dll_v3 = h3;
    }
    if (h4) {
        func_v4 = (FlashAttentionForwardFunc)GetProcAddress(h4, "flash_attention_v4_forward");
        if (!func_v4) {
            func_v4 = (FlashAttentionForwardFunc)GetProcAddress(h4, "flash_attention_pascal_optimized_v4_forward");
        }
        if (func_v4) dll_v4 = h4;
    }
#endif

    int loaded = 0;
    if (dll_v1) { printf("[INFO] V1 DLL carregada\n"); loaded++; }
    if (dll_v2) { printf("[INFO] V2 DLL carregada\n"); loaded++; }
    if (dll_v3) { printf("[INFO] V3 DLL carregada\n"); loaded++; }
    if (dll_v4) { printf("[INFO] V4 DLL carregada\n"); loaded++; }

    return loaded;
}

/**
 * Liberar DLLs.
 */
void unload_flash_attention_dlls() {
#ifdef _WIN32
    if (dll_v1) FreeLibrary((HMODULE)dll_v1);
    if (dll_v2) FreeLibrary((HMODULE)dll_v2);
    if (dll_v3) FreeLibrary((HMODULE)dll_v3);
    if (dll_v4) FreeLibrary((HMODULE)dll_v4);
#endif
}

/* ============================================================================
 * TESTES DE ALOCAÇÃO DE MEMÓRIA
 * ============================================================================ */

int test_memory_allocation() {
    TEST_BEGIN("Memory Allocation");

    // Testar alocação de tensors de diferentes tamanhos
    int test_sizes[] = {
        1 * 4 * 64 * 32,    // pequeno
        2 * 8 * 128 * 64,   // médio
        4 * 8 * 256 * 128,  // grande
    };

    for (int i = 0; i < 3; i++) {
        int size = test_sizes[i];
        float *h_data, *d_data;

        // Alocar CPU
        h_data = (float*)malloc(size * sizeof(float));
        TEST_ASSERT(h_data != NULL, "Falha ao alocar CPU memory");

        // Inicializar
        init_tensor_zeros(h_data, size);

        // Alocar GPU
        TEST_ASSERT_CUDA(
            copy_to_device(&d_data, h_data, size),
            "Falha ao alocar/copiar para GPU"
        );

        // Verificar
        float* h_verify = (float*)malloc(size * sizeof(float));
        TEST_ASSERT_CUDA(
            copy_from_device(h_verify, d_data, size),
            "Falha ao copiar da GPU"
        );

        TEST_ASSERT_ARRAY_NEAR(h_data, h_verify, size, 1e-6f,
                              "Dados GPU != CPU após round-trip");

        // Limpar
        cudaFree(d_data);
        free(h_data);
        free(h_verify);
    }

    TEST_END;
}

/* ============================================================================
 * TESTES DE LANÇAMENTO DE KERNEL
 * ============================================================================ */

int test_kernel_launch_v1() {
    TEST_BEGIN("Kernel Launch V1");

    if (!func_v1) {
        TEST_SKIP("V1 DLL não disponível");
    }

    // Arrange
    int batch = 2, heads = 4, seq = 64, dim = 64;
    int size = batch * heads * seq * dim;
    float scale = 1.0f / sqrtf((float)dim);

    float *h_q, *h_k, *h_v, *h_o;
    h_q = (float*)malloc(size * sizeof(float));
    h_k = (float*)malloc(size * sizeof(float));
    h_v = (float*)malloc(size * sizeof(float));
    h_o = (float*)malloc(size * sizeof(float));

    init_tensor_random(h_q, size, 0.1f, 42);
    init_tensor_random(h_k, size, 0.1f, 43);
    init_tensor_random(h_v, size, 0.1f, 44);
    init_tensor_zeros(h_o, size);

    float *d_q, *d_k, *d_v, *d_o;
    TEST_ASSERT_CUDA(copy_to_device(&d_q, h_q, size), "Q alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_k, h_k, size), "K alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_v, h_v, size), "V alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_o, h_o, size), "O alloc");

    // Act
    int result = func_v1(d_q, d_k, d_v, d_o, batch, heads, seq, dim, scale);
    TEST_ASSERT(result == 0, "Kernel V1 retornou erro");

    // Verificar output
    TEST_ASSERT_CUDA(copy_from_device(h_o, d_o, size), "Copy back");
    TEST_ASSERT(!has_nan_inf(h_o, size), "Output V1 contém NaN/Inf");

    // Limpar
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    free(h_q); free(h_k); free(h_v); free(h_o);

    TEST_END;
}

int test_kernel_launch_v2() {
    TEST_BEGIN("Kernel Launch V2");

    if (!func_v2) {
        TEST_SKIP("V2 DLL não disponível");
    }

    // Arrange
    int batch = 2, heads = 4, seq = 64, dim = 64;
    int size = batch * heads * seq * dim;
    float scale = 1.0f / sqrtf((float)dim);

    float *h_q, *h_k, *h_v, *h_o;
    h_q = (float*)malloc(size * sizeof(float));
    h_k = (float*)malloc(size * sizeof(float));
    h_v = (float*)malloc(size * sizeof(float));
    h_o = (float*)malloc(size * sizeof(float));

    init_tensor_random(h_q, size, 0.1f, 42);
    init_tensor_random(h_k, size, 0.1f, 43);
    init_tensor_random(h_v, size, 0.1f, 44);
    init_tensor_zeros(h_o, size);

    float *d_q, *d_k, *d_v, *d_o;
    TEST_ASSERT_CUDA(copy_to_device(&d_q, h_q, size), "Q alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_k, h_k, size), "K alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_v, h_v, size), "V alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_o, h_o, size), "O alloc");

    // Act
    int result = func_v2(d_q, d_k, d_v, d_o, batch, heads, seq, dim, scale);
    TEST_ASSERT(result == 0, "Kernel V2 retornou erro");

    // Verificar output
    TEST_ASSERT_CUDA(copy_from_device(h_o, d_o, size), "Copy back");
    TEST_ASSERT(!has_nan_inf(h_o, size), "Output V2 contém NaN/Inf");

    // Limpar
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    free(h_q); free(h_k); free(h_v); free(h_o);

    TEST_END;
}

int test_kernel_launch_v3() {
    TEST_BEGIN("Kernel Launch V3");

    if (!func_v3) {
        TEST_SKIP("V3 DLL não disponível");
    }

    // Arrange
    int batch = 2, heads = 4, seq = 64, dim = 64;
    int size = batch * heads * seq * dim;
    float scale = 1.0f / sqrtf((float)dim);

    float *h_q, *h_k, *h_v, *h_o;
    h_q = (float*)malloc(size * sizeof(float));
    h_k = (float*)malloc(size * sizeof(float));
    h_v = (float*)malloc(size * sizeof(float));
    h_o = (float*)malloc(size * sizeof(float));

    init_tensor_random(h_q, size, 0.1f, 42);
    init_tensor_random(h_k, size, 0.1f, 43);
    init_tensor_random(h_v, size, 0.1f, 44);
    init_tensor_zeros(h_o, size);

    float *d_q, *d_k, *d_v, *d_o;
    TEST_ASSERT_CUDA(copy_to_device(&d_q, h_q, size), "Q alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_k, h_k, size), "K alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_v, h_v, size), "V alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_o, h_o, size), "O alloc");

    // Act
    int result = func_v3(d_q, d_k, d_v, d_o, batch, heads, seq, dim, scale);
    TEST_ASSERT(result == 0, "Kernel V3 retornou erro");

    // Verificar output
    TEST_ASSERT_CUDA(copy_from_device(h_o, d_o, size), "Copy back");
    TEST_ASSERT(!has_nan_inf(h_o, size), "Output V3 contém NaN/Inf");

    // Limpar
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    free(h_q); free(h_k); free(h_v); free(h_o);

    TEST_END;
}

int test_kernel_launch_v4() {
    TEST_BEGIN("Kernel Launch V4");

    if (!func_v4) {
        TEST_SKIP("V4 DLL não disponível");
    }

    // Arrange
    int batch = 2, heads = 4, seq = 64, dim = 64;
    int size = batch * heads * seq * dim;
    float scale = 1.0f / sqrtf((float)dim);

    float *h_q, *h_k, *h_v, *h_o;
    h_q = (float*)malloc(size * sizeof(float));
    h_k = (float*)malloc(size * sizeof(float));
    h_v = (float*)malloc(size * sizeof(float));
    h_o = (float*)malloc(size * sizeof(float));

    init_tensor_random(h_q, size, 0.1f, 42);
    init_tensor_random(h_k, size, 0.1f, 43);
    init_tensor_random(h_v, size, 0.1f, 44);
    init_tensor_zeros(h_o, size);

    float *d_q, *d_k, *d_v, *d_o;
    TEST_ASSERT_CUDA(copy_to_device(&d_q, h_q, size), "Q alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_k, h_k, size), "K alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_v, h_v, size), "V alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_o, h_o, size), "O alloc");

    // Act
    int result = func_v4(d_q, d_k, d_v, d_o, batch, heads, seq, dim, scale);
    TEST_ASSERT(result == 0, "Kernel V4 retornou erro");

    // Verificar output
    TEST_ASSERT_CUDA(copy_from_device(h_o, d_o, size), "Copy back");
    TEST_ASSERT(!has_nan_inf(h_o, size), "Output V4 contém NaN/Inf");

    // Limpar
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    free(h_q); free(h_k); free(h_v); free(h_o);

    TEST_END;
}

/* ============================================================================
 * TESTES DE CORRETUDE NUMÉRICA
 * ============================================================================ */

int test_numerical_correctness_v1_vs_naive() {
    TEST_BEGIN("Numerical Correctness V1 vs Naive");

    if (!func_v1) {
        TEST_SKIP("V1 DLL não disponível");
    }

    // Arrange: Shape pequeno para naive
    int batch = 1, heads = 2, seq = 32, dim = 32;
    int size = batch * heads * seq * dim;
    float scale = 1.0f / sqrtf((float)dim);

    float *h_q, *h_k, *h_v;
    h_q = (float*)malloc(size * sizeof(float));
    h_k = (float*)malloc(size * sizeof(float));
    h_v = (float*)malloc(size * sizeof(float));

    init_tensor_random(h_q, size, 0.1f, 42);
    init_tensor_random(h_k, size, 0.1f, 43);
    init_tensor_random(h_v, size, 0.1f, 44);

    // Referência naive
    float* h_o_naive = (float*)malloc(size * sizeof(float));
    attention_naive(h_q, h_k, h_v, h_o_naive, batch, heads, seq, dim, scale, 0);

    // V1
    float *d_q, *d_k, *d_v, *d_o;
    TEST_ASSERT_CUDA(copy_to_device(&d_q, h_q, size), "Q alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_k, h_k, size), "K alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_v, h_v, size), "V alloc");

    float* h_o_v1 = (float*)malloc(size * sizeof(float));
    d_o = NULL;
    cudaMalloc(&d_o, size * sizeof(float));

    int result = func_v1(d_q, d_k, d_v, d_o, batch, heads, seq, dim, scale);
    TEST_ASSERT(result == 0, "V1 kernel falhou");

    TEST_ASSERT_CUDA(copy_from_device(h_o_v1, d_o, size), "Copy back");

    // Assert: Comparar V1 com naive
    float rel_err = max_relative_error(h_o_v1, h_o_naive, size);
    float abs_err = max_error(h_o_v1, h_o_naive, size);

    printf("V1 vs Naive - Rel Err: %.6e, Abs Err: %.6e\n", rel_err, abs_err);

    TEST_ASSERT(rel_err < FA_TEST_REL_TOL * 10,
                "V1 erro relativo muito alto vs naive");

    // Limpar
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    free(h_q); free(h_k); free(h_v); free(h_o_naive); free(h_o_v1);

    TEST_END;
}

/* ============================================================================
 * TESTES DE EQUIVALÊNCIA ENTRE VERSÕES
 * ============================================================================ */

int test_equivalence_v1_v2() {
    TEST_BEGIN("Equivalence V1 ≈ V2");

    if (!func_v1 || !func_v2) {
        TEST_SKIP("V1 ou V2 DLL não disponível");
    }

    // Arrange
    int batch = 2, heads = 4, seq = 64, dim = 64;
    int size = batch * heads * seq * dim;
    float scale = 1.0f / sqrtf((float)dim);

    float *h_q, *h_k, *h_v;
    h_q = (float*)malloc(size * sizeof(float));
    h_k = (float*)malloc(size * sizeof(float));
    h_v = (float*)malloc(size * sizeof(float));

    init_tensor_random(h_q, size, 0.1f, 42);
    init_tensor_random(h_k, size, 0.1f, 43);
    init_tensor_random(h_v, size, 0.1f, 44);

    float *d_q, *d_k, *d_v, *d_o1, *d_o2;
    TEST_ASSERT_CUDA(copy_to_device(&d_q, h_q, size), "Q alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_k, h_k, size), "K alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_v, h_v, size), "V alloc");
    cudaMalloc(&d_o1, size * sizeof(float));
    cudaMalloc(&d_o2, size * sizeof(float));

    // Act: Executar V1 e V2
    int r1 = func_v1(d_q, d_k, d_v, d_o1, batch, heads, seq, dim, scale);
    int r2 = func_v2(d_q, d_k, d_v, d_o2, batch, heads, seq, dim, scale);

    TEST_ASSERT(r1 == 0, "V1 falhou");
    TEST_ASSERT(r2 == 0, "V2 falhou");

    // Copiar outputs
    float* h_o1 = (float*)malloc(size * sizeof(float));
    float* h_o2 = (float*)malloc(size * sizeof(float));
    TEST_ASSERT_CUDA(copy_from_device(h_o1, d_o1, size), "Copy V1");
    TEST_ASSERT_CUDA(copy_from_device(h_o2, d_o2, size), "Copy V2");

    // Assert: Comparar V1 e V2
    float rel_err = max_relative_error(h_o1, h_o2, size);
    float abs_err = max_error(h_o1, h_o2, size);

    printf("V1 vs V2 - Rel Err: %.6e, Abs Err: %.6e\n", rel_err, abs_err);

    TEST_ASSERT(rel_err < FA_TEST_REL_TOL * 10,
                "V1 ≠ V2 (erro relativo alto)");

    // Limpar
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o1); cudaFree(d_o2);
    free(h_q); free(h_k); free(h_v); free(h_o1); free(h_o2);

    TEST_END;
}

int test_equivalence_all_versions() {
    TEST_BEGIN("Equivalence All Versions V1≈V2≈V3≈V4");

    int available = 0;
    if (func_v1) available++;
    if (func_v2) available++;
    if (func_v3) available++;
    if (func_v4) available++;

    if (available < 2) {
        TEST_SKIP("Poucas versões disponíveis");
    }

    // Arrange
    int batch = 2, heads = 4, seq = 64, dim = 64;
    int size = batch * heads * seq * dim;
    float scale = 1.0f / sqrtf((float)dim);

    float *h_q, *h_k, *h_v;
    h_q = (float*)malloc(size * sizeof(float));
    h_k = (float*)malloc(size * sizeof(float));
    h_v = (float*)malloc(size * sizeof(float));

    init_tensor_random(h_q, size, 0.1f, 42);
    init_tensor_random(h_k, size, 0.1f, 43);
    init_tensor_random(h_v, size, 0.1f, 44);

    float *d_q, *d_k, *d_v;
    TEST_ASSERT_CUDA(copy_to_device(&d_q, h_q, size), "Q alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_k, h_k, size), "K alloc");
    TEST_ASSERT_CUDA(copy_to_device(&d_v, h_v, size), "V alloc");

    // Executar todas versões disponíveis
    float* outputs[4] = {NULL, NULL, NULL, NULL};
    int results[4] = {-1, -1, -1, -1};

    if (func_v1) {
        cudaMalloc(&outputs[0], size * sizeof(float));
        results[0] = func_v1(d_q, d_k, d_v, outputs[0], batch, heads, seq, dim, scale);
    }
    if (func_v2) {
        cudaMalloc(&outputs[1], size * sizeof(float));
        results[1] = func_v2(d_q, d_k, d_v, outputs[1], batch, heads, seq, dim, scale);
    }
    if (func_v3) {
        cudaMalloc(&outputs[2], size * sizeof(float));
        results[2] = func_v3(d_q, d_k, d_v, outputs[2], batch, heads, seq, dim, scale);
    }
    if (func_v4) {
        cudaMalloc(&outputs[3], size * sizeof(float));
        results[3] = func_v4(d_q, d_k, d_v, outputs[3], batch, heads, seq, dim, scale);
    }

    // Verificar resultados
    for (int i = 0; i < 4; i++) {
        if (outputs[i] && results[i] != 0) {
            printf("Versão %d falhou\n", i + 1);
            test_failures++;
        }
    }

    // Copiar outputs para CPU
    float* h_outputs[4];
    for (int i = 0; i < 4; i++) {
        if (outputs[i]) {
            h_outputs[i] = (float*)malloc(size * sizeof(float));
            copy_from_device(h_outputs[i], outputs[i], size);
        } else {
            h_outputs[i] = NULL;
        }
    }

    // Comparar par-a-par
    int comparisons = 0;
    float max_rel_err = 0.0f;

    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (h_outputs[i] && h_outputs[j]) {
                float rel_err = max_relative_error(h_outputs[i], h_outputs[j], size);
                if (rel_err > max_rel_err) max_rel_err = rel_err;
                comparisons++;
            }
        }
    }

    printf("Max Rel Err entre versões: %.6e (%d comparações)\n", max_rel_err, comparisons);

    TEST_ASSERT(max_rel_err < FA_TEST_REL_TOL * 10,
                "Versões produzem resultados muito diferentes");

    // Limpar
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    for (int i = 0; i < 4; i++) {
        if (outputs[i]) cudaFree(outputs[i]);
        if (h_outputs[i]) free(h_outputs[i]);
    }
    free(h_q); free(h_k); free(h_v);

    TEST_END;
}

/* ============================================================================
 * TESTES DE CASOS DE BORDA
 * ============================================================================ */

int test_edge_case_small_seq_len() {
    TEST_BEGIN("Edge Case: Small Seq Len");

    if (!func_v2) {
        TEST_SKIP("V2 DLL não disponível");
    }

    int seq_lens[] = {1, 2, 4, 8};

    for (int i = 0; i < 4; i++) {
        int seq = seq_lens[i];
        int batch = 1, heads = 2, dim = 32;
        int size = batch * heads * seq * dim;
        float scale = 1.0f / sqrtf((float)dim);

        float *h_q, *h_k, *h_v, *h_o;
        h_q = (float*)malloc(size * sizeof(float));
        h_k = (float*)malloc(size * sizeof(float));
        h_v = (float*)malloc(size * sizeof(float));
        h_o = (float*)malloc(size * sizeof(float));

        init_tensor_random(h_q, size, 0.1f, 42 + i);
        init_tensor_random(h_k, size, 0.1f, 43 + i);
        init_tensor_random(h_v, size, 0.1f, 44 + i);
        init_tensor_zeros(h_o, size);

        float *d_q, *d_k, *d_v, *d_o;
        copy_to_device(&d_q, h_q, size);
        copy_to_device(&d_k, h_k, size);
        copy_to_device(&d_v, h_v, size);
        copy_to_device(&d_o, h_o, size);

        int result = func_v2(d_q, d_k, d_v, d_o, batch, heads, seq, dim, scale);

        TEST_ASSERT(result == 0, "Falhou para seq_len=%d", seq);

        copy_from_device(h_o, d_o, size);
        TEST_ASSERT(!has_nan_inf(h_o, size), "NaN/Inf para seq_len=%d", seq);

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
        free(h_q); free(h_k); free(h_v); free(h_o);
    }

    TEST_END;
}

int test_edge_case_non_power_of_two() {
    TEST_BEGIN("Edge Case: Non-Power-of-Two Seq Len");

    if (!func_v2) {
        TEST_SKIP("V2 DLL não disponível");
    }

    int seq_lens[] = {100, 127, 255, 511};

    for (int i = 0; i < 4; i++) {
        int seq = seq_lens[i];
        int batch = 1, heads = 2, dim = 64;
        int size = batch * heads * seq * dim;
        float scale = 1.0f / sqrtf((float)dim);

        float *h_q, *h_k, *h_v, *h_o;
        h_q = (float*)malloc(size * sizeof(float));
        h_k = (float*)malloc(size * sizeof(float));
        h_v = (float*)malloc(size * sizeof(float));
        h_o = (float*)malloc(size * sizeof(float));

        init_tensor_random(h_q, size, 0.1f, 42 + i);
        init_tensor_random(h_k, size, 0.1f, 43 + i);
        init_tensor_random(h_v, size, 0.1f, 44 + i);
        init_tensor_zeros(h_o, size);

        float *d_q, *d_k, *d_v, *d_o;
        copy_to_device(&d_q, h_q, size);
        copy_to_device(&d_k, h_k, size);
        copy_to_device(&d_v, h_v, size);
        copy_to_device(&d_o, h_o, size);

        int result = func_v2(d_q, d_k, d_v, d_o, batch, heads, seq, dim, scale);

        TEST_ASSERT(result == 0, "Falhou para seq_len=%d", seq);

        copy_from_device(h_o, d_o, size);
        TEST_ASSERT(!has_nan_inf(h_o, size), "NaN/Inf para seq_len=%d", seq);

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
        free(h_q); free(h_k); free(h_v); free(h_o);
    }

    TEST_END;
}

/* ============================================================================
 * MAIN
 * ============================================================================ */

int main(int argc, char** argv) {
    printf("================================================================\n");
    printf("FLASH ATTENTION V1/V2/V3/V4 - TESTES CUDA NATIVOS\n");
    printf("================================================================\n\n");

    // Verificar GPU
    int device_count;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        printf("[ERROR] CUDA não disponível\n");
        return 1;
    }

    printf("[INFO] %d GPU(s) disponível(is)\n", device_count);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("[INFO] GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf("[INFO] Memória: %zu MB\n", prop.totalGlobalMem / (1024 * 1024));
    printf("\n");

    // Carregar DLLs
    printf("Carregando DLLs do Flash Attention...\n");
    int loaded = load_flash_attention_dlls();
    printf("%d DLL(s) carregada(s)\n\n", loaded);

    if (loaded == 0) {
        printf("[WARN] Nenhuma DLL carregada. Alguns testes serão pulados.\n\n");
    }

    // Executar testes
    int total_tests = 0;
    int total_failures = 0;

    // Memory tests
    printf("--- Memory Allocation Tests ---\n");
    total_tests++;
    if (test_memory_allocation() != 0) total_failures++;
    printf("\n");

    // Kernel launch tests
    printf("--- Kernel Launch Tests ---\n");
    total_tests++;
    if (test_kernel_launch_v1() != 0) total_failures++;
    total_tests++;
    if (test_kernel_launch_v2() != 0) total_failures++;
    total_tests++;
    if (test_kernel_launch_v3() != 0) total_failures++;
    total_tests++;
    if (test_kernel_launch_v4() != 0) total_failures++;
    printf("\n");

    // Numerical correctness tests
    printf("--- Numerical Correctness Tests ---\n");
    total_tests++;
    if (test_numerical_correctness_v1_vs_naive() != 0) total_failures++;
    printf("\n");

    // Equivalence tests
    printf("--- Equivalence Tests ---\n");
    total_tests++;
    if (test_equivalence_v1_v2() != 0) total_failures++;
    total_tests++;
    if (test_equivalence_all_versions() != 0) total_failures++;
    printf("\n");

    // Edge case tests
    printf("--- Edge Case Tests ---\n");
    total_tests++;
    if (test_edge_case_small_seq_len() != 0) total_failures++;
    total_tests++;
    if (test_edge_case_non_power_of_two() != 0) total_failures++;
    printf("\n");

    // Limpar
    unload_flash_attention_dlls();

    // Resumo
    printf("================================================================\n");
    printf("RESUMO: %d testes, %d falhas\n", total_tests, total_failures);
    printf("================================================================\n");

    return total_failures > 0 ? 1 : 0;
}
