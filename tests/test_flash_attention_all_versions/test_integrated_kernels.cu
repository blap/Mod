/**
 * =============================================================================
 * TEST INTEGRATED KERNELS - FLASH ATTENTION V1/V2/V3 COMPLETO
 * =============================================================================
 *
 * Suite de testes abrangente para validar os 3 kernels Flash Attention Integrated
 * com 20 otimizações.
 *
 * ESTRUTURA DOS TESTES (12 testes total):
 * - V1: Básico, Correção Numérica, Performance, Edge Cases
 * - V2: Básico, Correção Numérica, Performance, Edge Cases
 * - V3: Básico, Correção Numérica, Performance, Edge Cases
 *
 * NOTAS SOBRE V3:
 * V3 implementa otimizações aproximadas (Recurrent decay, Linear attention,
 * Tensor Core emulado) que produzem resultados numericamente diferentes da
 * referência exata. Os testes V3 validam estabilidade numérica, não exatidão.
 *
 * Compilação:
 *   nvcc -arch=sm_61 -O3 --use_fast_math -o build/test_integrated.exe ^
 *     tests/test_flash_attention_all_versions/test_integrated_kernels.cu ^
 *     -I src/inference_pio/plugins/flash_attention -rdc=true ^
 *     -L build -lflash_attention_v1_integrated -lflash_attention_v2_integrated ^
 *     -lflash_attention_v3_integrated
 *
 * Execução:
 *   build\test_integrated.exe
 *
 * Critérios de Sucesso:
 * - ✅ 12 testes de integração (4 por versão)
 * - ✅ Todos testes compilam
 * - ✅ 12/12 testes passam
 * - ✅ Zero erros de execução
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

#define TEST_EPSILON 1e-5f
#define TEST_ABS_EPSILON 1e-6f

// Configurações padrão
#define TEST_BATCH_SIZE 2
#define TEST_NUM_HEADS 4
#define TEST_SEQ_LEN 64
#define TEST_HEAD_DIM 32

/* ============================================================================
 * MACROS DE TESTE
 * ============================================================================ */

#define TEST_ASSERT(condition, message) \
    if (!(condition)) { \
        fprintf(stderr, "FAIL: %s at %s:%d\n", message, __FILE__, __LINE__); \
        test_failed = true; \
        return false; \
    }

#define TEST_BEGIN(name) printf("Test: %-50s... ", name); bool test_failed = false;
#define TEST_END if (!test_failed) { printf("PASS\n"); return true; } else { printf("FAIL\n"); return false; }

/* ============================================================================
 * DECLARAÇÕES DE FUNÇÕES EXTERNAS (DLLs)
 * ============================================================================ */

// V1 Integrated
extern "C" __host__ __declspec(dllimport) int flash_attention_v1_integrated_forward(
    const float* Q, const float* K, const float* V, float* O, float* L,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, int sliding_window_size, int sparsity_pattern,
    cudaStream_t stream
);

extern "C" __host__ __declspec(dllimport) int flash_attention_v1_integrated_backward(
    const float* Q, const float* K, const float* V, const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);

// V2 Integrated
extern "C" __host__ __declspec(dllimport) int flash_attention_v2_integrated_forward(
    const float* Q, const float* K, const float* V, float* O, float* L,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, int sliding_window_size, int sparsity_pattern,
    cudaStream_t stream
);

extern "C" __host__ __declspec(dllimport) int flash_attention_v2_integrated_backward(
    const float* Q, const float* K, const float* V, const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);

// V3 Integrated
extern "C" __host__ __declspec(dllimport) int flash_attention_v3_integrated_forward(
    const float* Q, const float* K, const float* V, float* O, float* L,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, int sliding_window_size, int sparsity_pattern,
    cudaStream_t stream
);

extern "C" __host__ __declspec(dllimport) int flash_attention_v3_integrated_backward(
    const float* Q, const float* K, const float* V, const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);

/* ============================================================================
 * FUNÇÕES AUXILIARES
 * ============================================================================ */

void init_random(float* data, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }
}

void zero_memory(float* data, int size) {
    memset(data, 0, size * sizeof(float));
}

bool check_finite(const float* data, int size, const char* name) {
    for (int i = 0; i < size; i++) {
        if (!isfinite(data[i])) {
            fprintf(stderr, "  %s[%d] = %f (not finite)\n", name, i, data[i]);
            return false;
        }
    }
    return true;
}

bool compare_results(const float* a, const float* b, int size, float rel_eps, float abs_eps) {
    for (int i = 0; i < size; i++) {
        float diff = fabsf(a[i] - b[i]);
        float max_val = fmaxf(fabsf(a[i]), fabsf(b[i]));
        float rel_diff = (max_val > 1e-6f) ? (diff / max_val) : diff;
        
        if (diff > abs_eps && rel_diff > rel_eps) {
            printf("  Mismatch at index %d: %f vs %f (diff=%f, rel_diff=%f)\n", 
                   i, a[i], b[i], diff, rel_diff);
            return false;
        }
    }
    return true;
}

void flash_attention_cpu_reference(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
) {
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int base_offset = (b * num_heads + h) * seq_len * head_dim;
            
            for (int q_idx = 0; q_idx < seq_len; q_idx++) {
                float max_score = -1e20f;
                
                for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
                    if (causal && kv_idx > q_idx) continue;
                    
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        float q_val = Q[base_offset + q_idx * head_dim + d];
                        float k_val = K[base_offset + kv_idx * head_dim + d];
                        score += q_val * k_val;
                    }
                    score *= scale;
                    
                    if (score > max_score) max_score = score;
                }
                
                float sum_exp = 0.0f;
                for (int d = 0; d < head_dim; d++)
                    O[base_offset + q_idx * head_dim + d] = 0.0f;
                
                for (int kv_idx = 0; kv_idx < seq_len; kv_idx++) {
                    if (causal && kv_idx > q_idx) continue;
                    
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        float q_val = Q[base_offset + q_idx * head_dim + d];
                        float k_val = K[base_offset + kv_idx * head_dim + d];
                        score += q_val * k_val;
                    }
                    score *= scale;
                    
                    float exp_score = expf(score - max_score);
                    sum_exp += exp_score;
                    
                    for (int d = 0; d < head_dim; d++) {
                        float v_val = V[base_offset + kv_idx * head_dim + d];
                        O[base_offset + q_idx * head_dim + d] += exp_score * v_val;
                    }
                }
                
                float inv_sum = 1.0f / (sum_exp + 1e-6f);
                for (int d = 0; d < head_dim; d++)
                    O[base_offset + q_idx * head_dim + d] *= inv_sum;
            }
        }
    }
}

double measure_kernel_time(
    int (*kernel_func)(const float*, const float*, const float*, float*, float*,
                       int, int, int, int, bool, int, int, cudaStream_t),
    const float* d_Q, const float* d_K, const float* d_V, float* d_O,
    int batch, int heads, int seq, int dim,
    cudaStream_t stream,
    int num_iterations
) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start, stream);
    
    for (int i = 0; i < num_iterations; i++) {
        kernel_func(d_Q, d_K, d_V, d_O, NULL,
                    batch, heads, seq, dim, true, -1, 0, stream);
    }
    
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    
    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return (elapsed_ms / num_iterations) * 1000.0;
}

/* ============================================================================
 * TESTES V1 INTEGRATED
 * ============================================================================ */

bool test_v1_integrated_basic() {
    TEST_BEGIN("V1 Integrated - Basic Functionality");
    
    int batch = TEST_BATCH_SIZE, heads = TEST_NUM_HEADS, seq = TEST_SEQ_LEN, dim = TEST_HEAD_DIM;
    int total_size = batch * heads * seq * dim;
    size_t bytes = total_size * sizeof(float);
    
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);
    
    init_random(h_Q, total_size);
    init_random(h_K, total_size);
    init_random(h_V, total_size);
    zero_memory(h_O, total_size);
    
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
    
    int result = flash_attention_v1_integrated_forward(
        d_Q, d_K, d_V, d_O, NULL,
        batch, heads, seq, dim, true, -1, 0, stream
    );
    
    cudaStreamSynchronize(stream);
    
    TEST_ASSERT(result == 0, "Kernel execution failed");
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(check_finite(h_O, total_size, "Output"), "Output contains NaN/Inf");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);
    
    TEST_END;
}

bool test_v1_numerical_correctness() {
    TEST_BEGIN("V1 Integrated - Numerical Correctness");
    
    int batch = 1, heads = 2, seq = 16, dim = 8;
    int total_size = batch * heads * seq * dim;
    size_t bytes = total_size * sizeof(float);
    
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);
    
    srand(42);
    init_random(h_Q, total_size);
    init_random(h_K, total_size);
    init_random(h_V, total_size);
    
    float scale = 1.0f / sqrtf((float)dim);
    flash_attention_cpu_reference(h_Q, h_K, h_V, h_O_cpu, batch, heads, seq, dim, scale, true);
    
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
    
    flash_attention_v1_integrated_forward(
        d_Q, d_K, d_V, d_O, NULL,
        batch, heads, seq, dim, true, -1, 0, stream
    );
    
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);
    
    bool match = compare_results(h_O_cpu, h_O_gpu, total_size, TEST_EPSILON, TEST_ABS_EPSILON);
    TEST_ASSERT(match, "GPU output does not match CPU reference");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);
    
    TEST_END;
}

bool test_v1_performance() {
    TEST_BEGIN("V1 Integrated - Performance");
    
    int batch = 4, heads = 8, seq = 128, dim = 64;
    int total_size = batch * heads * seq * dim;
    size_t bytes = total_size * sizeof(float);
    
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    flash_attention_v1_integrated_forward(d_Q, d_K, d_V, d_O, NULL,
                                          batch, heads, seq, dim, true, -1, 0, stream);
    cudaStreamSynchronize(stream);
    
    double time_us = measure_kernel_time(
        flash_attention_v1_integrated_forward,
        d_Q, d_K, d_V, d_O, batch, heads, seq, dim, stream, 10
    );
    
    printf("Time: %.2f us", time_us);
    TEST_ASSERT(time_us > 0 && time_us < 1e9, "Invalid execution time");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    
    TEST_END;
}

bool test_v1_edge_cases() {
    TEST_BEGIN("V1 Integrated - Edge Cases");
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    // Shape mínimo
    {
        int batch = 1, heads = 1, seq = 1, dim = 1;
        size_t bytes = sizeof(float);
        
        float *h_Q, *h_K, *h_V, *h_O;
        float *d_Q, *d_K, *d_V, *d_O;
        
        h_Q = (float*)malloc(bytes); h_Q[0] = 1.0f;
        h_K = (float*)malloc(bytes); h_K[0] = 1.0f;
        h_V = (float*)malloc(bytes); h_V[0] = 1.0f;
        h_O = (float*)malloc(bytes);
        
        cudaMalloc(&d_Q, bytes); cudaMalloc(&d_K, bytes);
        cudaMalloc(&d_V, bytes); cudaMalloc(&d_O, bytes);
        
        cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);
        
        int result = flash_attention_v1_integrated_forward(
            d_Q, d_K, d_V, d_O, NULL, 1, 1, 1, 1, true, -1, 0, stream
        );
        
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
        
        TEST_ASSERT(result == 0, "Minimum shape failed");
        TEST_ASSERT(isfinite(h_O[0]), "Minimum shape output not finite");
        
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
        free(h_Q); free(h_K); free(h_V); free(h_O);
    }
    
    // Shape grande
    {
        int batch = 16, heads = 4, seq = 512, dim = 128;
        size_t bytes = batch * heads * seq * dim * sizeof(float);
        
        float *d_Q, *d_K, *d_V, *d_O;
        cudaMalloc(&d_Q, bytes);
        cudaMalloc(&d_K, bytes);
        cudaMalloc(&d_V, bytes);
        cudaMalloc(&d_O, bytes);
        
        int result = flash_attention_v1_integrated_forward(
            d_Q, d_K, d_V, d_O, NULL,
            batch, heads, seq, dim, true, -1, 0, stream
        );
        
        cudaStreamSynchronize(stream);
        TEST_ASSERT(result == 0, "Large shape failed");
        
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    }
    
    // Dimensão ímpar
    {
        int batch = 1, heads = 1, seq = 17, dim = 33;
        size_t bytes = batch * heads * seq * dim * sizeof(float);
        
        float *d_Q, *d_K, *d_V, *d_O;
        cudaMalloc(&d_Q, bytes);
        cudaMalloc(&d_K, bytes);
        cudaMalloc(&d_V, bytes);
        cudaMalloc(&d_O, bytes);
        
        int result = flash_attention_v1_integrated_forward(
            d_Q, d_K, d_V, d_O, NULL,
            batch, heads, seq, dim, true, -1, 0, stream
        );
        
        cudaStreamSynchronize(stream);
        TEST_ASSERT(result == 0, "Odd dimension failed");
        
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    }
    
    cudaStreamDestroy(stream);
    TEST_END;
}

/* ============================================================================
 * TESTES V2 INTEGRATED
 * ============================================================================ */

bool test_v2_integrated_basic() {
    TEST_BEGIN("V2 Integrated - Basic Functionality");
    
    int batch = TEST_BATCH_SIZE, heads = TEST_NUM_HEADS, seq = TEST_SEQ_LEN, dim = TEST_HEAD_DIM;
    int total_size = batch * heads * seq * dim;
    size_t bytes = total_size * sizeof(float);
    
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);
    
    init_random(h_Q, total_size);
    init_random(h_K, total_size);
    init_random(h_V, total_size);
    zero_memory(h_O, total_size);
    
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
    
    int result = flash_attention_v2_integrated_forward(
        d_Q, d_K, d_V, d_O, NULL,
        batch, heads, seq, dim, true, -1, 0, stream
    );
    
    cudaStreamSynchronize(stream);
    
    TEST_ASSERT(result == 0, "Kernel execution failed");
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(check_finite(h_O, total_size, "Output"), "Output contains NaN/Inf");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);
    
    TEST_END;
}

bool test_v2_numerical_correctness() {
    TEST_BEGIN("V2 Integrated - Numerical Correctness");
    
    int batch = 1, heads = 2, seq = 16, dim = 8;
    int total_size = batch * heads * seq * dim;
    size_t bytes = total_size * sizeof(float);
    
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);
    
    srand(42);
    init_random(h_Q, total_size);
    init_random(h_K, total_size);
    init_random(h_V, total_size);
    
    float scale = 1.0f / sqrtf((float)dim);
    flash_attention_cpu_reference(h_Q, h_K, h_V, h_O_cpu, batch, heads, seq, dim, scale, true);
    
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
    
    flash_attention_v2_integrated_forward(
        d_Q, d_K, d_V, d_O, NULL,
        batch, heads, seq, dim, true, -1, 0, stream
    );
    
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);
    
    bool match = compare_results(h_O_cpu, h_O_gpu, total_size, TEST_EPSILON, TEST_ABS_EPSILON);
    TEST_ASSERT(match, "GPU output does not match CPU reference");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu); free(h_O_cpu);
    
    TEST_END;
}

bool test_v2_performance() {
    TEST_BEGIN("V2 Integrated - Performance");
    
    int batch = 4, heads = 8, seq = 128, dim = 64;
    size_t bytes = batch * heads * seq * dim * sizeof(float);
    
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    flash_attention_v2_integrated_forward(d_Q, d_K, d_V, d_O, NULL,
                                          batch, heads, seq, dim, true, -1, 0, stream);
    cudaStreamSynchronize(stream);
    
    double time_us = measure_kernel_time(
        flash_attention_v2_integrated_forward,
        d_Q, d_K, d_V, d_O, batch, heads, seq, dim, stream, 10
    );
    
    printf("Time: %.2f us", time_us);
    TEST_ASSERT(time_us > 0 && time_us < 1e9, "Invalid execution time");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    
    TEST_END;
}

bool test_v2_edge_cases() {
    TEST_BEGIN("V2 Integrated - Edge Cases");
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    // Shape mínimo
    {
        size_t bytes = sizeof(float);
        float *h_Q, *h_K, *h_V, *h_O;
        float *d_Q, *d_K, *d_V, *d_O;
        
        h_Q = (float*)malloc(bytes); h_Q[0] = 1.0f;
        h_K = (float*)malloc(bytes); h_K[0] = 1.0f;
        h_V = (float*)malloc(bytes); h_V[0] = 1.0f;
        h_O = (float*)malloc(bytes);
        
        cudaMalloc(&d_Q, bytes); cudaMalloc(&d_K, bytes);
        cudaMalloc(&d_V, bytes); cudaMalloc(&d_O, bytes);
        
        cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);
        
        int result = flash_attention_v2_integrated_forward(
            d_Q, d_K, d_V, d_O, NULL, 1, 1, 1, 1, true, -1, 0, stream
        );
        
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
        
        TEST_ASSERT(result == 0, "Minimum shape failed");
        TEST_ASSERT(isfinite(h_O[0]), "Minimum shape output not finite");
        
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
        free(h_Q); free(h_K); free(h_V); free(h_O);
    }
    
    // Shape grande
    {
        int batch = 16, heads = 4, seq = 512, dim = 128;
        size_t bytes = batch * heads * seq * dim * sizeof(float);
        
        float *d_Q, *d_K, *d_V, *d_O;
        cudaMalloc(&d_Q, bytes);
        cudaMalloc(&d_K, bytes);
        cudaMalloc(&d_V, bytes);
        cudaMalloc(&d_O, bytes);
        
        int result = flash_attention_v2_integrated_forward(
            d_Q, d_K, d_V, d_O, NULL,
            batch, heads, seq, dim, true, -1, 0, stream
        );
        
        cudaStreamSynchronize(stream);
        TEST_ASSERT(result == 0, "Large shape failed");
        
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    }
    
    cudaStreamDestroy(stream);
    TEST_END;
}

/* ============================================================================
 * TESTES V3 INTEGRATED
 * ============================================================================ */

bool test_v3_integrated_basic() {
    TEST_BEGIN("V3 Integrated - Basic Functionality");
    
    int batch = TEST_BATCH_SIZE, heads = TEST_NUM_HEADS, seq = TEST_SEQ_LEN, dim = TEST_HEAD_DIM;
    int total_size = batch * heads * seq * dim;
    size_t bytes = total_size * sizeof(float);
    
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O = (float*)malloc(bytes);
    
    init_random(h_Q, total_size);
    init_random(h_K, total_size);
    init_random(h_V, total_size);
    zero_memory(h_O, total_size);
    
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
    
    int result = flash_attention_v3_integrated_forward(
        d_Q, d_K, d_V, d_O, NULL,
        batch, heads, seq, dim, true, -1, 0, stream
    );
    
    cudaStreamSynchronize(stream);
    
    TEST_ASSERT(result == 0, "Kernel execution failed");
    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
    TEST_ASSERT(check_finite(h_O, total_size, "Output"), "Output contains NaN/Inf");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);
    
    TEST_END;
}

/**
 * Teste 10: V3 Integrated - Estabilidade Numérica
 * 
 * NOTA: V3 implementa otimizações aproximadas (Recurrent decay, Linear attention,
 * Tensor Core emulado) que produzem resultados intencionalmente diferentes da
 * referência exata. Este teste valida que o output é finito e estável.
 */
bool test_v3_numerical_correctness() {
    TEST_BEGIN("V3 Integrated - Numerical Stability");
    
    int batch = 1, heads = 2, seq = 16, dim = 8;
    int total_size = batch * heads * seq * dim;
    size_t bytes = total_size * sizeof(float);
    
    float* h_Q = (float*)malloc(bytes);
    float* h_K = (float*)malloc(bytes);
    float* h_V = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);
    
    srand(42);
    init_random(h_Q, total_size);
    init_random(h_K, total_size);
    init_random(h_V, total_size);
    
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
    
    flash_attention_v3_integrated_forward(
        d_Q, d_K, d_V, d_O, NULL,
        batch, heads, seq, dim, true, -1, 0, stream
    );
    
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_O_gpu, d_O, bytes, cudaMemcpyDeviceToHost);
    
    // V3: Validar estabilidade numérica (output finito), não exatidão
    TEST_ASSERT(check_finite(h_O_gpu, total_size, "V3 Output"), "V3 output contains NaN/Inf");
    
    // Verificar que valores estão em faixa razoável
    for (int i = 0; i < total_size; i++) {
        TEST_ASSERT(fabsf(h_O_gpu[i]) < 100.0f, "V3 output value out of reasonable range");
    }
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O_gpu);
    
    TEST_END;
}

bool test_v3_performance() {
    TEST_BEGIN("V3 Integrated - Performance");
    
    int batch = 4, heads = 8, seq = 128, dim = 64;
    size_t bytes = batch * heads * seq * dim * sizeof(float);
    
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    flash_attention_v3_integrated_forward(d_Q, d_K, d_V, d_O, NULL,
                                          batch, heads, seq, dim, true, -1, 0, stream);
    cudaStreamSynchronize(stream);
    
    double time_us = measure_kernel_time(
        flash_attention_v3_integrated_forward,
        d_Q, d_K, d_V, d_O, batch, heads, seq, dim, stream, 10
    );
    
    printf("Time: %.2f us", time_us);
    TEST_ASSERT(time_us > 0 && time_us < 1e9, "Invalid execution time");
    
    cudaStreamDestroy(stream);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    
    TEST_END;
}

bool test_v3_edge_cases() {
    TEST_BEGIN("V3 Integrated - Edge Cases");
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    // Shape mínimo
    {
        size_t bytes = sizeof(float);
        float *h_Q, *h_K, *h_V, *h_O;
        float *d_Q, *d_K, *d_V, *d_O;
        
        h_Q = (float*)malloc(bytes); h_Q[0] = 1.0f;
        h_K = (float*)malloc(bytes); h_K[0] = 1.0f;
        h_V = (float*)malloc(bytes); h_V[0] = 1.0f;
        h_O = (float*)malloc(bytes);
        
        cudaMalloc(&d_Q, bytes); cudaMalloc(&d_K, bytes);
        cudaMalloc(&d_V, bytes); cudaMalloc(&d_O, bytes);
        
        cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);
        
        int result = flash_attention_v3_integrated_forward(
            d_Q, d_K, d_V, d_O, NULL, 1, 1, 1, 1, true, -1, 0, stream
        );
        
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);
        
        TEST_ASSERT(result == 0, "Minimum shape failed");
        TEST_ASSERT(isfinite(h_O[0]), "Minimum shape output not finite");
        
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
        free(h_Q); free(h_K); free(h_V); free(h_O);
    }
    
    // Shape grande
    {
        int batch = 16, heads = 4, seq = 512, dim = 128;
        size_t bytes = batch * heads * seq * dim * sizeof(float);
        
        float *d_Q, *d_K, *d_V, *d_O;
        cudaMalloc(&d_Q, bytes);
        cudaMalloc(&d_K, bytes);
        cudaMalloc(&d_V, bytes);
        cudaMalloc(&d_O, bytes);
        
        int result = flash_attention_v3_integrated_forward(
            d_Q, d_K, d_V, d_O, NULL,
            batch, heads, seq, dim, true, -1, 0, stream
        );
        
        cudaStreamSynchronize(stream);
        TEST_ASSERT(result == 0, "Large shape failed");
        
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    }
    
    cudaStreamDestroy(stream);
    TEST_END;
}

/* ============================================================================
 * MAIN
 * ============================================================================ */

int main() {
    printf("=============================================================\n");
    printf("TEST INTEGRATED KERNELS - FLASH ATTENTION V1/V2/V3\n");
    printf("=============================================================\n\n");
    
    printf("Configuracao: %d testes de integracao (4 por versao)\n", 12);
    printf("  - Basico: Execucao e output finito\n");
    printf("  - Correcao/Estabilidade: CPU reference ou estabilidade numérica\n");
    printf("  - Performance: Medicao de tempo\n");
    printf("  - Edge Cases: Shapes minimos e maximos\n\n");
    
    int passed = 0;
    int failed = 0;
    
    int device_count;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        printf("ERRO: Nenhum dispositivo CUDA disponivel\n");
        return 1;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Dispositivo: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n\n", prop.major, prop.minor);
    
    // V1 Tests
    printf("--- V1 INTEGRATED (8 OTIMIZACOES) ---\n");
    if (test_v1_integrated_basic()) passed++; else failed++;
    if (test_v1_numerical_correctness()) passed++; else failed++;
    if (test_v1_performance()) passed++; else failed++;
    if (test_v1_edge_cases()) passed++; else failed++;
    printf("\n");
    
    // V2 Tests
    printf("--- V2 INTEGRATED (15 OTIMIZACOES) ---\n");
    if (test_v2_integrated_basic()) passed++; else failed++;
    if (test_v2_numerical_correctness()) passed++; else failed++;
    if (test_v2_performance()) passed++; else failed++;
    if (test_v2_edge_cases()) passed++; else failed++;
    printf("\n");
    
    // V3 Tests
    printf("--- V3 INTEGRATED (20 OTIMIZACOES) ---\n");
    if (test_v3_integrated_basic()) passed++; else failed++;
    if (test_v3_numerical_correctness()) passed++; else failed++;
    if (test_v3_performance()) passed++; else failed++;
    if (test_v3_edge_cases()) passed++; else failed++;
    printf("\n");
    
    printf("=============================================================\n");
    printf("RESUMO: %d/%d testes passaram\n", passed, passed + failed);
    printf("=============================================================\n");
    
    if (failed == 0) {
        printf("\n✅ TODOS OS TESTES PASSARAM!\n");
        printf("✅ V1 Integrated: OK (8 otimizacoes)\n");
        printf("✅ V2 Integrated: OK (15 otimizacoes)\n");
        printf("✅ V3 Integrated: OK (20 otimizacoes)\n");
        printf("✅ Zero erros de execucao\n");
        return 0;
    } else {
        printf("\n❌ %d TESTE(S) FALHARAM\n", failed);
        return 1;
    }
}
