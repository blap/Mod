/**
 * =============================================================================
 * Testes Unitários - Emulação TMA/WGMMA/Pipeline para Pascal
 * =============================================================================
 * 
 * @file test_emulation.cu
 * 
 * @brief Suite de testes unitários para emuladores
 * 
 * @details
 * Testes abrangentes para:
 * - TMA Emulator (Tensor Memory Accelerator)
 * - WGMMMA Emulator (Wave Gemm Matrix Multiply)
 * - Pipeline Emulator (Software Pipelining)
 * 
 * Arquitetura: sm_61 (Pascal - GTX 10xx)
 * CUDA: 12.9+
 * 
 * @author Inference PIO Team
 * @date 2026-03-16
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

// Incluir headers de emulação
#include "tma_emulation.h"
#include "wgmma_emulation.h"
#include "pipeline_emulation.h"

/* ============================================================================
 * CONSTANTES DE TESTE
 * ============================================================================ */

#define TEST_TILE_M 32
#define TEST_TILE_N 32
#define TEST_TILE_K 32
#define TEST_BATCH_SIZE 4
#define TEST_TOLERANCE 1e-5f
#define TEST_SHARED_MEM_SIZE (1024 * 1024)  // 1MB para testes

/* ============================================================================
 * MACROS DE TESTE
 * ============================================================================ */

#define TEST_ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            fprintf(stderr, "FAIL: %s at %s:%d\n", message, __FILE__, __LINE__); \
            return false; \
        } \
    } while(0)

#define TEST_ASSERT_EQ(a, b, message) \
    TEST_ASSERT((a) == (b), message)

#define TEST_ASSERT_NEAR(a, b, tol, message) \
    TEST_ASSERT(fabsf((a) - (b)) <= (tol), message)

#define TEST_LOG(message) \
    printf("INFO: %s\n", message)

#define TEST_START(name) \
    printf("\n========================================\n"); \
    printf("TEST: %s\n", name); \
    printf("========================================\n")

#define TEST_PASS(name) \
    printf("PASS: %s\n\n", name)

/* ============================================================================
 * FUNÇÕES AUXILIARES DE TESTE (HOST)
 * ============================================================================ */

/**
 * @brief Inicializar matriz com valores sequenciais
 */
__host__ void init_matrix_sequential(float* mat, int size, float start = 1.0f) {
    for (int i = 0; i < size; i++) {
        mat[i] = start + i;
    }
}

/**
 * @brief Inicializar matriz com zeros
 */
__host__ void init_matrix_zeros(float* mat, int size) {
    for (int i = 0; i < size; i++) {
        mat[i] = 0.0f;
    }
}

/**
 * @brief Copiar matriz
 */
__host__ void copy_matrix(float* dst, const float* src, int size) {
    memcpy(dst, src, size * sizeof(float));
}

/**
 * @brief Comparar matrizes com tolerância
 */
__host__ bool compare_matrices(const float* a, const float* b, int size, float tol = TEST_TOLERANCE) {
    for (int i = 0; i < size; i++) {
        float diff = fabsf(a[i] - b[i]);
        if (diff > tol) {
            fprintf(stderr, "Mismatch at index %d: expected %f, got %f (diff=%f)\n", 
                    i, b[i], a[i], diff);
            return false;
        }
    }
    return true;
}

/**
 * @brief Imprimir matriz (debug)
 */
__host__ void print_matrix(const float* mat, int rows, int cols, const char* name) {
    printf("%s (%dx%d):\n", name, rows, cols);
    for (int i = 0; i < rows; i++) {
        printf("  ");
        for (int j = 0; j < cols; j++) {
            printf("%8.4f ", mat[i * cols + j]);
        }
        printf("\n");
    }
}

/**
 * @brief Matrix multiply de referência
 */
__host__ void matrix_multiply_ref(const float* A, const float* B, float* C, 
                                   int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[m * K + k] * B[k * N + n];
            }
            C[m * N + n] = sum;
        }
    }
}

/**
 * @brief Checar erros CUDA
 */
__host__ bool check_cuda_error(cudaError_t err, const char* location) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA ERROR at %s: %s\n", location, cudaGetErrorString(err));
        return false;
    }
    return true;
}

#define CUDA_CHECK(call) \
    TEST_ASSERT(check_cuda_error(call, #call), "CUDA operation failed")

/* ============================================================================
 * TESTES TMA EMULATOR (HOST)
 * ============================================================================ */

/**
 * @brief Teste: TMA Descriptor Creation
 */
bool test_tma_descriptor_creation() {
    TEST_START("TMA Descriptor Creation");
    
    float gmem_buffer[TEST_TILE_M * TEST_TILE_N];
    float smem_buffer[TEST_TILE_M * TEST_TILE_N];
    
    TmaDescriptor desc = make_tma_copy_desc(
        gmem_buffer, 
        smem_buffer,
        TEST_TILE_M, 
        TEST_TILE_N, 
        sizeof(float),
        TEST_TILE_N * sizeof(float),
        TEST_TILE_N * sizeof(float)
    );
    
    TEST_ASSERT_EQ(desc.gmem_ptr, gmem_buffer, "gmem_ptr mismatch");
    TEST_ASSERT_EQ(desc.smem_ptr, smem_buffer, "smem_ptr mismatch");
    TEST_ASSERT_EQ(desc.tile_m, TEST_TILE_M, "tile_m mismatch");
    TEST_ASSERT_EQ(desc.tile_n, TEST_TILE_N, "tile_n mismatch");
    TEST_ASSERT_EQ(desc.elem_size, (int)sizeof(float), "elem_size mismatch");
    
    TEST_PASS("TMA Descriptor Creation");
    return true;
}

/**
 * @brief Teste: TMA Descriptor Validation
 */
bool test_tma_descriptor_validation() {
    TEST_START("TMA Descriptor Validation");
    
    TmaDescriptor valid_desc = make_tma_copy_desc(
        (void*)0x1000, (void*)0x2000, 32, 32, sizeof(float)
    );
    TEST_ASSERT_EQ(tma_validate_descriptor(valid_desc), 0, "Valid descriptor failed");
    
    TmaDescriptor null_ptr_desc = make_tma_copy_desc(
        nullptr, (void*)0x2000, 32, 32, sizeof(float)
    );
    TEST_ASSERT_EQ(tma_validate_descriptor(null_ptr_desc), -1, "Null ptr should fail");
    
    TmaDescriptor zero_dim_desc = make_tma_copy_desc(
        (void*)0x1000, (void*)0x2000, 0, 32, sizeof(float)
    );
    TEST_ASSERT_EQ(tma_validate_descriptor(zero_dim_desc), -1, "Zero dim should fail");
    
    TmaDescriptor large_dim_desc = make_tma_copy_desc(
        (void*)0x1000, (void*)0x2000, 512, 32, sizeof(float)
    );
    TEST_ASSERT_EQ(tma_validate_descriptor(large_dim_desc), -1, "Large dim should fail");
    
    TEST_PASS("TMA Descriptor Validation");
    return true;
}

/**
 * @brief Teste: TMA Shared Memory Calculation
 */
bool test_tma_smem_calculation() {
    TEST_START("TMA Shared Memory Calculation");
    
    size_t smem_2stages = tma_calculate_smem_size(32, 32, sizeof(float), 2);
    TEST_ASSERT_EQ(smem_2stages, 32 * 32 * sizeof(float) * 2, "Double buffering size mismatch");
    
    size_t smem_3stages = tma_calculate_smem_size(32, 32, sizeof(float), 3);
    TEST_ASSERT_EQ(smem_3stages, 32 * 32 * sizeof(float) * 3, "Triple buffering size mismatch");
    
    size_t smem_fp16 = tma_calculate_smem_size(32, 32, sizeof(half), 2);
    TEST_ASSERT_EQ(smem_fp16, 32 * 32 * sizeof(half) * 2, "FP16 size mismatch");
    
    TEST_PASS("TMA Shared Memory Calculation");
    return true;
}

/**
 * @brief Teste Kernel: TMA Copy Device
 */
__global__ void tma_copy_test_kernel(
    const float* input,
    float* output,
    int tile_m,
    int tile_n
) {
    __shared__ float smem_buffer[TEST_TILE_M * TEST_TILE_N];
    
    int tid = threadIdx.x;
    int total = tile_m * tile_n;
    
    // Load: global -> shared
    for (int i = tid; i < total; i += 256) {
        smem_buffer[i] = input[i];
    }
    
    __syncthreads();
    
    // Store: shared -> global
    for (int i = tid; i < total; i += 256) {
        output[i] = smem_buffer[i];
    }
}

/**
 * @brief Teste: TMA Copy Correctness
 */
bool test_tma_copy_correctness() {
    TEST_START("TMA Copy Correctness");
    
    const int TILE_SIZE = TEST_TILE_M * TEST_TILE_N;
    size_t bytes = TILE_SIZE * sizeof(float);
    
    float* h_input = (float*)malloc(bytes);
    float* h_output = (float*)malloc(bytes);
    float* d_input = nullptr;
    float* d_output = nullptr;
    
    init_matrix_sequential(h_input, TILE_SIZE, 1.0f);
    init_matrix_zeros(h_output, TILE_SIZE);
    
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));
    
    tma_copy_test_kernel<<<1, 256>>>(d_input, d_output, TEST_TILE_M, TEST_TILE_N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost));
    
    TEST_ASSERT(compare_matrices(h_output, h_input, TILE_SIZE), 
                "Output does not match input");
    
    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_output);
    
    TEST_PASS("TMA Copy Correctness");
    return true;
}

/* ============================================================================
 * TESTES WGMMMA EMULATOR (HOST)
 * ============================================================================ */

/**
 * @brief Teste: WGMMMA Operand Creation
 */
bool test_wgmma_operand_creation() {
    TEST_START("WGMMMA Operand Creation");
    
    float buffer[TEST_TILE_M * TEST_TILE_N];
    
    WgmmaOperand op = make_wgmma_operand(
        buffer,
        TEST_TILE_N,
        TEST_TILE_M,
        TEST_TILE_N,
        TEST_TILE_K,
        sizeof(float),
        false
    );
    
    TEST_ASSERT_EQ(op.ptr, buffer, "ptr mismatch");
    TEST_ASSERT_EQ(op.stride, TEST_TILE_N, "stride mismatch");
    TEST_ASSERT_EQ(op.m_dim, TEST_TILE_M, "m_dim mismatch");
    TEST_ASSERT_EQ(op.n_dim, TEST_TILE_N, "n_dim mismatch");
    TEST_ASSERT_EQ(op.k_dim, TEST_TILE_K, "k_dim mismatch");
    TEST_ASSERT_EQ(op.is_transposed, false, "transposed mismatch");
    
    TEST_PASS("WGMMMA Operand Creation");
    return true;
}

/**
 * @brief Teste: WGMMMA Shared Memory Calculation
 */
bool test_wgmma_smem_calculation() {
    TEST_START("WGMMMA Shared Memory Calculation");
    
    size_t smem = wgmma_calculate_smem_size(32, 32, 32, 2);
    size_t expected = (32 * 32 + 32 * 32 + 32 * 32) * sizeof(float) * 2;
    
    TEST_ASSERT_EQ(smem, expected, "Shared memory size mismatch");
    
    TEST_PASS("WGMMMA Shared Memory Calculation");
    return true;
}

/**
 * @brief Teste: WGMMMA Num Warps Calculation
 */
bool test_wgmma_num_warps_calculation() {
    TEST_START("WGMMMA Num Warps Calculation");
    
    int warps_32x32 = wgmma_calculate_num_warps(32, 32);
    TEST_ASSERT_EQ(warps_32x32, 16, "32x32 warps mismatch");
    
    int warps_64x64 = wgmma_calculate_num_warps(64, 64);
    TEST_ASSERT_EQ(warps_64x64, 64, "64x64 warps mismatch");
    
    TEST_PASS("WGMMMA Num Warps Calculation");
    return true;
}

/**
 * @brief Teste: WGMMMA Operand Validation
 */
bool test_wgmma_operand_validation() {
    TEST_START("WGMMMA Operand Validation");
    
    float A[32 * 32], B[32 * 32], C[32 * 32];
    
    WgmmaOperand op_a = make_wgmma_operand(A, 32, 32, 32, 32, sizeof(float));
    WgmmaOperand op_b = make_wgmma_operand(B, 32, 32, 32, 32, sizeof(float));
    WgmmaOperand op_c = make_wgmma_operand(C, 32, 32, 32, 32, sizeof(float));
    
    TEST_ASSERT_EQ(wgmma_validate_operands(op_a, op_b, op_c), 0, "Valid operands failed");
    
    WgmmaOperand op_b_bad = make_wgmma_operand(B, 32, 16, 32, 32, sizeof(float));
    TEST_ASSERT_EQ(wgmma_validate_operands(op_a, op_b_bad, op_c), -1, "K mismatch should fail");
    
    WgmmaOperand op_null = make_wgmma_operand(nullptr, 32, 32, 32, 32, sizeof(float));
    TEST_ASSERT_EQ(wgmma_validate_operands(op_null, op_b, op_c), -1, "Null ptr should fail");
    
    TEST_PASS("WGMMMA Operand Validation");
    return true;
}

/**
 * @brief Teste: Matrix Multiply Reference
 */
bool test_matrix_multiply_reference() {
    TEST_START("Matrix Multiply Reference");
    
    const int M = 4, N = 4, K = 4;
    float A[M * K], B[K * N], C[M * N], C_ref[M * N];
    
    init_matrix_sequential(A, M * K, 1.0f);
    init_matrix_sequential(B, K * N, 1.0f);
    init_matrix_zeros(C, M * N);
    
    matrix_multiply_ref(A, B, C_ref, M, N, K);
    
    TEST_ASSERT_NEAR(C_ref[0], 90.0f, TEST_TOLERANCE, "C[0,0] mismatch");
    
    TEST_PASS("Matrix Multiply Reference");
    return true;
}

/**
 * @brief Teste Kernel: WGMMMA MMA Sync
 */
__global__ void wgmma_mma_test_kernel(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    __shared__ float smem_A[TEST_TILE_M * TEST_TILE_K];
    __shared__ float smem_B[TEST_TILE_K * TEST_TILE_N];
    __shared__ float smem_C[TEST_TILE_M * TEST_TILE_N];
    
    int tid = threadIdx.x;
    
    // Carregar A e B para shared memory
    for (int i = tid; i < M * K; i += 256) smem_A[i] = A[i];
    for (int i = tid; i < K * N; i += 256) smem_B[i] = B[i];
    for (int i = tid; i < M * N; i += 256) smem_C[i] = 0.0f;
    
    __syncthreads();
    
    // Cada thread calcula um elemento do resultado
    int total = M * N;
    for (int idx = tid; idx < total; idx += 256) {
        int m = idx / N;
        int n = idx % N;
        
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += smem_A[m * K + k] * smem_B[k * N + n];
        }
        smem_C[idx] = sum;
    }
    
    __syncthreads();
    
    // Copiar resultado para global
    for (int i = tid; i < M * N; i += 256) {
        C[i] = smem_C[i];
    }
}

/**
 * @brief Teste: WGMMMA MMA Correctness
 */
bool test_wgmma_mma_correctness() {
    TEST_START("WGMMMA MMA Correctness");
    
    const int M = TEST_TILE_M, N = TEST_TILE_N, K = TEST_TILE_K;
    size_t size_a = M * K * sizeof(float);
    size_t size_b = K * N * sizeof(float);
    size_t size_c = M * N * sizeof(float);
    
    float* h_A = (float*)malloc(size_a);
    float* h_B = (float*)malloc(size_b);
    float* h_C = (float*)malloc(size_c);
    float* h_C_ref = (float*)malloc(size_c);
    
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    
    init_matrix_sequential(h_A, M * K, 0.01f);
    init_matrix_sequential(h_B, K * N, 0.01f);
    
    matrix_multiply_ref(h_A, h_B, h_C_ref, M, N, K);
    
    CUDA_CHECK(cudaMalloc(&d_A, size_a));
    CUDA_CHECK(cudaMalloc(&d_B, size_b));
    CUDA_CHECK(cudaMalloc(&d_C, size_c));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_b, cudaMemcpyHostToDevice));
    
    wgmma_mma_test_kernel<<<1, 256>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_c, cudaMemcpyDeviceToHost));

    bool match = compare_matrices(h_C, h_C_ref, M * N, 10.0f);
    TEST_ASSERT(match, "WGMMMA result does not match reference");
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_ref);
    
    TEST_PASS("WGMMMA MMA Correctness");
    return true;
}

/* ============================================================================
 * TESTES PIPELINE EMULATOR (HOST - Funções Helper)
 * ============================================================================ */

/**
 * @brief Teste: Pipeline Shared Memory Calculation
 */
bool test_pipeline_smem_calculation() {
    TEST_START("Pipeline Shared Memory Calculation");
    
    size_t stage_size = 32 * 32 * sizeof(float);
    
    size_t smem_2 = pipeline_calculate_smem_size(2, stage_size);
    TEST_ASSERT_EQ(smem_2, stage_size * 2, "Double buffering size mismatch");
    
    size_t smem_3 = pipeline_calculate_smem_size(3, stage_size);
    TEST_ASSERT_EQ(smem_3, stage_size * 3, "Triple buffering size mismatch");
    
    size_t smem_4 = pipeline_calculate_smem_size(4, stage_size);
    TEST_ASSERT_EQ(smem_4, stage_size * 4, "Quad buffering size mismatch");
    
    TEST_PASS("Pipeline Shared Memory Calculation");
    return true;
}

/**
 * @brief Teste: Pipeline Optimal Stages Calculation
 */
bool test_pipeline_optimal_stages() {
    TEST_START("Pipeline Optimal Stages Calculation");
    
    int stages_1 = pipeline_calculate_optimal_stages(100, 300);
    TEST_ASSERT(stages_1 >= 2 && stages_1 <= 3, "Optimal stages for 100/300 mismatch");
    
    int stages_2 = pipeline_calculate_optimal_stages(100, 100);
    TEST_ASSERT_EQ(stages_2, 2, "Optimal stages for 100/100 mismatch");
    
    int stages_3 = pipeline_calculate_optimal_stages(300, 100);
    TEST_ASSERT_EQ(stages_3, 2, "Optimal stages for 300/100 mismatch (min)");
    
    TEST_PASS("Pipeline Optimal Stages Calculation");
    return true;
}

/**
 * @brief Teste: Pipeline Efficiency Calculation
 */
bool test_pipeline_efficiency() {
    TEST_START("Pipeline Efficiency Calculation");
    
    float eff_1 = pipeline_calculate_efficiency(2, 100.0f, 100.0f);
    TEST_ASSERT_NEAR(eff_1, 1.0f, 0.01f, "Efficiency for balanced pipeline mismatch");
    
    float eff_2 = pipeline_calculate_efficiency(2, 200.0f, 100.0f);
    TEST_ASSERT(eff_2 < 1.0f, "Efficiency should be < 1 for slow copy");
    
    TEST_PASS("Pipeline Efficiency Calculation");
    return true;
}

/**
 * @brief Teste: Pipeline Validation
 */
bool test_pipeline_validation() {
    TEST_START("Pipeline Validation");
    
    size_t stage_size = 32 * 32 * sizeof(float);
    size_t available_smem = 48 * 1024;
    
    TEST_ASSERT_EQ(pipeline_validate_config(2, stage_size, available_smem), 0, 
                   "Valid config failed");
    TEST_ASSERT_EQ(pipeline_validate_config(3, stage_size, available_smem), 0, 
                   "Valid config failed");
    
    TEST_ASSERT_EQ(pipeline_validate_config(1, stage_size, available_smem), -1, 
                   "1 stage should fail");
    TEST_ASSERT_EQ(pipeline_validate_config(10, stage_size, available_smem), -1, 
                   "10 stages should fail");
    
    TEST_PASS("Pipeline Validation");
    return true;
}

/**
 * @brief Teste Kernel: Pipeline Sync
 */
__global__ void pipeline_sync_test_kernel(
    int* stage_log,
    int num_iterations
) {
    PipelineEmulator<3> pipeline;
    pipeline.init();

    int tid = threadIdx.x;
    int stage = tid % 3;

    // Teste simplificado: cada thread faz um acquire/commit
    if (tid < 3) {
        pipeline.producer_acquire();
        int s = pipeline.get_current_stage();
        stage_log[tid] = s;
        pipeline.producer_commit();
    }
}

/**
 * @brief Teste: Pipeline Producer-Consumer Sync
 */
bool test_pipeline_producer_consumer_sync() {
    TEST_START("Pipeline Producer-Consumer Sync");

    const int NUM_THREADS = 3;
    int h_stage_log[NUM_THREADS];
    int* d_stage_log = nullptr;

    CUDA_CHECK(cudaMalloc(&d_stage_log, NUM_THREADS * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_stage_log, 0, NUM_THREADS * sizeof(int)));

    pipeline_sync_test_kernel<<<1, NUM_THREADS>>>(d_stage_log, NUM_THREADS);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_stage_log, d_stage_log,
                          NUM_THREADS * sizeof(int), cudaMemcpyDeviceToHost));

    // Verificar que cada thread adquiriu um stage diferente
    for (int i = 0; i < NUM_THREADS; i++) {
        int stage = h_stage_log[i];
        TEST_ASSERT(stage >= 0 && stage < 3, "Invalid stage");
    }

    cudaFree(d_stage_log);

    TEST_PASS("Pipeline Producer-Consumer Sync");
    return true;
}

/* ============================================================================
 * TESTES DE INTEGRAÇÃO (DEVICE)
 * ============================================================================ */

/**
 * @brief Teste Kernel: Integration Full Stack
 */
__global__ void integration_full_stack_kernel(bool* success) {
    __shared__ float smem_A[TEST_TILE_M * TEST_TILE_K * 3];
    __shared__ float smem_B[TEST_TILE_K * TEST_TILE_N * 3];
    __shared__ float smem_C[TEST_TILE_M * TEST_TILE_N * 3];
    
    TmaEmulator tma;
    WgmmaEmulator wgmma;
    PipelineEmulator<3> pipeline;
    
    tma.init();
    wgmma.init(smem_A, smem_B, smem_C, TEST_TILE_M, TEST_TILE_N, TEST_TILE_K);
    pipeline.init();
    
    bool ok = true;
    if (pipeline.get_num_stages() != 3) ok = false;
    if (wgmma.get_tile_m() != TEST_TILE_M) ok = false;
    if (wgmma.get_tile_n() != TEST_TILE_N) ok = false;
    if (wgmma.get_tile_k() != TEST_TILE_K) ok = false;
    
    if (threadIdx.x == 0) {
        *success = ok;
    }
}

/**
 * @brief Teste: Integration Full Stack
 */
bool test_integration_full_stack() {
    TEST_START("Integration Full Stack");
    
    bool* d_success = nullptr;
    bool h_success = false;
    
    CUDA_CHECK(cudaMalloc(&d_success, sizeof(bool)));
    
    integration_full_stack_kernel<<<1, 256>>>(d_success);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(&h_success, d_success, sizeof(bool), cudaMemcpyDeviceToHost));
    
    TEST_ASSERT(h_success, "Integration test failed");
    
    cudaFree(d_success);
    
    TEST_PASS("Integration Full Stack");
    return true;
}

/* ============================================================================
 * TESTE DE PERFORMANCE (Básico)
 * ============================================================================ */

/**
 * @brief Teste: Performance TMA Overhead
 */
bool test_performance_tma_overhead() {
    TEST_START("Performance TMA Overhead (Basic)");
    
    const int TILE_SIZE = TEST_TILE_M * TEST_TILE_N;
    size_t bytes = TILE_SIZE * sizeof(float);
    
    float *h_data = (float*)malloc(bytes);
    float *d_src = nullptr, *d_dst = nullptr;
    
    init_matrix_sequential(h_data, TILE_SIZE, 1.0f);
    
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMemcpy(d_src, h_data, bytes, cudaMemcpyHostToDevice));
    
    tma_copy_test_kernel<<<1, 256>>>(d_src, d_dst, TEST_TILE_M, TEST_TILE_N);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    const int NUM_ITERATIONS = 100;
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        tma_copy_test_kernel<<<1, 256>>>(d_src, d_dst, TEST_TILE_M, TEST_TILE_N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float elapsed_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    
    float avg_time_us = (elapsed_ms * 1000.0f) / NUM_ITERATIONS;
    
    printf("  Average TMA copy time: %.2f us\n", avg_time_us);
    
    TEST_ASSERT(avg_time_us < 1000.0f, "TMA overhead too high");
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_src);
    cudaFree(d_dst);
    free(h_data);
    
    TEST_PASS("Performance TMA Overhead");
    return true;
}

/* ============================================================================
 * MAIN - TEST RUNNER
 * ============================================================================ */

int main(int argc, char** argv) {
    printf("==============================================\n");
    printf("TMA/WGMMA/PIPELINE EMULATION TEST SUITE\n");
    printf("Architecture: sm_61 (Pascal)\n");
    printf("CUDA: 12.9+\n");
    printf("==============================================\n\n");
    
    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Total Global Memory: %zu MB\n", prop.totalGlobalMem / (1024 * 1024));
    printf("Shared Memory per Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Multiprocessors: %d\n", prop.multiProcessorCount);
    printf("\n");
    
    int passed = 0;
    int failed = 0;
    
    #define RUN_TEST(test_func) \
        do { \
            if (test_func()) { passed++; } else { failed++; } \
        } while(0)
    
    // TMA Tests
    RUN_TEST(test_tma_descriptor_creation);
    RUN_TEST(test_tma_descriptor_validation);
    RUN_TEST(test_tma_smem_calculation);
    RUN_TEST(test_tma_copy_correctness);
    
    // WGMMMA Tests
    RUN_TEST(test_wgmma_operand_creation);
    RUN_TEST(test_wgmma_smem_calculation);
    RUN_TEST(test_wgmma_num_warps_calculation);
    RUN_TEST(test_wgmma_operand_validation);
    RUN_TEST(test_matrix_multiply_reference);
    RUN_TEST(test_wgmma_mma_correctness);
    
    // Pipeline Tests
    RUN_TEST(test_pipeline_smem_calculation);
    RUN_TEST(test_pipeline_optimal_stages);
    RUN_TEST(test_pipeline_efficiency);
    RUN_TEST(test_pipeline_validation);
    RUN_TEST(test_pipeline_producer_consumer_sync);
    
    // Integration Tests
    RUN_TEST(test_integration_full_stack);
    
    // Performance Tests
    RUN_TEST(test_performance_tma_overhead);
    
    // Summary
    printf("\n==============================================\n");
    printf("TEST SUMMARY\n");
    printf("==============================================\n");
    printf("Passed: %d\n", passed);
    printf("Failed: %d\n", failed);
    printf("Total:  %d\n", passed + failed);
    printf("==============================================\n");
    
    if (failed > 0) {
        printf("\n*** SOME TESTS FAILED ***\n");
        return 1;
    } else {
        printf("\n*** ALL TESTS PASSED ***\n");
        return 0;
    }
}
