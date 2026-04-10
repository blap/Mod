/**
 * Benchmark: Naive vs AVX2 vs AVX-512 vs OpenMP GEMM
 *
 * Tests various matrix sizes representative of GLM-OCR workloads:
 *   - Small: 64x64x64 (attention head projections)
 *   - Medium: 1536x1536x1536 (text decoder linear layers)
 *   - Large: 4096x1024x1024 (vision MLP)
 *   - XLarge: 59392x1536x1 (embedding lookup — tall matrix)
 *
 * Usage:
 *   test_matmul_benchmark.exe
 *
 * Output:
 *   Timing comparison with speedup ratios.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../core/bfloat16.h"
#include "../math/matmul.h"
#include "../math/cpu_features.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/time.h>
#endif

/* High-resolution timer */
static double now_seconds(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
#endif
}

/* Allocate aligned bf16 array */
static bf16* alloc_bf16(size_t count) {
    return (bf16*)calloc(count, sizeof(bf16));
}

/* Fill with random bf16 values */
static void fill_random(bf16* data, size_t count) {
    for (size_t i = 0; i < count; i++) {
        float f = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;  /* [-1, 1] */
        data[i] = bf16_from_fp32(f);
    }
}

/* Verify two results are close */
static int verify_close(const bf16* ref, const bf16* opt, size_t count, float tol) {
    float max_diff = 0.0f;
    for (size_t i = 0; i < count; i++) {
        float a = bf16_to_fp32(ref[i]);
        float b = bf16_to_fp32(opt[i]);
        float diff = fabsf(a - b);
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff < tol;
}

/* Benchmark a single matmul implementation */
static double benchmark_matmul(
    void (*fn)(bf16*, const bf16*, const bf16*, int, int, int),
    bf16* C, const bf16* A, const bf16* B,
    int M, int N, int K, int iterations) {

    double t0 = now_seconds();
    for (int iter = 0; iter < iterations; iter++) {
        fn(C, A, B, M, N, K);
    }
    double elapsed = now_seconds() - t0;
    return elapsed / iterations;  /* Average per iteration */
}

/* Run benchmark for one matrix size */
static void benchmark_size(int M, int N, int K, int iterations) {
    printf("\nMatrix size: M=%d, N=%d, K=%d (%.1f MOPS)\n",
           M, N, K, (double)M * N * K / 1e6);

    size_t size_A = (size_t)M * K;
    size_t size_B = (size_t)K * N;
    size_t size_C = (size_t)M * N;

    bf16* A = alloc_bf16(size_A);
    bf16* B = alloc_bf16(size_B);
    bf16* C_ref = alloc_bf16(size_C);
    bf16* C_opt = alloc_bf16(size_C);

    fill_random(A, size_A);
    fill_random(B, size_B);

    /* Reference: naive */
    printf("  Naive:    ");
    double t_naive = benchmark_matmul(matmul_nn_naive, C_ref, A, B, M, N, K, iterations);
    printf("%.2f ms\n", t_naive * 1000.0);

    /* AVX2 */
    if (cpu_has_avx2() && cpu_has_fma()) {
        printf("  AVX2:     ");
        double t_avx2 = benchmark_matmul(matmul_nn_avx2, C_opt, A, B, M, N, K, iterations);
        printf("%.2f ms (%.1fx speedup)", t_avx2 * 1000.0, t_naive / t_avx2);

        /* Verify correctness */
        int ok = verify_close(C_ref, C_opt, size_C, 0.1f);
        printf(" [%s]\n", ok ? "PASS" : "FAIL");
    } else {
        printf("  AVX2:     (not available on this CPU)\n");
    }

    /* AVX-512 */
    if (cpu_has_avx512f() && cpu_has_fma()) {
        printf("  AVX-512:  ");
        double t_avx512 = benchmark_matmul(matmul_nn_avx512, C_opt, A, B, M, N, K, iterations);
        printf("%.2f ms (%.1fx speedup)", t_avx512 * 1000.0, t_naive / t_avx512);

        int ok = verify_close(C_ref, C_opt, size_C, 0.1f);
        printf(" [%s]\n", ok ? "PASS" : "FAIL");
    } else {
        printf("  AVX-512:  (not available on this CPU)\n");
    }

    /* OpenMP */
    printf("  OpenMP:   ");
    double t_omp = benchmark_matmul(matmul_nn_omp, C_opt, A, B, M, N, K, iterations);
    printf("%.2f ms (%.1fx speedup)", t_omp * 1000.0, t_naive / t_omp);

    int ok = verify_close(C_ref, C_opt, size_C, 0.1f);
    printf(" [%s]\n", ok ? "PASS" : "FAIL");

    /* Auto-dispatch */
    printf("  Auto:     ");
    double t_auto = benchmark_matmul(matmul_nn, C_opt, A, B, M, N, K, iterations);
    printf("%.2f ms\n", t_auto * 1000.0);

    free(A);
    free(B);
    free(C_ref);
    free(C_opt);
}

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR GEMM Benchmark\n");
    printf("========================================\n");
    printf("  CPU Features: %s\n", cpu_features_string());
    printf("========================================\n");

    /* GLM-OCR representative sizes */

    /* Vision attention: qkv weight matmul (1024 -> 3072) */
    /* Typical seq_len=576, K=1024, N=3072 */
    benchmark_size(576, 3072, 1024, 3);

    /* Vision MLP: gate_proj (1024 -> 4096) */
    benchmark_size(576, 4096, 1024, 3);

    /* Text decoder attention: q_proj (1536 -> 2048) */
    /* Typical seq_len=512 */
    benchmark_size(512, 2048, 1536, 5);

    /* Text decoder MLP: gate_up_proj (1536 -> 9216) */
    benchmark_size(512, 9216, 1536, 3);

    /* Text decoder down_proj (4608 -> 1536) */
    benchmark_size(512, 1536, 4608, 3);

    /* LM head: hidden -> vocab (1536 -> 59392) — tall matrix */
    benchmark_size(1, 59392, 1536, 10);

    /* Square matrices for reference */
    benchmark_size(1024, 1024, 1024, 5);
    benchmark_size(1536, 1536, 1536, 3);

    printf("\n========================================\n");
    printf("  Benchmark Complete\n");
    printf("========================================\n");

    return 0;
}
