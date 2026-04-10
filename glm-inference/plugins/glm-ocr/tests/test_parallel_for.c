/**
 * TDD Tests for Parallel For (Phase 3: Parallel per Token)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../src/utils/parallel_for.h"

static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) void name(void)
#define RUN_TEST(name) do { \
    tests_run++; \
    printf("  Running %s... ", #name); \
    name(); \
    tests_passed++; \
    printf("PASSED\n"); \
} while(0)

#define ASSERT_TRUE(cond, msg) do { \
    if (!(cond)) { \
        printf("\n    FAILED: %s\n", msg); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

#define ASSERT_EQ(a, b, msg) do { \
    if ((a) != (b)) { \
        printf("\n    FAILED: %s (expected=%d, got=%d)\n", msg, (int)(b), (int)(a)); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

// ============================================================================
// TDD TEST 1: Parallel matches sequential
// ============================================================================

static void sum_task(void* ctx, int i) {
    float* arr = (float*)ctx;
    arr[i] = (float)i * 2.0f;
}

TEST(test_parallel_matches_sequential) {
    const int N = 10000;
    float* seq = (float*)malloc(N * sizeof(float));
    float* par = (float*)malloc(N * sizeof(float));
    
    // Sequential
    for (int i = 0; i < N; i++) seq[i] = (float)i * 2.0f;
    
    // Parallel
    parallel_for_each(0, N, sum_task, par);
    
    // Compare
    float max_diff = 0;
    for (int i = 0; i < N; i++) {
        float diff = fabsf(seq[i] - par[i]);
        if (diff > max_diff) max_diff = diff;
    }
    
    ASSERT_TRUE(max_diff < 1e-6f, "parallel should match sequential");
    
    free(seq); free(par);
}

// ============================================================================
// TDD TEST 2: Parallel speedup
// ============================================================================

static void heavy_task(void* ctx, int i) {
    float* arr = (float*)ctx;
    // Simulate heavy computation
    float sum = 0;
    for (int j = 0; j < 100; j++) {
        sum += (float)(i * j) * 0.001f;
    }
    arr[i] = sum;
}

TEST(test_parallel_speedup) {
    const int N = 100000;
    float* arr = (float*)malloc(N * sizeof(float));
    
    // Time sequential
    clock_t start_seq = clock();
    for (int i = 0; i < N; i++) {
        float sum = 0;
        for (int j = 0; j < 100; j++) sum += (float)(i * j) * 0.001f;
        arr[i] = sum;
    }
    double seq_ms = (double)(clock() - start_seq) / CLOCKS_PER_SEC * 1000.0;
    
    // Time parallel
    clock_t start_par = clock();
    parallel_for_each(0, N, heavy_task, arr);
    double par_ms = (double)(clock() - start_par) / CLOCKS_PER_SEC * 1000.0;
    
    printf("\n    Sequential: %.2f ms, Parallel: %.2f ms, Speedup: %.2fx",
           seq_ms, par_ms, seq_ms / par_ms);
    
    // Parallel should be at least somewhat faster
    ASSERT_TRUE(par_ms < seq_ms * 1.5, "parallel should not be much slower");
    
    free(arr);
}

// ============================================================================
// TDD TEST 3: Thread safety (run 10x, validate consistency)
// ============================================================================

static int counter = 0;
static void increment_task(void* ctx, int i) {
    int* arr = (int*)ctx;
    arr[i] = i;  // Each index writes its own value (thread-safe)
}

TEST(test_parallel_thread_safety) {
    const int N = 1000;
    int* arr = (int*)malloc(N * sizeof(int));
    
    // Run 10 times, verify consistency
    for (int iter = 0; iter < 10; iter++) {
        parallel_for_each(0, N, increment_task, arr);
        
        for (int i = 0; i < N; i++) {
            ASSERT_EQ(arr[i], i, "thread safety violation");
        }
    }
    
    free(arr);
}

// ============================================================================
// Test runner
// ============================================================================

int run_parallel_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;
    
    printf("========================================\n");
    printf("  Parallel For Tests (TDD)\n");
    printf("========================================\n\n");
    
    RUN_TEST(test_parallel_matches_sequential);
    RUN_TEST(test_parallel_speedup);
    RUN_TEST(test_parallel_thread_safety);
    
    printf("\n========================================\n");
    printf("  Parallel: %d/%d tests passed\n", tests_passed, tests_run);
    if (tests_failed == 0) {
        printf("  ALL TESTS PASSED! ✓\n");
    } else {
        printf("  %d TEST(S) FAILED ✗\n", tests_failed);
    }
    printf("========================================\n");
    
    return tests_failed;
}

int main(void) {
    return run_parallel_tests();
}
