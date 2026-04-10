/**
 * TDD Tests for MatmulWorkspace (Phase 2: Pre-Allocation)
 * 
 * Following TDD: Tests written FIRST, then implementation.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>

#include "../src/math/matmul_workspace.h"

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

#define ASSERT_NOT_NULL(ptr, msg) do { \
    if (!(ptr)) { \
        printf("\n    FAILED: %s (NULL)\n", msg); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

#define ASSERT_EQ(a, b, msg) do { \
    if ((a) != (b)) { \
        printf("\n    FAILED: %s (expected=%zu, got=%zu)\n", msg, (size_t)(b), (size_t)(a)); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

#define ASSERT_TRUE(cond, msg) do { \
    if (!(cond)) { \
        printf("\n    FAILED: %s\n", msg); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

// ============================================================================
// TDD TEST 1: Create workspace
// ============================================================================

TEST(test_workspace_create) {
    MatmulWorkspace* ws = matmul_workspace_create(64, 64, 64);
    ASSERT_NOT_NULL(ws, "workspace should be created");
    ASSERT_EQ(ws->max_M, 64, "max_M should be 64");
    ASSERT_EQ(ws->max_N, 64, "max_N should be 64");
    ASSERT_EQ(ws->max_K, 64, "max_K should be 64");
    ASSERT_TRUE(ws->total_bytes > 0, "total_bytes should be > 0");
    ASSERT_NOT_NULL(ws->A_block, "A_block should be allocated");
    ASSERT_NOT_NULL(ws->B_block, "B_block should be allocated");
    ASSERT_NOT_NULL(ws->C_block, "C_block should be allocated");
    
    matmul_workspace_free(ws);
}

// ============================================================================
// TDD TEST 2: Reset workspace
// ============================================================================

TEST(test_workspace_reset) {
    MatmulWorkspace* ws = matmul_workspace_create(64, 64, 64);
    ASSERT_NOT_NULL(ws, "workspace should exist");
    
    // Fill C_block with non-zero
    memset(ws->C_block, 0xFF, ws->max_M * ws->max_N * sizeof(float));
    
    // Reset
    matmul_workspace_reset(ws);
    
    // Verify C_block is zeroed
    for (int i = 0; i < 64 * 64; i++) {
        ASSERT_TRUE(ws->C_block[i] == 0.0f, "C_block should be zeroed");
    }
    
    matmul_workspace_free(ws);
}

// ============================================================================
// TDD TEST 3: Reuse workspace multiple times
// ============================================================================

TEST(test_workspace_reuse) {
    MatmulWorkspace* ws = matmul_workspace_create(64, 64, 64);
    ASSERT_NOT_NULL(ws, "workspace should exist");
    
    // Use 1000 times
    for (int iter = 0; iter < 1000; iter++) {
        // Write to buffers
        for (int i = 0; i < 64 * 64; i++) {
            ws->A_block[i] = (float)i;
            ws->B_block[i] = (float)i * 2;
            ws->C_block[i] = (float)i * 3;
        }
        
        // Reset
        matmul_workspace_reset(ws);
        
        // Verify C_block is zeroed after reset
        ASSERT_TRUE(ws->C_block[0] == 0.0f, "C_block[0] should be 0 after reset");
        ASSERT_TRUE(ws->C_block[64*64-1] == 0.0f, "C_block[last] should be 0 after reset");
        
        // A and B should still be valid
        ASSERT_TRUE(ws->A_block[0] == 0.0f, "A_block[0] should be 0");
        ASSERT_TRUE(ws->B_block[0] == 0.0f, "B_block[0] should be 0");
    }
    
    matmul_workspace_free(ws);
}

// ============================================================================
// TDD TEST 4: Free NULL workspace
// ============================================================================

TEST(test_workspace_free_null) {
    // Should not crash
    matmul_workspace_free(NULL);
    matmul_workspace_reset(NULL);
}

// ============================================================================
// TDD TEST 5: Workspace performance vs malloc
// ============================================================================

TEST(test_workspace_performance) {
    const int iterations = 10000;
    const int M = 64, N = 64, K = 64;
    
    // Time with workspace
    MatmulWorkspace* ws = matmul_workspace_create(M, N, K);
    clock_t start_ws = clock();
    for (int iter = 0; iter < iterations; iter++) {
        matmul_workspace_reset(ws);
        // Simulate matmul: write to blocks
        for (int i = 0; i < M * K; i++) ws->A_block[i] = 1.0f;
        for (int i = 0; i < K * N; i++) ws->B_block[i] = 1.0f;
    }
    double ws_ms = (double)(clock() - start_ws) / CLOCKS_PER_SEC * 1000.0;
    
    // Time with malloc per iteration
    clock_t start_malloc = clock();
    for (int iter = 0; iter < iterations; iter++) {
        float* A = (float*)malloc(M * K * sizeof(float));
        float* B = (float*)malloc(K * N * sizeof(float));
        float* C = (float*)malloc(M * N * sizeof(float));
        memset(C, 0, M * N * sizeof(float));
        for (int i = 0; i < M * K; i++) A[i] = 1.0f;
        for (int i = 0; i < K * N; i++) B[i] = 1.0f;
        free(A); free(B); free(C);
    }
    double malloc_ms = (double)(clock() - start_malloc) / CLOCKS_PER_SEC * 1000.0;
    
    printf("\n    Workspace: %.2f ms, Malloc: %.2f ms, Speedup: %.2fx",
           ws_ms, malloc_ms, malloc_ms / ws_ms);
    
    // Workspace should be at least as fast as malloc
    ASSERT_TRUE(ws_ms < malloc_ms * 2, "workspace should not be much slower");
    
    matmul_workspace_free(ws);
}

// ============================================================================
// Test runner
// ============================================================================

int run_workspace_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;
    
    printf("========================================\n");
    printf("  Workspace Pre-Allocation Tests (TDD)\n");
    printf("========================================\n\n");
    
    RUN_TEST(test_workspace_create);
    RUN_TEST(test_workspace_reset);
    RUN_TEST(test_workspace_reuse);
    RUN_TEST(test_workspace_free_null);
    RUN_TEST(test_workspace_performance);
    
    printf("\n========================================\n");
    printf("  Workspace: %d/%d tests passed\n", tests_passed, tests_run);
    if (tests_failed == 0) {
        printf("  ALL TESTS PASSED! ✓\n");
    } else {
        printf("  %d TEST(S) FAILED ✗\n", tests_failed);
    }
    printf("========================================\n");
    
    return tests_failed;
}

int main(void) {
    return run_workspace_tests();
}
