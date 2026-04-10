/**
 * TDD Tests for matrix multiplication operations.
 *
 * Tests cover:
 * - Small matrix multiplication (2x2, 3x3)
 * - Matrix multiplication with bias
 * - Comparison with numpy reference values
 * - Edge cases (identity, zeros)
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/math/matmul.h"

// Test counters
static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

// Test helpers
#define TEST(name) void name(void)
#define RUN_TEST(name) do { \
    tests_run++; \
    printf("  Running %s... ", #name); \
    name(); \
    tests_passed++; \
    printf("PASSED\n"); \
} while(0)

#define ASSERT_EQ(a, b, msg) do { \
    if ((a) != (b)) { \
        printf("\n    FAILED: %s\n    Expected: %d, Got: %d\n", msg, (int)(b), (int)(a)); \
        tests_failed++; \
        tests_passed--; \
        return; \
    } \
} while(0)

#define ASSERT_FLOAT_EQ(a, b, tol, msg) do { \
    float diff = fabsf((a) - (b)); \
    if (diff > (tol)) { \
        printf("\n    FAILED: %s\n    Expected: %f, Got: %f (tol: %e)\n", msg, (float)(b), (float)(a), (float)(tol)); \
        tests_failed++; \
        tests_passed--; \
        return; \
    } \
} while(0)

#define ASSERT_BF16_EQ(a, b, tol, msg) do { \
    float fa = bf16_to_fp32(a); \
    float fb = bf16_to_fp32(b); \
    float diff = fabsf(fa - fb); \
    if (diff > (tol)) { \
        printf("\n    FAILED: %s\n    Expected: %f (0x%04X), Got: %f (0x%04X) (tol: %e)\n", \
               msg, fb, (unsigned short)(b), fa, (unsigned short)(a), (float)(tol)); \
        tests_failed++; \
        tests_passed--; \
        return; \
    } \
} while(0)

// ============================================================================
// Tests for matmul_nn: C = A @ B
// ============================================================================

TEST(test_matmul_nn_2x2_identity) {
    // A = I (2x2), B = any (2x2), C should equal B
    bf16 A[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(0.0f),
                 bf16_from_fp32(0.0f), bf16_from_fp32(1.0f)};
    bf16 B[4] = {bf16_from_fp32(3.0f), bf16_from_fp32(1.0f),
                 bf16_from_fp32(2.0f), bf16_from_fp32(4.0f)};
    bf16 C[4] = {0};

    matmul_nn(C, A, B, 2, 2, 2);

    // I @ B = B
    ASSERT_BF16_EQ(C[0], B[0], 0.01f, "C[0][0] should equal B[0][0]");
    ASSERT_BF16_EQ(C[1], B[1], 0.01f, "C[0][1] should equal B[0][1]");
    ASSERT_BF16_EQ(C[2], B[2], 0.01f, "C[1][0] should equal B[1][0]");
    ASSERT_BF16_EQ(C[3], B[3], 0.01f, "C[1][1] should equal B[1][1]");
}

TEST(test_matmul_nn_2x2_simple) {
    // A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]
    // C = A @ B = [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]]
    //           = [[19, 22], [43, 50]]
    bf16 A[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f),
                 bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 B[4] = {bf16_from_fp32(5.0f), bf16_from_fp32(6.0f),
                 bf16_from_fp32(7.0f), bf16_from_fp32(8.0f)};
    bf16 C[4] = {0};

    matmul_nn(C, A, B, 2, 2, 2);

    ASSERT_BF16_EQ(C[0], bf16_from_fp32(19.0f), 0.1f, "C[0][0] should be 19");
    ASSERT_BF16_EQ(C[1], bf16_from_fp32(22.0f), 0.1f, "C[0][1] should be 22");
    ASSERT_BF16_EQ(C[2], bf16_from_fp32(43.0f), 0.1f, "C[1][0] should be 43");
    ASSERT_BF16_EQ(C[3], bf16_from_fp32(50.0f), 0.1f, "C[1][1] should be 50");
}

TEST(test_matmul_nn_3x3) {
    // A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    // B = [[9, 8, 7], [6, 5, 4], [3, 2, 1]]
    // C[0,0] = 1*9 + 2*6 + 3*3 = 30
    // C[0,1] = 1*8 + 2*5 + 3*2 = 24
    // C[0,2] = 1*7 + 2*4 + 3*1 = 18
    bf16 A[9] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f),
                 bf16_from_fp32(4.0f), bf16_from_fp32(5.0f), bf16_from_fp32(6.0f),
                 bf16_from_fp32(7.0f), bf16_from_fp32(8.0f), bf16_from_fp32(9.0f)};
    bf16 B[9] = {bf16_from_fp32(9.0f), bf16_from_fp32(8.0f), bf16_from_fp32(7.0f),
                 bf16_from_fp32(6.0f), bf16_from_fp32(5.0f), bf16_from_fp32(4.0f),
                 bf16_from_fp32(3.0f), bf16_from_fp32(2.0f), bf16_from_fp32(1.0f)};
    bf16 C[9] = {0};

    matmul_nn(C, A, B, 3, 3, 3);

    ASSERT_BF16_EQ(C[0], bf16_from_fp32(30.0f), 0.1f, "C[0][0] should be 30");
    ASSERT_BF16_EQ(C[1], bf16_from_fp32(24.0f), 0.1f, "C[0][1] should be 24");
    ASSERT_BF16_EQ(C[2], bf16_from_fp32(18.0f), 0.1f, "C[0][2] should be 18");
}

TEST(test_matmul_nn_zeros) {
    bf16 A[4] = {0};
    bf16 B[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f),
                 bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 C[4] = {0};

    matmul_nn(C, A, B, 2, 2, 2);

    ASSERT_EQ(C[0], 0, "C[0][0] should be 0 (A is zeros)");
    ASSERT_EQ(C[1], 0, "C[0][1] should be 0 (A is zeros)");
    ASSERT_EQ(C[2], 0, "C[1][0] should be 0 (A is zeros)");
    ASSERT_EQ(C[3], 0, "C[1][1] should be 0 (A is zeros)");
}

TEST(test_matmul_nn_1x1) {
    // Single element multiplication
    bf16 A[1] = {bf16_from_fp32(3.0f)};
    bf16 B[1] = {bf16_from_fp32(4.0f)};
    bf16 C[1] = {0};

    matmul_nn(C, A, B, 1, 1, 1);

    ASSERT_BF16_EQ(C[0], bf16_from_fp32(12.0f), 0.01f, "C[0][0] should be 12");
}

TEST(test_matmul_nn_rectangular) {
    // A: [2, 3], B: [3, 4], C: [2, 4]
    // A = [[1, 2, 3], [4, 5, 6]]
    // B = [[1, 0, 0, 0],
    //      [0, 1, 0, 0],
    //      [0, 0, 1, 0]]
    // C = A @ B = [[1, 2, 3, 0], [4, 5, 6, 0]]
    bf16 A[6] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f),
                 bf16_from_fp32(4.0f), bf16_from_fp32(5.0f), bf16_from_fp32(6.0f)};
    bf16 B[12] = {bf16_from_fp32(1.0f), bf16_from_fp32(0.0f), bf16_from_fp32(0.0f), bf16_from_fp32(0.0f),
                  bf16_from_fp32(0.0f), bf16_from_fp32(1.0f), bf16_from_fp32(0.0f), bf16_from_fp32(0.0f),
                  bf16_from_fp32(0.0f), bf16_from_fp32(0.0f), bf16_from_fp32(1.0f), bf16_from_fp32(0.0f)};
    bf16 C[8] = {0};

    matmul_nn(C, A, B, 2, 4, 3);

    ASSERT_BF16_EQ(C[0], bf16_from_fp32(1.0f), 0.01f, "C[0][0] should be 1");
    ASSERT_BF16_EQ(C[1], bf16_from_fp32(2.0f), 0.01f, "C[0][1] should be 2");
    ASSERT_BF16_EQ(C[2], bf16_from_fp32(3.0f), 0.01f, "C[0][2] should be 3");
    ASSERT_BF16_EQ(C[3], bf16_from_fp32(0.0f), 0.01f, "C[0][3] should be 0");
    ASSERT_BF16_EQ(C[4], bf16_from_fp32(4.0f), 0.01f, "C[1][0] should be 4");
    ASSERT_BF16_EQ(C[5], bf16_from_fp32(5.0f), 0.01f, "C[1][1] should be 5");
    ASSERT_BF16_EQ(C[6], bf16_from_fp32(6.0f), 0.01f, "C[1][2] should be 6");
    ASSERT_BF16_EQ(C[7], bf16_from_fp32(0.0f), 0.01f, "C[1][3] should be 0");
}

// ============================================================================
// Tests for matmul_nt: C = A @ B^T
// ============================================================================

TEST(test_matmul_nt_2x2) {
    // A: [2, 2], B: [2, 2]
    // A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]
    // B^T = [[5, 7], [6, 8]]
    // C = A @ B^T = [[1*5+2*6, 1*7+2*8], [3*5+4*6, 3*7+4*8]]
    //             = [[17, 23], [39, 53]]
    bf16 A[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f),
                 bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 B[4] = {bf16_from_fp32(5.0f), bf16_from_fp32(6.0f),
                 bf16_from_fp32(7.0f), bf16_from_fp32(8.0f)};
    bf16 C[4] = {0};

    matmul_nt(C, A, B, 2, 2, 2);

    ASSERT_BF16_EQ(C[0], bf16_from_fp32(17.0f), 0.1f, "C[0][0] should be 17");
    ASSERT_BF16_EQ(C[1], bf16_from_fp32(23.0f), 0.1f, "C[0][1] should be 23");
    ASSERT_BF16_EQ(C[2], bf16_from_fp32(39.0f), 0.1f, "C[1][0] should be 39");
    ASSERT_BF16_EQ(C[3], bf16_from_fp32(53.0f), 0.1f, "C[1][1] should be 53");
}

TEST(test_matmul_nt_dot_product) {
    // A: [1, 3], B: [1, 3]
    // C = A @ B^T = dot product of A and B
    // A = [1, 2, 3], B = [4, 5, 6]
    // C = 1*4 + 2*5 + 3*6 = 32
    bf16 A[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 B[3] = {bf16_from_fp32(4.0f), bf16_from_fp32(5.0f), bf16_from_fp32(6.0f)};
    bf16 C[1] = {0};

    matmul_nt(C, A, B, 1, 1, 3);

    ASSERT_BF16_EQ(C[0], bf16_from_fp32(32.0f), 0.1f, "C should be 32 (dot product)");
}

// ============================================================================
// Tests for matmul_add_bias
// ============================================================================

TEST(test_add_bias_2x2) {
    bf16 mat[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f),
                   bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 bias[2] = {bf16_from_fp32(10.0f), bf16_from_fp32(20.0f)};
    bf16 out[4] = {0};

    matmul_add_bias(out, mat, bias, 2, 2);

    // out[0,0] = 1 + 10 = 11, out[0,1] = 2 + 20 = 22
    // out[1,0] = 3 + 10 = 13, out[1,1] = 4 + 20 = 24
    ASSERT_BF16_EQ(out[0], bf16_from_fp32(11.0f), 0.01f, "out[0][0] should be 11");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(22.0f), 0.01f, "out[0][1] should be 22");
    ASSERT_BF16_EQ(out[2], bf16_from_fp32(13.0f), 0.01f, "out[1][0] should be 13");
    ASSERT_BF16_EQ(out[3], bf16_from_fp32(24.0f), 0.01f, "out[1][1] should be 24");
}

TEST(test_add_bias_single_row) {
    bf16 mat[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 bias[3] = {bf16_from_fp32(0.5f), bf16_from_fp32(1.5f), bf16_from_fp32(2.5f)};
    bf16 out[3] = {0};

    matmul_add_bias(out, mat, bias, 1, 3);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(1.5f), 0.01f, "out[0] should be 1.5");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(3.5f), 0.01f, "out[1] should be 3.5");
    ASSERT_BF16_EQ(out[2], bf16_from_fp32(5.5f), 0.01f, "out[2] should be 5.5");
}

// ============================================================================
// Main test runner
// ============================================================================

int run_matmul_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== Matmul Tests ===\n\n");

    // matmul_nn tests
    printf("matmul_nn tests:\n");
    RUN_TEST(test_matmul_nn_2x2_identity);
    RUN_TEST(test_matmul_nn_2x2_simple);
    RUN_TEST(test_matmul_nn_3x3);
    RUN_TEST(test_matmul_nn_zeros);
    RUN_TEST(test_matmul_nn_1x1);
    RUN_TEST(test_matmul_nn_rectangular);

    // matmul_nt tests
    printf("\nmatmul_nt tests:\n");
    RUN_TEST(test_matmul_nt_2x2);
    RUN_TEST(test_matmul_nt_dot_product);

    // add_bias tests
    printf("\nadd_bias tests:\n");
    RUN_TEST(test_add_bias_2x2);
    RUN_TEST(test_add_bias_single_row);

    // Summary
    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
