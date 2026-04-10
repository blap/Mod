/**
 * TDD Tests for element-wise operations.
 *
 * Tests cover:
 * - Unary operations (silu, gelu, relu, exp, sigmoid)
 * - Binary operations (add, sub, mul)
 * - Scalar operations (add_scalar, mul_scalar)
 * - Edge cases (zeros, negatives, large values)
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/math/elementwise.h"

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
// Tests for unary operations
// ============================================================================

TEST(test_silu_batch_zero) {
    bf16 in[1] = {0};
    bf16 out[1] = {0};

    bf16_silu_batch(out, in, 1);

    // silu(0) = 0 * sigmoid(0) = 0
    ASSERT_BF16_EQ(out[0], 0, 0.01f, "silu(0) should be 0");
}

TEST(test_silu_batch_positive) {
    // silu(x) = x * sigmoid(x)
    // For large x, sigmoid(x) -> 1, so silu(x) -> x
    bf16 in[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(10.0f)};
    bf16 out[3] = {0};

    bf16_silu_batch(out, in, 3);

    // silu(1) = 1 * sigmoid(1) = 1 * 0.731 = 0.731
    float expected_0 = 1.0f / (1.0f + expf(-1.0f));
    ASSERT_BF16_EQ(out[0], bf16_from_fp32(expected_0), 0.01f, "silu(1) should be ~0.731");
}

TEST(test_gelu_batch_zero) {
    bf16 in[1] = {0};
    bf16 out[1] = {0};

    bf16_gelu_batch(out, in, 1);

    // gelu(0) = 0
    ASSERT_BF16_EQ(out[0], 0, 0.01f, "gelu(0) should be 0");
}

TEST(test_relu_batch_positive_negative) {
    bf16 in[4] = {bf16_from_fp32(3.0f), bf16_from_fp32(-1.0f), bf16_from_fp32(0.0f), bf16_from_fp32(5.0f)};
    bf16 out[4] = {0};

    bf16_relu_batch(out, in, 4);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(3.0f), 0.01f, "relu(3) should be 3");
    ASSERT_BF16_EQ(out[1], 0, 0.01f, "relu(-1) should be 0");
    ASSERT_BF16_EQ(out[2], 0, 0.01f, "relu(0) should be 0");
    ASSERT_BF16_EQ(out[3], bf16_from_fp32(5.0f), 0.01f, "relu(5) should be 5");
}

TEST(test_exp_batch_zero_one) {
    bf16 in[2] = {0, bf16_from_fp32(1.0f)};
    bf16 out[2] = {0};

    bf16_exp_batch(out, in, 2);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(1.0f), 0.01f, "exp(0) should be 1");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(expf(1.0f)), 0.01f, "exp(1) should be e");
}

TEST(test_sigmoid_batch_symmetric) {
    // sigmoid(x) + sigmoid(-x) = 1
    bf16 in[2] = {bf16_from_fp32(2.0f), bf16_from_fp32(-2.0f)};
    bf16 out[2] = {0};

    bf16_sigmoid_batch(out, in, 2);

    float sum = bf16_to_fp32(out[0]) + bf16_to_fp32(out[1]);
    ASSERT_FLOAT_EQ(sum, 1.0f, 0.01f, "sigmoid(x) + sigmoid(-x) should be 1");
}

// ============================================================================
// Tests for binary operations
// ============================================================================

TEST(test_add_binary_simple) {
    bf16 a[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 b[3] = {bf16_from_fp32(4.0f), bf16_from_fp32(5.0f), bf16_from_fp32(6.0f)};
    bf16 out[3] = {0};

    bf16_add_binary(out, a, b, 3);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(5.0f), 0.01f, "1+4 should be 5");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(7.0f), 0.01f, "2+5 should be 7");
    ASSERT_BF16_EQ(out[2], bf16_from_fp32(9.0f), 0.01f, "3+6 should be 9");
}

TEST(test_mul_binary_simple) {
    bf16 a[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 b[3] = {bf16_from_fp32(4.0f), bf16_from_fp32(5.0f), bf16_from_fp32(6.0f)};
    bf16 out[3] = {0};

    bf16_mul_binary(out, a, b, 3);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(4.0f), 0.01f, "1*4 should be 4");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(10.0f), 0.01f, "2*5 should be 10");
    ASSERT_BF16_EQ(out[2], bf16_from_fp32(18.0f), 0.01f, "3*6 should be 18");
}

TEST(test_max_binary) {
    bf16 a[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(5.0f), bf16_from_fp32(-3.0f), bf16_from_fp32(0.0f)};
    bf16 b[4] = {bf16_from_fp32(3.0f), bf16_from_fp32(2.0f), bf16_from_fp32(-1.0f), bf16_from_fp32(0.0f)};
    bf16 out[4] = {0};

    bf16_max_binary(out, a, b, 4);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(3.0f), 0.01f, "max(1, 3) should be 3");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(5.0f), 0.01f, "max(5, 2) should be 5");
    ASSERT_BF16_EQ(out[2], bf16_from_fp32(-1.0f), 0.01f, "max(-3, -1) should be -1");
    ASSERT_BF16_EQ(out[3], bf16_from_fp32(0.0f), 0.01f, "max(0, 0) should be 0");
}

// ============================================================================
// Tests for scalar operations
// ============================================================================

TEST(test_add_scalar_simple) {
    bf16 in[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 out[3] = {0};
    bf16 scalar = bf16_from_fp32(10.0f);

    bf16_add_scalar(out, in, scalar, 3);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(11.0f), 0.01f, "1+10 should be 11");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(12.0f), 0.01f, "2+10 should be 12");
    ASSERT_BF16_EQ(out[2], bf16_from_fp32(13.0f), 0.01f, "3+10 should be 13");
}

TEST(test_mul_scalar_simple) {
    bf16 in[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 out[3] = {0};
    bf16 scalar = bf16_from_fp32(5.0f);

    bf16_mul_scalar(out, in, scalar, 3);

    ASSERT_BF16_EQ(out[0], bf16_from_fp32(5.0f), 0.01f, "1*5 should be 5");
    ASSERT_BF16_EQ(out[1], bf16_from_fp32(10.0f), 0.01f, "2*5 should be 10");
    ASSERT_BF16_EQ(out[2], bf16_from_fp32(15.0f), 0.01f, "3*5 should be 15");
}

TEST(test_add_scalar_inplace) {
    bf16 in[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 scalar = bf16_from_fp32(100.0f);

    bf16_add_scalar_inplace(in, scalar, 3);

    ASSERT_BF16_EQ(in[0], bf16_from_fp32(101.0f), 0.01f, "1+100 inplace should be 101");
    ASSERT_BF16_EQ(in[1], bf16_from_fp32(102.0f), 0.01f, "2+100 inplace should be 102");
    ASSERT_BF16_EQ(in[2], bf16_from_fp32(103.0f), 0.01f, "3+100 inplace should be 103");
}

// ============================================================================
// Tests for edge cases
// ============================================================================

TEST(test_relu_batch_large_negative) {
    bf16 in[1] = {bf16_from_fp32(-1000.0f)};
    bf16 out[1] = {0};

    bf16_relu_batch(out, in, 1);

    ASSERT_BF16_EQ(out[0], 0, 0.01f, "relu(-1000) should be 0");
}

TEST(test_exp_batch_large_value) {
    // exp(10) = 22026.5
    bf16 in[1] = {bf16_from_fp32(10.0f)};
    bf16 out[1] = {0};

    bf16_exp_batch(out, in, 1);

    float expected = expf(10.0f);
    ASSERT_FLOAT_EQ(bf16_to_fp32(out[0]), expected, 100.0f, "exp(10) should be ~22026");
}

// ============================================================================
// Main test runner
// ============================================================================

int run_elementwise_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== Elementwise Tests ===\n\n");

    // Unary tests
    printf("Unary operations:\n");
    RUN_TEST(test_silu_batch_zero);
    RUN_TEST(test_silu_batch_positive);
    RUN_TEST(test_gelu_batch_zero);
    RUN_TEST(test_relu_batch_positive_negative);
    RUN_TEST(test_exp_batch_zero_one);
    RUN_TEST(test_sigmoid_batch_symmetric);

    // Binary tests
    printf("\nBinary operations:\n");
    RUN_TEST(test_add_binary_simple);
    RUN_TEST(test_mul_binary_simple);
    RUN_TEST(test_max_binary);

    // Scalar tests
    printf("\nScalar operations:\n");
    RUN_TEST(test_add_scalar_simple);
    RUN_TEST(test_mul_scalar_simple);
    RUN_TEST(test_add_scalar_inplace);

    // Edge cases
    printf("\nEdge cases:\n");
    RUN_TEST(test_relu_batch_large_negative);
    RUN_TEST(test_exp_batch_large_value);

    // Summary
    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
