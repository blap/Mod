/**
 * TDD Tests for softmax operations.
 *
 * Tests cover:
 * - Sum of softmax outputs = 1.0
 * - Shift invariance: softmax(x) == softmax(x + c)
 * - Extreme values (very large, very small)
 * - Single element
 * - Multi-row softmax
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/math/softmax.h"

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
// Tests for softmax_inplace
// ============================================================================

TEST(test_softmax_sum_is_one) {
    // Most important property: sum(softmax(x)) = 1
    bf16 x[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};

    softmax_inplace(x, 4);

    float sum = 0.0f;
    for (int i = 0; i < 4; i++) {
        sum += bf16_to_fp32(x[i]);
    }

    ASSERT_FLOAT_EQ(sum, 1.0f, 0.01f, "sum(softmax(x)) should be 1.0");
}

TEST(test_softmax_shift_invariant) {
    // softmax(x) == softmax(x + c) for any constant c
    bf16 x1[3] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f)};
    bf16 x2[3] = {bf16_from_fp32(11.0f), bf16_from_fp32(12.0f), bf16_from_fp32(13.0f)};

    softmax_inplace(x1, 3);
    softmax_inplace(x2, 3);

    // Results should be nearly identical
    for (int i = 0; i < 3; i++) {
        float diff = fabsf(bf16_to_fp32(x1[i]) - bf16_to_fp32(x2[i]));
        if (diff > 0.001f) {
            printf("\n    FAILED: softmax shift invariance at index %d\n", i);
            tests_failed++;
            tests_passed--;
            return;
        }
    }
}

TEST(test_softmax_single_element) {
    bf16 x[1] = {bf16_from_fp32(5.0f)};

    softmax_inplace(x, 1);

    // softmax of single element should be 1.0
    ASSERT_FLOAT_EQ(bf16_to_fp32(x[0]), 1.0f, 0.001f, "softmax([x]) should be [1.0]");
}

TEST(test_softmax_zeros) {
    bf16 x[4] = {0, 0, 0, 0};

    softmax_inplace(x, 4);

    // softmax of all zeros should be uniform distribution
    float expected = 1.0f / 4.0f;
    for (int i = 0; i < 4; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(x[i]), expected, 0.01f, "softmax([0,0,0,0]) should be uniform");
    }
}

TEST(test_softmax_large_values) {
    // Test numerical stability with large values
    bf16 x[3] = {bf16_from_fp32(100.0f), bf16_from_fp32(200.0f), bf16_from_fp32(300.0f)};

    softmax_inplace(x, 3);

    // Sum should still be 1.0
    float sum = 0.0f;
    for (int i = 0; i < 3; i++) {
        sum += bf16_to_fp32(x[i]);
    }
    ASSERT_FLOAT_EQ(sum, 1.0f, 0.001f, "softmax with large values should sum to 1.0");

    // Largest value should dominate
    ASSERT_FLOAT_EQ(bf16_to_fp32(x[2]), 1.0f, 0.01f, "largest input should have softmax ~1.0");
}

TEST(test_softmax_negative_values) {
    bf16 x[3] = {bf16_from_fp32(-10.0f), bf16_from_fp32(-5.0f), bf16_from_fp32(-1.0f)};

    softmax_inplace(x, 3);

    // Sum should be 1.0
    float sum = 0.0f;
    for (int i = 0; i < 3; i++) {
        sum += bf16_to_fp32(x[i]);
    }
    ASSERT_FLOAT_EQ(sum, 1.0f, 0.01f, "softmax with negative values should sum to 1.0");

    // Least negative (largest) should have highest probability
    float s0 = bf16_to_fp32(x[0]);
    float s1 = bf16_to_fp32(x[1]);
    float s2 = bf16_to_fp32(x[2]);
    if (!(s2 > s1 && s1 > s0)) {
        printf("\n    FAILED: softmax ordering for negative values\n");
        tests_failed++;
        tests_passed--;
        return;
    }
}

// ============================================================================
// Tests for softmax_rows
// ============================================================================

TEST(test_softmax_rows_2x3) {
    // Matrix [2, 3]
    bf16 in[6] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f),
                  bf16_from_fp32(4.0f), bf16_from_fp32(5.0f), bf16_from_fp32(6.0f)};
    bf16 out[6] = {0};

    softmax_rows(out, in, 2, 3);

    // Each row should sum to 1.0
    float sum_row0 = bf16_to_fp32(out[0]) + bf16_to_fp32(out[1]) + bf16_to_fp32(out[2]);
    float sum_row1 = bf16_to_fp32(out[3]) + bf16_to_fp32(out[4]) + bf16_to_fp32(out[5]);

    ASSERT_FLOAT_EQ(sum_row0, 1.0f, 0.01f, "row 0 should sum to 1.0");
    ASSERT_FLOAT_EQ(sum_row1, 1.0f, 0.01f, "row 1 should sum to 1.0");
}

TEST(test_softmax_rows_matches_inplace) {
    // Verify softmax_rows produces same result as applying softmax_inplace per row
    bf16 in[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 out_rows[4] = {0};
    bf16 out_inplace[4];

    // Copy for in-place
    memcpy(out_inplace, in, sizeof(in));

    softmax_rows(out_rows, in, 2, 2);
    softmax_inplace(out_inplace, 4);

    // Results should be different (softmax_rows applies per-row, not globally)
    // Row 0: out_rows[0], out_rows[1] should match softmax of [in[0], in[1]]
    bf16 row0[2] = {in[0], in[1]};
    softmax_inplace(row0, 2);

    ASSERT_BF16_EQ(out_rows[0], row0[0], 0.01f, "row 0 element 0 should match");
    ASSERT_BF16_EQ(out_rows[1], row0[1], 0.01f, "row 0 element 1 should match");
}

// ============================================================================
// Tests for softmax_temperature
// ============================================================================

TEST(test_softmax_temperature_sum_is_one) {
    bf16 x[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 out[4] = {0};

    softmax_temperature(out, x, 4, 2.0f);

    float sum = 0.0f;
    for (int i = 0; i < 4; i++) {
        sum += bf16_to_fp32(out[i]);
    }

    ASSERT_FLOAT_EQ(sum, 1.0f, 0.01f, "softmax with temperature should sum to 1.0");
}

TEST(test_softmax_temperature_high_makes_uniform) {
    // High temperature -> more uniform distribution
    bf16 x[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(10.0f)};
    bf16 out_high[4] = {0};
    bf16 out_low[4] = {0};

    softmax_temperature(out_high, x, 4, 100.0f);  // Very high temp
    softmax_temperature(out_low, x, 4, 0.1f);     // Very low temp

    // High temperature should be more uniform (lower variance)
    float mean_high = 0.25f;  // Perfect uniform
    float var_high = 0.0f;
    for (int i = 0; i < 4; i++) {
        float diff = bf16_to_fp32(out_high[i]) - mean_high;
        var_high += diff * diff;
    }

    float var_low = 0.0f;
    for (int i = 0; i < 4; i++) {
        float diff = bf16_to_fp32(out_low[i]) - 0.25f;
        var_low += diff * diff;
    }

    if (!(var_high < var_low)) {
        printf("\n    FAILED: high temperature should produce more uniform distribution\n");
        tests_failed++;
        tests_passed--;
        return;
    }
}

// ============================================================================
// Main test runner
// ============================================================================

int run_softmax_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== Softmax Tests ===\n\n");

    // softmax_inplace tests
    printf("softmax_inplace tests:\n");
    RUN_TEST(test_softmax_sum_is_one);
    RUN_TEST(test_softmax_shift_invariant);
    RUN_TEST(test_softmax_single_element);
    RUN_TEST(test_softmax_zeros);
    RUN_TEST(test_softmax_large_values);
    RUN_TEST(test_softmax_negative_values);

    // softmax_rows tests
    printf("\nsoftmax_rows tests:\n");
    RUN_TEST(test_softmax_rows_2x3);
    RUN_TEST(test_softmax_rows_matches_inplace);

    // softmax_temperature tests
    printf("\nsoftmax_temperature tests:\n");
    RUN_TEST(test_softmax_temperature_sum_is_one);
    RUN_TEST(test_softmax_temperature_high_makes_uniform);

    // Summary
    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
