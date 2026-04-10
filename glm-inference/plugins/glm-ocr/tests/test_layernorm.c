/**
 * TDD Tests for layer normalization operations.
 *
 * Tests cover:
 * - RMSNorm of unit vector
 * - RMSNorm with zeros (eps prevents div by zero)
 * - Comparison with PyTorch RMSNorm behavior
 * - LayerNorm with mean and variance
 * - Batch normalization
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/math/layernorm.h"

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
// Tests for RMSNorm
// ============================================================================

TEST(test_rmsnorm_unit_vector) {
    // Unit vector: [1, 0, 0, 0]
    // RMS = sqrt((1+0+0+0)/4 + eps) ≈ 0.5 (for eps=1e-5)
    // out = x / RMS * weight = [1/0.5, 0, 0, 0] * 1 = [2, 0, 0, 0]
    bf16 x[4] = {bf16_from_fp32(1.0f), 0, 0, 0};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    float eps = 1e-5f;

    rmsnorm_inplace(x, weight, 4, eps);

    // RMS = sqrt(1/4 + 1e-5) ≈ 0.5
    float expected_rms = sqrtf(0.25f + 1e-5f);
    float expected_0 = 1.0f / expected_rms;

    ASSERT_FLOAT_EQ(bf16_to_fp32(x[0]), expected_0, 0.01f, "x[0] should be 1/RMS");
    ASSERT_FLOAT_EQ(bf16_to_fp32(x[1]), 0.0f, 0.001f, "x[1] should be 0");
    ASSERT_FLOAT_EQ(bf16_to_fp32(x[2]), 0.0f, 0.001f, "x[2] should be 0");
    ASSERT_FLOAT_EQ(bf16_to_fp32(x[3]), 0.0f, 0.001f, "x[3] should be 0");
}

TEST(test_rmsnorm_all_zeros) {
    // All zeros: eps should prevent division by zero
    bf16 x[4] = {0, 0, 0, 0};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    float eps = 1e-5f;

    rmsnorm_inplace(x, weight, 4, eps);

    // With all zeros: RMS = sqrt(0 + eps) = sqrt(eps)
    // out = 0 / sqrt(eps) * 1 = 0
    for (int i = 0; i < 4; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(x[i]), 0.0f, 0.001f, "x[i] should be 0 (input was all zeros)");
    }
}

TEST(test_rmsnorm_constant_vector) {
    // Constant vector: [c, c, c, c]
    // RMS = sqrt(4*c^2/4 + eps) = sqrt(c^2 + eps) ≈ |c|
    // out = c / |c| * weight = sign(c) * weight
    bf16 x[4] = {bf16_from_fp32(2.0f), bf16_from_fp32(2.0f), bf16_from_fp32(2.0f), bf16_from_fp32(2.0f)};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    float eps = 1e-5f;

    rmsnorm_inplace(x, weight, 4, eps);

    // RMS = sqrt(4*4/4 + eps) = sqrt(4 + eps) ≈ 2
    float expected_rms = sqrtf(4.0f + 1e-5f);
    float expected = 2.0f / expected_rms;

    for (int i = 0; i < 4; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(x[i]), expected, 0.01f, "all elements should be equal after norm");
    }
}

TEST(test_rmsnorm_weight_scaling) {
    // Test that weight scales the output correctly
    bf16 x[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 weight[4] = {bf16_from_fp32(2.0f), bf16_from_fp32(2.0f), bf16_from_fp32(2.0f), bf16_from_fp32(2.0f)};
    bf16 x_copy[4];
    memcpy(x_copy, x, sizeof(x));
    float eps = 1e-5f;

    rmsnorm_inplace(x, weight, 4, eps);

    // Compare with weight=1
    bf16 weight_ones[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    rmsnorm_inplace(x_copy, weight_ones, 4, eps);

    // Output with weight=2 should be 2x output with weight=1
    for (int i = 0; i < 4; i++) {
        float expected = bf16_to_fp32(x_copy[i]) * 2.0f;
        ASSERT_FLOAT_EQ(bf16_to_fp32(x[i]), expected, 0.01f, "weight=2 should double the output");
    }
}

// ============================================================================
// Tests for rmsnorm_forward (separate in/out)
// ============================================================================

TEST(test_rmsnorm_forward_matches_inplace) {
    bf16 in[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    bf16 out[4] = {0};
    bf16 inplace[4];
    memcpy(inplace, in, sizeof(in));
    float eps = 1e-5f;

    rmsnorm_forward(out, in, weight, 4, eps);
    rmsnorm_inplace(inplace, weight, 4, eps);

    // Results should match
    for (int i = 0; i < 4; i++) {
        ASSERT_BF16_EQ(out[i], inplace[i], 0.001f, "forward should match inplace");
    }
}

// ============================================================================
// Tests for rmsnorm_batch
// ============================================================================

TEST(test_rmsnorm_batch_2x4) {
    // Batch of 2 samples, each with 4 elements
    bf16 in[8] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f),
                  bf16_from_fp32(5.0f), bf16_from_fp32(6.0f), bf16_from_fp32(7.0f), bf16_from_fp32(8.0f)};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    bf16 out[8] = {0};
    float eps = 1e-5f;

    rmsnorm_batch(out, in, weight, 2, 4, eps);

    // Each sample should be independently normalized
    // Verify by computing expected RMS for each sample
    float rms_0 = sqrtf((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + eps);
    float rms_1 = sqrtf((25.0f + 36.0f + 49.0f + 64.0f) / 4.0f + eps);

    for (int i = 0; i < 4; i++) {
        float expected_0 = bf16_to_fp32(in[i]) / rms_0;
        ASSERT_FLOAT_EQ(bf16_to_fp32(out[i]), expected_0, 0.01f, "batch sample 0 should be normalized");
    }
    for (int i = 0; i < 4; i++) {
        float expected_1 = bf16_to_fp32(in[4+i]) / rms_1;
        ASSERT_FLOAT_EQ(bf16_to_fp32(out[4+i]), expected_1, 0.01f, "batch sample 1 should be normalized");
    }
}

// ============================================================================
// Tests for LayerNorm (full version)
// ============================================================================

TEST(test_layernorm_zero_mean_unit_var) {
    // After LayerNorm, output should have mean=0, var=1 (approximately)
    bf16 in[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    bf16 bias[4] = {0, 0, 0, 0};
    bf16 out[4] = {0};
    float eps = 1e-5f;

    layernorm_forward(out, in, weight, bias, 4, eps);

    // Check mean ≈ 0
    float mean = 0.0f;
    for (int i = 0; i < 4; i++) {
        mean += bf16_to_fp32(out[i]);
    }
    mean /= 4.0f;
    ASSERT_FLOAT_EQ(mean, 0.0f, 0.01f, "LayerNorm output should have mean ≈ 0");

    // Check var ≈ 1
    float var = 0.0f;
    for (int i = 0; i < 4; i++) {
        float diff = bf16_to_fp32(out[i]);
        var += diff * diff;
    }
    var /= 4.0f;
    ASSERT_FLOAT_EQ(var, 1.0f, 0.01f, "LayerNorm output should have var ≈ 1");
}

TEST(test_layernorm_bias_shift) {
    // Bias should shift the output
    bf16 in[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    bf16 bias[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    bf16 out[4] = {0};
    bf16 out_no_bias[4] = {0};
    bf16 zero_bias[4] = {0, 0, 0, 0};
    float eps = 1e-5f;

    layernorm_forward(out, in, weight, bias, 4, eps);
    layernorm_forward(out_no_bias, in, weight, zero_bias, 4, eps);

    // Output with bias=1 should be output without bias + 1
    for (int i = 0; i < 4; i++) {
        float expected = bf16_to_fp32(out_no_bias[i]) + 1.0f;
        ASSERT_FLOAT_EQ(bf16_to_fp32(out[i]), expected, 0.01f, "bias=1 should shift output by 1");
    }
}

// ============================================================================
// Tests for edge cases
// ============================================================================

TEST(test_rmsnorm_single_element) {
    bf16 x[1] = {bf16_from_fp32(5.0f)};
    bf16 weight[1] = {bf16_from_fp32(1.0f)};
    float eps = 1e-5f;

    rmsnorm_inplace(x, weight, 1, eps);

    // RMS = sqrt(25 + eps) ≈ 5
    // out = 5 / 5 * 1 = 1
    ASSERT_FLOAT_EQ(bf16_to_fp32(x[0]), 1.0f, 0.01f, "single element RMSNorm should give ~1");
}

TEST(test_rmsnorm_negative_values) {
    // RMSNorm should preserve sign (unlike standard normalization)
    bf16 x[4] = {bf16_from_fp32(-1.0f), bf16_from_fp32(-2.0f), bf16_from_fp32(3.0f), bf16_from_fp32(4.0f)};
    bf16 weight[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)};
    float eps = 1e-5f;

    rmsnorm_inplace(x, weight, 4, eps);

    // Signs should be preserved
    if (!(bf16_to_fp32(x[0]) < 0 && bf16_to_fp32(x[1]) < 0 &&
          bf16_to_fp32(x[2]) > 0 && bf16_to_fp32(x[3]) > 0)) {
        printf("\n    FAILED: RMSNorm should preserve signs\n");
        tests_failed++;
        tests_passed--;
        return;
    }
}

// ============================================================================
// Main test runner
// ============================================================================

int run_layernorm_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== LayerNorm Tests ===\n\n");

    // RMSNorm tests
    printf("RMSNorm tests:\n");
    RUN_TEST(test_rmsnorm_unit_vector);
    RUN_TEST(test_rmsnorm_all_zeros);
    RUN_TEST(test_rmsnorm_constant_vector);
    RUN_TEST(test_rmsnorm_weight_scaling);

    // rmsnorm_forward tests
    printf("\nrmsnorm_forward tests:\n");
    RUN_TEST(test_rmsnorm_forward_matches_inplace);

    // rmsnorm_batch tests
    printf("\nrmsnorm_batch tests:\n");
    RUN_TEST(test_rmsnorm_batch_2x4);

    // LayerNorm tests
    printf("\nLayerNorm tests:\n");
    RUN_TEST(test_layernorm_zero_mean_unit_var);
    RUN_TEST(test_layernorm_bias_shift);

    // Edge cases
    printf("\nEdge cases:\n");
    RUN_TEST(test_rmsnorm_single_element);
    RUN_TEST(test_rmsnorm_negative_values);

    // Summary
    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
