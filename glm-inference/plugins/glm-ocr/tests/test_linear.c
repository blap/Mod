/**
 * TDD Tests for Linear layer.
 *
 * Tests cover:
 * - Forward pass: y = xW + b
 * - Without bias
 * - Comparison with torch.nn.Linear behavior
 * - Batch processing
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/core/tensor.h"
#include "../src/nn/linear.h"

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

// ============================================================================
// Tests for linear_forward
// ============================================================================

TEST(test_linear_forward_simple_with_bias) {
    // Simple case: input [1, 2], weight [3, 2], bias [3]
    // output = input @ weight^T + bias = [1, 3]
    LinearLayer* layer = linear_create(2, 3, 1);

    // Set weights manually
    // weight = [[1, 2], [3, 4], [5, 6]]
    bf16 weight_data[6] = {
        bf16_from_fp32(1.0f), bf16_from_fp32(2.0f),
        bf16_from_fp32(3.0f), bf16_from_fp32(4.0f),
        bf16_from_fp32(5.0f), bf16_from_fp32(6.0f)
    };
    bf16 bias_data[3] = {bf16_from_fp32(0.1f), bf16_from_fp32(0.2f), bf16_from_fp32(0.3f)};
    linear_load_weights(layer, weight_data, bias_data);

    // input = [[1, 2]]
    int in_shape[2] = {1, 2};
    Tensor* input = tensor_create(2, in_shape);
    input->data[0] = bf16_from_fp32(1.0f);
    input->data[1] = bf16_from_fp32(2.0f);

    // output = [1, 3]
    int out_shape[2] = {1, 3};
    Tensor* output = tensor_create(2, out_shape);

    linear_forward(layer, input, output);

    // expected:
    // out[0] = 1*1 + 2*2 + 0.1 = 5.1
    // out[1] = 1*3 + 2*4 + 0.2 = 11.2
    // out[2] = 1*5 + 2*6 + 0.3 = 17.3
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[0]), 5.1f, 0.1f, "out[0] should be ~5.1");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[1]), 11.2f, 0.2f, "out[1] should be ~11.2");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[2]), 17.3f, 0.3f, "out[2] should be ~17.3");

    tensor_free(input);
    tensor_free(output);
    linear_free(layer);
}

TEST(test_linear_forward_no_bias) {
    LinearLayer* layer = linear_create(2, 2, 0);

    // weight = [[1, 0], [0, 1]] (identity)
    bf16 weight_data[4] = {
        bf16_from_fp32(1.0f), bf16_from_fp32(0.0f),
        bf16_from_fp32(0.0f), bf16_from_fp32(1.0f)
    };
    linear_load_weights(layer, weight_data, NULL);

    // input = [[3, 4]]
    int in_shape[2] = {1, 2};
    Tensor* input = tensor_create(2, in_shape);
    input->data[0] = bf16_from_fp32(3.0f);
    input->data[1] = bf16_from_fp32(4.0f);

    int out_shape[2] = {1, 2};
    Tensor* output = tensor_create(2, out_shape);

    linear_forward(layer, input, output);

    // Identity matrix should preserve input
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[0]), 3.0f, 0.1f, "out[0] should be 3");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[1]), 4.0f, 0.1f, "out[1] should be 4");

    tensor_free(input);
    tensor_free(output);
    linear_free(layer);
}

TEST(test_linear_forward_batch) {
    // Batch of 2: input [2, 2], weight [3, 2], bias [3]
    LinearLayer* layer = linear_create(2, 3, 1);

    bf16 weight_data[6] = {
        bf16_from_fp32(1.0f), bf16_from_fp32(1.0f),
        bf16_from_fp32(1.0f), bf16_from_fp32(1.0f),
        bf16_from_fp32(1.0f), bf16_from_fp32(1.0f)
    };
    bf16 bias_data[3] = {0, 0, 0};
    linear_load_weights(layer, weight_data, bias_data);

    // input = [[1, 2], [3, 4]]
    int in_shape[2] = {2, 2};
    Tensor* input = tensor_create(2, in_shape);
    input->data[0] = bf16_from_fp32(1.0f); input->data[1] = bf16_from_fp32(2.0f);
    input->data[2] = bf16_from_fp32(3.0f); input->data[3] = bf16_from_fp32(4.0f);

    int out_shape[2] = {2, 3};
    Tensor* output = tensor_create(2, out_shape);

    linear_forward(layer, input, output);

    // Each row: sum of input row * 1 (since all weights are 1)
    // batch 0: 1+2 = 3 for all 3 outputs
    // batch 1: 3+4 = 7 for all 3 outputs
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[0]), 3.0f, 0.1f, "batch 0, out[0] should be 3");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[1]), 3.0f, 0.1f, "batch 0, out[1] should be 3");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[2]), 3.0f, 0.1f, "batch 0, out[2] should be 3");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[3]), 7.0f, 0.1f, "batch 1, out[0] should be 7");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[4]), 7.0f, 0.1f, "batch 1, out[1] should be 7");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[5]), 7.0f, 0.1f, "batch 1, out[2] should be 7");

    tensor_free(input);
    tensor_free(output);
    linear_free(layer);
}

TEST(test_linear_forward_zeros) {
    LinearLayer* layer = linear_create(2, 2, 1);

    // All zeros
    bf16 weight_data[4] = {0};
    bf16 bias_data[2] = {0, 0};
    linear_load_weights(layer, weight_data, bias_data);

    int in_shape[2] = {1, 2};
    Tensor* input = tensor_create(2, in_shape);
    input->data[0] = bf16_from_fp32(1.0f);
    input->data[1] = bf16_from_fp32(2.0f);

    int out_shape[2] = {1, 2};
    Tensor* output = tensor_create(2, out_shape);

    linear_forward(layer, input, output);

    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[0]), 0.0f, 0.001f, "out[0] should be 0");
    ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[1]), 0.0f, 0.001f, "out[1] should be 0");

    tensor_free(input);
    tensor_free(output);
    linear_free(layer);
}

// ============================================================================
// Main test runner
// ============================================================================

int run_linear_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== Linear Layer Tests ===\n\n");

    printf("Forward pass tests:\n");
    RUN_TEST(test_linear_forward_simple_with_bias);
    RUN_TEST(test_linear_forward_no_bias);
    RUN_TEST(test_linear_forward_batch);
    RUN_TEST(test_linear_forward_zeros);

    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
