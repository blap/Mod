/**
 * TDD Tests for Conv2d and Conv3d layers.
 *
 * Tests cover:
 * - Simple 2D convolution 3x3
 * - Conv3d with stride
 * - Comparison with torch.nn.Conv2d/Conv3d expected values
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/core/tensor.h"
#include "../src/nn/conv.h"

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
// Tests for Conv2d
// ============================================================================

TEST(test_conv2d_simple_3x3) {
    // Input: [1, 1, 4, 4] (batch=1, ch=1, H=4, W=4)
    // Kernel: [1, 1, 3, 3] (out_ch=1, in_ch=1, kH=3, kW=3)
    // Stride: 1, Padding: 0
    // Output: [1, 1, 2, 2]
    Conv2dLayer* conv = conv2d_create(1, 1, 3, 3, 1, 1, 0, 0, 0);

    // Simple kernel: all ones (averaging filter)
    for (size_t i = 0; i < conv->weight->size; i++) {
        conv->weight->data[i] = bf16_from_fp32(1.0f);
    }

    // Input: ones
    Tensor* input = tensor_create(4, (int[]){1, 1, 4, 4});
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(1.0f);
    }

    Tensor* output = tensor_create(4, (int[]){1, 1, 2, 2});

    conv2d_forward(conv, input, output);

    // Each output element: sum of 3x3 patch = 9 * 1 * 1 = 9
    for (size_t i = 0; i < output->size; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[i]), 9.0f, 0.5f, "output should be 9");
    }

    tensor_free(input);
    tensor_free(output);
    conv2d_free(conv);
}

TEST(test_conv2d_with_bias) {
    Conv2dLayer* conv = conv2d_create(1, 1, 2, 2, 1, 1, 0, 0, 1);

    // Weight: ones
    for (size_t i = 0; i < conv->weight->size; i++) {
        conv->weight->data[i] = bf16_from_fp32(1.0f);
    }
    // Bias: 1
    conv->bias->data[0] = bf16_from_fp32(1.0f);

    // Input: ones [1, 1, 3, 3]
    Tensor* input = tensor_create(4, (int[]){1, 1, 3, 3});
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(1.0f);
    }

    // Output: [1, 1, 2, 2]
    Tensor* output = tensor_create(4, (int[]){1, 1, 2, 2});

    conv2d_forward(conv, input, output);

    // Each output: 4 * 1 * 1 + 1 (bias) = 5
    for (size_t i = 0; i < output->size; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[i]), 5.0f, 0.3f, "output should be 5 (with bias)");
    }

    tensor_free(input);
    tensor_free(output);
    conv2d_free(conv);
}

TEST(test_conv2d_stride_2) {
    // Input: [1, 1, 4, 4], Kernel: 2x2, Stride: 2
    // Output: [1, 1, 2, 2]
    Conv2dLayer* conv = conv2d_create(1, 1, 2, 2, 2, 2, 0, 0, 0);

    for (size_t i = 0; i < conv->weight->size; i++) {
        conv->weight->data[i] = bf16_from_fp32(1.0f);
    }

    Tensor* input = tensor_create(4, (int[]){1, 1, 4, 4});
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(1.0f);
    }

    Tensor* output = tensor_create(4, (int[]){1, 1, 2, 2});

    conv2d_forward(conv, input, output);

    // Each output: 2x2 patch of ones = 4
    for (size_t i = 0; i < output->size; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[i]), 4.0f, 0.3f, "output should be 4");
    }

    tensor_free(input);
    tensor_free(output);
    conv2d_free(conv);
}

// ============================================================================
// Tests for Conv3d
// ============================================================================

TEST(test_conv3d_simple) {
    // Input: [1, 1, 2, 4, 4] (batch, ch, T, H, W)
    // Kernel: [1, 1, 2, 2, 2]
    // Output: [1, 1, 1, 3, 3]
    Conv3dLayer* conv = conv3d_create(1, 1, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0);

    for (size_t i = 0; i < conv->weight->size; i++) {
        conv->weight->data[i] = bf16_from_fp32(1.0f);
    }

    Tensor* input = tensor_create(5, (int[]){1, 1, 2, 4, 4});
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(1.0f);
    }

    Tensor* output = tensor_create(5, (int[]){1, 1, 1, 3, 3});

    conv3d_forward(conv, input, output);

    // Each output: 2*2*2 = 8
    for (size_t i = 0; i < output->size; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[i]), 8.0f, 1.0f, "output should be 8");
    }

    tensor_free(input);
    tensor_free(output);
    conv3d_free(conv);
}

TEST(test_conv3d_patch_embed) {
    // Simulate GLM-OCR patch embed:
    // Input: [1, 3, 2, 336, 336] (simplified to [1, 1, 2, 4, 4] for testing)
    // Kernel: [2, 14, 14], stride [2, 14, 14]
    // Using smaller dims for test: kernel [2, 2, 2], stride [2, 2, 2]
    Conv3dLayer* conv = conv3d_create(1, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 1);

    // Set weights to ones
    for (size_t i = 0; i < conv->weight->size; i++) {
        conv->weight->data[i] = bf16_from_fp32(0.1f);
    }
    // Bias
    conv->bias->data[0] = bf16_from_fp32(0.0f);
    conv->bias->data[1] = bf16_from_fp32(0.0f);

    Tensor* input = tensor_create(5, (int[]){1, 1, 2, 4, 4});
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(1.0f);
    }

    // Output: [1, 2, 1, 2, 2]
    Tensor* output = tensor_create(5, (int[]){1, 2, 1, 2, 2});

    conv3d_forward(conv, input, output);

    // Each output: 2*2*2 * 0.1 = 0.8
    for (size_t i = 0; i < output->size; i++) {
        ASSERT_FLOAT_EQ(bf16_to_fp32(output->data[i]), 0.8f, 0.2f, "output should be ~0.8");
    }

    tensor_free(input);
    tensor_free(output);
    conv3d_free(conv);
}

// ============================================================================
// Main test runner
// ============================================================================

int run_conv_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== Convolution Layer Tests ===\n\n");

    printf("Conv2d tests:\n");
    RUN_TEST(test_conv2d_simple_3x3);
    RUN_TEST(test_conv2d_with_bias);
    RUN_TEST(test_conv2d_stride_2);

    printf("\nConv3d tests:\n");
    RUN_TEST(test_conv3d_simple);
    RUN_TEST(test_conv3d_patch_embed);

    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
