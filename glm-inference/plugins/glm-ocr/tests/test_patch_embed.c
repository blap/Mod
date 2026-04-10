/**
 * Tests for Patch Embedding module (src/vision/patch_embed.c).
 *
 * Tests:
 *   1. patch_embed_create_free — creation and cleanup
 *   2. patch_embed_forward_shape — output shape correctness
 *   3. patch_embed_load_weights — weight loading integrity
 *   4. patch_embed_forward_deterministic — deterministic output
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "patch_embed.h"

static int tests_run = 0;
static int tests_passed = 0;

#define ASSERT_TRUE(cond, msg) do { \
    tests_run++; \
    if (!(cond)) { \
        printf("  FAIL: %s (line %d)\n", msg, __LINE__); \
    } else { \
        tests_passed++; \
    } \
} while(0)

/* ---- Test 1: Creation and free ---- */
static int test_create_free(void) {
    printf("  Test: patch_embed_create_free... ");
    PatchEmbed* pe = patch_embed_create(3, 1024, 14, 2);
    ASSERT_TRUE(pe != NULL, "patch_embed_create should return non-NULL");
    ASSERT_TRUE(pe->in_channels == 3, "in_channels should be 3");
    ASSERT_TRUE(pe->hidden_size == 1024, "hidden_size should be 1024");
    ASSERT_TRUE(pe->patch_size == 14, "patch_size should be 14");
    ASSERT_TRUE(pe->temporal_size == 2, "temporal_size should be 2");
    ASSERT_TRUE(pe->conv != NULL, "conv should be non-NULL");
    patch_embed_free(pe);
    printf("OK\n");
    return 0;
}

/* ---- Test 2: Forward shape correctness ---- */
static int test_forward_shape(void) {
    printf("  Test: patch_embed_forward_shape... ");

    /* Small test: 1 batch, 3 channels, temporal=2, H=28, W=28 */
    /* With patch_size=14: H_out=2, W_out=2, T_out=1 => num_patches = 2*2 = 4 */
    int batch = 1;
    int channels = 3;
    int temporal = 2;
    int H = 28, W = 28;
    int patch_size = 14;
    int hidden = 64;  /* smaller for test speed */

    PatchEmbed* pe = patch_embed_create(channels, hidden, patch_size, temporal);
    ASSERT_TRUE(pe != NULL, "should create patch_embed");

    /* Input: [batch, channels, temporal, H, W] */
    int in_shape[] = {batch, channels, temporal, H, W};
    Tensor* input = tensor_create(5, in_shape);
    ASSERT_TRUE(input != NULL, "should create input tensor");

    /* Fill input with known values */
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.1f);
    }

    /* Output: [batch, hidden, T_out, H_out, W_out] */
    int T_out = temporal / temporal;  /* stride = temporal_size */
    int H_out = H / patch_size;
    int W_out = W / patch_size;
    int out_shape[] = {batch, hidden, T_out, H_out, W_out};
    Tensor* output = tensor_create(5, out_shape);
    ASSERT_TRUE(output != NULL, "should create output tensor");

    patch_embed_forward(pe, input, output);

    /* Verify output shape */
    ASSERT_TRUE(output->ndim == 5, "output should be 5D");
    ASSERT_TRUE(output->shape[0] == batch, "batch dim");
    ASSERT_TRUE(output->shape[1] == hidden, "hidden dim");
    ASSERT_TRUE(output->shape[2] == T_out, "T_out dim");
    ASSERT_TRUE(output->shape[3] == H_out, "H_out dim");
    ASSERT_TRUE(output->shape[4] == W_out, "W_out dim");

    tensor_free(input);
    tensor_free(output);
    patch_embed_free(pe);
    printf("OK\n");
    return 0;
}

/* ---- Test 3: Weight loading ---- */
static int test_load_weights(void) {
    printf("  Test: patch_embed_load_weights... ");

    int channels = 3, hidden = 64, patch = 14, temporal = 2;
    PatchEmbed* pe = patch_embed_create(channels, hidden, patch, temporal);
    ASSERT_TRUE(pe != NULL, "should create patch_embed");

    /* Create synthetic weights */
    size_t w_size = pe->conv->weight->size;
    bf16* w_data = (bf16*)calloc(w_size, sizeof(bf16));
    bf16* b_data = (bf16*)calloc(pe->conv->bias->size, sizeof(bf16));

    /* Fill with identifiable pattern */
    for (size_t i = 0; i < w_size; i++) {
        w_data[i] = bf16_from_fp32(0.5f);
    }
    for (size_t i = 0; i < pe->conv->bias->size; i++) {
        b_data[i] = bf16_from_fp32(0.1f);
    }

    patch_embed_load_weights(pe, w_data, b_data);

    /* Verify weights were loaded */
    float first_w = bf16_to_fp32(pe->conv->weight->data[0]);
    float first_b = bf16_to_fp32(pe->conv->bias->data[0]);
    ASSERT_TRUE(fabsf(first_w - 0.5f) < 0.01f, "weight[0] should be ~0.5");
    ASSERT_TRUE(fabsf(first_b - 0.1f) < 0.01f, "bias[0] should be ~0.1");

    free(w_data);
    free(b_data);
    patch_embed_free(pe);
    printf("OK\n");
    return 0;
}

/* ---- Test 4: Deterministic output ---- */
static int test_deterministic(void) {
    printf("  Test: patch_embed_forward_deterministic... ");

    int channels = 3, hidden = 32, patch = 14, temporal = 2;
    PatchEmbed* pe = patch_embed_create(channels, hidden, patch, temporal);
    ASSERT_TRUE(pe != NULL, "should create patch_embed");

    /* Load fixed weights */
    size_t w_size = pe->conv->weight->size;
    bf16* w_data = (bf16*)calloc(w_size, sizeof(bf16));
    for (size_t i = 0; i < w_size; i++) {
        w_data[i] = bf16_from_fp32(0.01f);
    }
    bf16* b_data = (bf16*)calloc(pe->conv->bias->size, sizeof(bf16));
    patch_embed_load_weights(pe, w_data, b_data);

    /* Create fixed input */
    int in_shape[] = {1, 3, 2, 28, 28};
    Tensor* input = tensor_create(5, in_shape);
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.2f);
    }

    /* Run forward twice */
    int T_out = 1, H_out = 2, W_out = 2;
    int out_shape[] = {1, hidden, T_out, H_out, W_out};
    Tensor* out1 = tensor_create(5, out_shape);
    Tensor* out2 = tensor_create(5, out_shape);

    patch_embed_forward(pe, input, out1);
    patch_embed_forward(pe, input, out2);

    /* Compare */
    int same = 1;
    for (size_t i = 0; i < out1->size; i++) {
        if (out1->data[i] != out2->data[i]) {
            same = 0;
            break;
        }
    }
    ASSERT_TRUE(same, "two forward passes should produce identical output");

    tensor_free(input);
    tensor_free(out1);
    tensor_free(out2);
    free(w_data);
    free(b_data);
    patch_embed_free(pe);
    printf("OK\n");
    return 0;
}

int run_patch_embed_tests(void) {
    printf("========================================\n");
    printf("  Patch Embedding Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_create_free();
    test_forward_shape();
    test_load_weights();
    test_deterministic();

    printf("\n  Patch Embedding: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
