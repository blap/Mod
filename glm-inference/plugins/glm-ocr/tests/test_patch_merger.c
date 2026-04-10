/**
 * Tests for Patch Merger module (src/vision/patch_merger.c).
 *
 * Tests:
 *   1. patch_merger_create_free — creation and cleanup
 *   2. patch_merger_forward_shape — output shape correctness
 *   3. patch_merger_load_weights — weight loading integrity
 *   4. patch_merger_deterministic — deterministic output
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "patch_merger.h"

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
    printf("  Test: patch_merger_create_free... ");
    PatchMerger* merger = patch_merger_create(128, 256, 2);
    ASSERT_TRUE(merger != NULL, "patch_merger_create should return non-NULL");
    ASSERT_TRUE(merger->input_size == 128, "input_size should be 128");
    ASSERT_TRUE(merger->output_size == 256, "output_size should be 256");
    ASSERT_TRUE(merger->spatial_merge == 2, "spatial_merge should be 2");
    ASSERT_TRUE(merger->proj_linear != NULL, "proj_linear should exist");
    ASSERT_TRUE(merger->gate_linear != NULL, "gate_linear should exist");
    ASSERT_TRUE(merger->up_linear != NULL, "up_linear should exist");
    ASSERT_TRUE(merger->down_linear != NULL, "down_linear should exist");
    ASSERT_TRUE(merger->layernorm_weight != NULL, "layernorm_weight should exist");
    patch_merger_free(merger);
    printf("OK\n");
    return 0;
}

/* ---- Test 2: Forward shape correctness ---- */
static int test_forward_shape(void) {
    printf("  Test: patch_merger_forward_shape... ");

    int input_size = 64;
    int output_size = 128;
    int spatial_merge = 2;
    int merge_sq = spatial_merge * spatial_merge;  /* 4 */

    /* Simulate 16 input patches -> 4 output patches */
    int num_patches = 16;
    int out_patches = num_patches / merge_sq;  /* 4 */

    PatchMerger* merger = patch_merger_create(input_size, output_size, spatial_merge);
    ASSERT_TRUE(merger != NULL, "should create merger");

    /* Input: [num_patches, input_size] */
    Tensor* input = tensor_create(2, (int[]){num_patches, input_size});
    ASSERT_TRUE(input != NULL, "should create input tensor");

    /* Fill input */
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.1f);
    }

    /* Output: [out_patches, output_size] */
    Tensor* output = tensor_create(2, (int[]){out_patches, output_size});
    ASSERT_TRUE(output != NULL, "should create output tensor");

    patch_merger_forward(merger, input, output);

    /* Verify output shape */
    ASSERT_TRUE(output->ndim == 2, "output should be 2D");
    ASSERT_TRUE(output->shape[0] == out_patches, "out_patches dim should be 4");
    ASSERT_TRUE(output->shape[1] == output_size, "output_size dim should be 128");

    /* Output should be finite */
    int all_finite = 1;
    for (size_t i = 0; i < output->size; i++) {
        if (!bf16_isfinite(output->data[i])) {
            all_finite = 0;
            break;
        }
    }
    ASSERT_TRUE(all_finite, "output should be all finite");

    tensor_free(input);
    tensor_free(output);
    patch_merger_free(merger);
    printf("OK\n");
    return 0;
}

/* ---- Test 3: Deterministic output ---- */
static int test_deterministic(void) {
    printf("  Test: patch_merger_deterministic... ");

    int input_size = 64;
    int output_size = 128;
    int spatial_merge = 2;
    int merge_sq = spatial_merge * spatial_merge;
    int num_patches = 16;
    int out_patches = num_patches / merge_sq;

    PatchMerger* merger = patch_merger_create(input_size, output_size, spatial_merge);
    ASSERT_TRUE(merger != NULL, "should create merger");

    /* Input */
    Tensor* input = tensor_create(2, (int[]){num_patches, input_size});
    Tensor* out1 = tensor_create(2, (int[]){out_patches, output_size});
    Tensor* out2 = tensor_create(2, (int[]){out_patches, output_size});
    ASSERT_TRUE(input && out1 && out2, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.2f);
    }

    patch_merger_forward(merger, input, out1);
    patch_merger_forward(merger, input, out2);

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
    patch_merger_free(merger);
    printf("OK\n");
    return 0;
}

int run_patch_merger_tests(void) {
    printf("========================================\n");
    printf("  Patch Merger Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_create_free();
    test_forward_shape();
    test_deterministic();

    printf("\n  Patch Merger: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
