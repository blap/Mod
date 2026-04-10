/**
 * Tests for Vision Model (src/vision/vision_model.c).
 *
 * Tests:
 *   1. vision_model_create_free — creation and cleanup
 *   2. vision_model_forward_shape — output shape correctness
 *   3. vision_model_deterministic — deterministic output
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "vision_model.h"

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
    printf("  Test: vision_model_create_free... ");

    /* Small config for test speed: 2 blocks, hidden=64, 4 heads */
    VisionModel* model = vision_model_create(64, 2, 4, 128, 96, 28, 14, 2, 1e-5f);
    ASSERT_TRUE(model != NULL, "vision_model_create should return non-NULL");
    ASSERT_TRUE(model->hidden_size == 64, "hidden_size should be 64");
    ASSERT_TRUE(model->depth == 2, "depth should be 2");
    ASSERT_TRUE(model->num_heads == 4, "num_heads should be 4");
    ASSERT_TRUE(model->patch_embed != NULL, "patch_embed should exist");
    ASSERT_TRUE(model->blocks[0] != NULL, "block[0] should exist");
    ASSERT_TRUE(model->blocks[1] != NULL, "block[1] should exist");
    ASSERT_TRUE(model->post_layernorm_weight != NULL, "post_layernorm should exist");
    ASSERT_TRUE(model->patch_merger != NULL, "patch_merger should exist");
    vision_model_free(model);
    printf("OK\n");
    return 0;
}

/* ---- Test 2: Forward shape correctness ---- */
static int test_forward_shape(void) {
    printf("  Test: vision_model_forward_shape... ");

    /* Small: image=28, patch=14 => H_out=2, W_out=2, T_out=1 => patches=4 */
    /* After merge (2x2): out_patches = 4/4 = 1 */
    int batch = 1;
    int channels = 3;
    int image_size = 28;
    int patch_size = 14;
    int hidden = 64;
    int depth = 1;  /* minimal for test speed */
    int num_heads = 4;
    int intermediate = 128;
    int out_hidden = 96;
    int spatial_merge = 2;

    VisionModel* model = vision_model_create(
        hidden, depth, num_heads, intermediate,
        out_hidden, image_size, patch_size, spatial_merge, 1e-5f
    );
    ASSERT_TRUE(model != NULL, "should create model");

    /* Input: [batch, channels, temporal, H, W] = [1, 3, 2, 28, 28] */
    int in_shape[] = {batch, channels, 2, image_size, image_size};
    Tensor* input = tensor_create(5, in_shape);
    ASSERT_TRUE(input != NULL, "should create input tensor");

    /* Fill with small values */
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.05f);
    }

    /* Output: expected merged patches */
    int T_out = 1, H_out = image_size / patch_size, W_out = image_size / patch_size;
    int total_patches = T_out * H_out * W_out;  /* 4 */
    int out_patches = total_patches / (spatial_merge * spatial_merge);  /* 1 */

    Tensor* output = tensor_create(2, (int[]){out_patches, out_hidden});
    ASSERT_TRUE(output != NULL, "should create output tensor");

    vision_model_forward(model, input, output);

    /* Verify output */
    ASSERT_TRUE(output->ndim == 2, "output should be 2D");
    ASSERT_TRUE(output->shape[0] == out_patches, "out_patches dim");
    ASSERT_TRUE(output->shape[1] == out_hidden, "out_hidden dim");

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
    vision_model_free(model);
    printf("OK\n");
    return 0;
}

/* ---- Test 3: Deterministic output ---- */
static int test_deterministic(void) {
    printf("  Test: vision_model_deterministic... ");

    int batch = 1;
    int image_size = 28;
    int patch_size = 14;
    int hidden = 64;
    int depth = 1;
    int num_heads = 4;
    int intermediate = 128;
    int out_hidden = 96;
    int spatial_merge = 2;
    int T_out = 1, H_out = 2, W_out = 2;
    int total_patches = T_out * H_out * W_out;
    int out_patches = total_patches / (spatial_merge * spatial_merge);

    VisionModel* model = vision_model_create(
        hidden, depth, num_heads, intermediate,
        out_hidden, image_size, patch_size, spatial_merge, 1e-5f
    );
    ASSERT_TRUE(model != NULL, "should create model");

    /* Input */
    int in_shape[] = {batch, 3, 2, image_size, image_size};
    Tensor* input = tensor_create(5, in_shape);
    Tensor* out1 = tensor_create(2, (int[]){out_patches, out_hidden});
    Tensor* out2 = tensor_create(2, (int[]){out_patches, out_hidden});
    ASSERT_TRUE(input && out1 && out2, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.1f);
    }

    vision_model_forward(model, input, out1);
    vision_model_forward(model, input, out2);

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
    vision_model_free(model);
    printf("OK\n");
    return 0;
}

int run_vision_model_tests(void) {
    printf("========================================\n");
    printf("  Vision Model Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_create_free();
    test_forward_shape();
    test_deterministic();

    printf("\n  Vision Model: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
