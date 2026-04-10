/**
 * Tests for Vision Block module (src/vision/vision_block.c).
 *
 * Tests:
 *   1. vision_block_create_free — creation and cleanup
 *   2. vision_block_forward_shape — output shape correctness
 *   3. vision_block_forward_residual — residual connection preserves magnitude
 *   4. vision_block_load_weights — weight loading integrity
 *   5. vision_block_deterministic — deterministic output
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "vision_block.h"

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
    printf("  Test: vision_block_create_free... ");
    VisionBlock* block = vision_block_create(128, 4, 256, 1, 1e-5f);
    ASSERT_TRUE(block != NULL, "vision_block_create should return non-NULL");
    ASSERT_TRUE(block->hidden_size == 128, "hidden_size should be 128");
    ASSERT_TRUE(block->num_heads == 4, "num_heads should be 4");
    ASSERT_TRUE(block->head_dim == 32, "head_dim should be 32 (128/4)");
    ASSERT_TRUE(block->intermediate_size == 256, "intermediate_size should be 256");
    ASSERT_TRUE(block->qkv_fused != NULL, "qkv_fused should exist");
    ASSERT_TRUE(block->attn_proj != NULL, "attn_proj should exist");
    ASSERT_TRUE(block->mlp_gate != NULL, "mlp_gate should exist");
    ASSERT_TRUE(block->mlp_up != NULL, "mlp_up should exist");
    ASSERT_TRUE(block->mlp_down != NULL, "mlp_down should exist");
    vision_block_free(block);
    printf("OK\n");
    return 0;
}

/* ---- Test 2: Forward shape correctness ---- */
static int test_forward_shape(void) {
    printf("  Test: vision_block_forward_shape... ");

    int hs = 64, num_heads = 4, isz = 128;
    int seq_len = 16;

    VisionBlock* block = vision_block_create(hs, num_heads, isz, 1, 1e-5f);
    ASSERT_TRUE(block != NULL, "should create block");

    /* Input: [seq_len, hidden_size] */
    Tensor* input = tensor_create(2, (int[]){seq_len, hs});
    Tensor* output = tensor_create(2, (int[]){seq_len, hs});
    ASSERT_TRUE(input != NULL && output != NULL, "should create tensors");

    /* Fill input */
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.1f);
    }

    vision_block_forward(block, input, NULL, seq_len, output);

    /* Verify output shape */
    ASSERT_TRUE(output->ndim == 2, "output should be 2D");
    ASSERT_TRUE(output->shape[0] == seq_len, "seq_len dim");
    ASSERT_TRUE(output->shape[1] == hs, "hidden_size dim");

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
    vision_block_free(block);
    printf("OK\n");
    return 0;
}

/* ---- Test 3: Residual connection — output magnitude close to input + transform ---- */
static int test_residual(void) {
    printf("  Test: vision_block_residual... ");

    int hs = 64, num_heads = 4, isz = 128;
    int seq_len = 8;

    VisionBlock* block = vision_block_create(hs, num_heads, isz, 1, 1e-5f);
    ASSERT_TRUE(block != NULL, "should create block");

    Tensor* input = tensor_create(2, (int[]){seq_len, hs});
    Tensor* output = tensor_create(2, (int[]){seq_len, hs});
    ASSERT_TRUE(input && output, "should create tensors");

    /* Fixed input */
    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.5f);
    }

    vision_block_forward(block, input, NULL, seq_len, output);

    /* With identity init weights, residual should preserve magnitude range */
    float max_out = -1e9f;
    for (size_t i = 0; i < output->size; i++) {
        float v = bf16_to_fp32(output->data[i]);
        if (v > max_out) max_out = v;
    }
    /* Should not explode — reasonable bound */
    ASSERT_TRUE(max_out < 100.0f, "output should not explode");

    tensor_free(input);
    tensor_free(output);
    vision_block_free(block);
    printf("OK\n");
    return 0;
}

/* ---- Test 4: Weight loading ---- */
static int test_load_weights(void) {
    printf("  Test: vision_block_load_weights... ");

    int hs = 64, num_heads = 4, isz = 128;
    VisionBlock* block = vision_block_create(hs, num_heads, isz, 1, 1e-5f);
    ASSERT_TRUE(block != NULL, "should create block");

    /* Create synthetic weights */
    size_t qkv_w_size = block->qkv_fused->weight->size;
    bf16* qkv_w = (bf16*)calloc(qkv_w_size, sizeof(bf16));
    bf16* qkv_b = (bf16*)calloc(block->qkv_fused->bias->size, sizeof(bf16));
    bf16* proj_w = (bf16*)calloc(block->attn_proj->weight->size, sizeof(bf16));
    bf16* proj_b = (bf16*)calloc(block->attn_proj->bias->size, sizeof(bf16));
    bf16* q_rms = (bf16*)calloc(hs, sizeof(bf16));
    bf16* k_rms = (bf16*)calloc(hs, sizeof(bf16));
    bf16* norm1 = (bf16*)calloc(hs, sizeof(bf16));
    bf16* norm2 = (bf16*)calloc(hs, sizeof(bf16));
    bf16* mlp_gate_w = (bf16*)calloc(block->mlp_gate->weight->size, sizeof(bf16));
    bf16* mlp_gate_b = (bf16*)calloc(block->mlp_gate->bias->size, sizeof(bf16));
    bf16* mlp_up_w = (bf16*)calloc(block->mlp_up->weight->size, sizeof(bf16));
    bf16* mlp_up_b = (bf16*)calloc(block->mlp_up->bias->size, sizeof(bf16));
    bf16* mlp_down_w = (bf16*)calloc(block->mlp_down->weight->size, sizeof(bf16));
    bf16* mlp_down_b = (bf16*)calloc(block->mlp_down->bias->size, sizeof(bf16));

    /* Fill with pattern */
    for (size_t i = 0; i < qkv_w_size; i++) qkv_w[i] = bf16_from_fp32(0.01f);
    for (size_t i = 0; i < block->qkv_fused->bias->size; i++) qkv_b[i] = bf16_from_fp32(0.1f);

    vision_block_load_weights(block, qkv_w, qkv_b, proj_w, proj_b,
                              q_rms, k_rms, norm1, norm2,
                              mlp_gate_w, mlp_gate_b, mlp_up_w, mlp_up_b,
                              mlp_down_w, mlp_down_b);

    /* Verify */
    float first_qkv_w = bf16_to_fp32(block->qkv_fused->weight->data[0]);
    float first_qkv_b = bf16_to_fp32(block->qkv_fused->bias->data[0]);
    ASSERT_TRUE(fabsf(first_qkv_w - 0.01f) < 0.001f, "qkv weight[0] should be ~0.01");
    ASSERT_TRUE(fabsf(first_qkv_b - 0.1f) < 0.001f, "qkv bias[0] should be ~0.1");

    free(qkv_w); free(qkv_b); free(proj_w); free(proj_b);
    free(q_rms); free(k_rms); free(norm1); free(norm2);
    free(mlp_gate_w); free(mlp_gate_b); free(mlp_up_w); free(mlp_up_b);
    free(mlp_down_w); free(mlp_down_b);
    vision_block_free(block);
    printf("OK\n");
    return 0;
}

/* ---- Test 5: Deterministic output ---- */
static int test_deterministic(void) {
    printf("  Test: vision_block_deterministic... ");

    int hs = 64, num_heads = 4, isz = 128;
    int seq_len = 8;

    VisionBlock* block = vision_block_create(hs, num_heads, isz, 1, 1e-5f);
    ASSERT_TRUE(block != NULL, "should create block");

    Tensor* input = tensor_create(2, (int[]){seq_len, hs});
    Tensor* out1 = tensor_create(2, (int[]){seq_len, hs});
    Tensor* out2 = tensor_create(2, (int[]){seq_len, hs});
    ASSERT_TRUE(input && out1 && out2, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.3f);
    }

    vision_block_forward(block, input, NULL, seq_len, out1);
    vision_block_forward(block, input, NULL, seq_len, out2);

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
    vision_block_free(block);
    printf("OK\n");
    return 0;
}

int run_vision_block_tests(void) {
    printf("========================================\n");
    printf("  Vision Block Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_create_free();
    test_forward_shape();
    test_residual();
    test_load_weights();
    test_deterministic();

    printf("\n  Vision Block: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
