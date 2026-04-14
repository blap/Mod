/**
 * Tests for Text Decoder Layer (src/text/decoder_layer.c).
 *
 * Tests:
 *   1. decoder_layer_create_free — creation and cleanup
 *   2. decoder_layer_forward_shape — output shape correctness
 *   3. decoder_layer_forward_finite — output values are finite
 *   4. decoder_layer_deterministic — deterministic output
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "decoder_layer.h"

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
    printf("  Test: decoder_layer_create_free... ");
    TextDecoderLayer* layer = decoder_layer_create(256, 8, 4, 128, 512, 1e-5f);
    ASSERT_TRUE(layer != NULL, "decoder_layer_create should return non-NULL");
    ASSERT_TRUE(layer->hidden_size == 256, "hidden_size should be 256");
    ASSERT_TRUE(layer->num_heads == 8, "num_heads should be 8");
    ASSERT_TRUE(layer->num_kv_heads == 4, "num_kv_heads should be 4");
    ASSERT_TRUE(layer->head_dim == 32, "head_dim should be 32 (256/8)");
    ASSERT_TRUE(layer->intermediate_size == 512, "intermediate_size should be 512");
    ASSERT_TRUE(layer->q_proj != NULL, "q_proj should exist");
    ASSERT_TRUE(layer->k_proj != NULL, "k_proj should exist");
    ASSERT_TRUE(layer->v_proj != NULL, "v_proj should exist");
    ASSERT_TRUE(layer->o_proj != NULL, "o_proj should exist");
    ASSERT_TRUE(layer->gate_up_proj != NULL, "gate_up_proj should exist");
    ASSERT_TRUE(layer->down_proj != NULL, "down_proj should exist");
    decoder_layer_free(layer);
    printf("OK\n");
    return 0;
}

/* ---- Test 2: Forward shape correctness ---- */
static int test_forward_shape(void) {
    printf("  Test: decoder_layer_forward_shape... ");

    int hs = 128, num_heads = 4, num_kv = 2, head_dim = 32, isz = 256;
    int seq_len = 8;

    TextDecoderLayer* layer = decoder_layer_create(hs, num_heads, num_kv, head_dim, isz, 1e-5f);
    ASSERT_TRUE(layer != NULL, "should create layer");

    Tensor* input = tensor_create(2, (int[]){seq_len, hs});
    Tensor* output = tensor_create(2, (int[]){seq_len, hs});
    ASSERT_TRUE(input && output, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.1f);
    }

    decoder_layer_forward(layer, input, NULL, NULL, seq_len, output, NULL, 0, 0);

    ASSERT_TRUE(output->ndim == 2, "output should be 2D");
    ASSERT_TRUE(output->shape[0] == seq_len, "seq_len dim");
    ASSERT_TRUE(output->shape[1] == hs, "hidden_size dim");

    tensor_free(input);
    tensor_free(output);
    decoder_layer_free(layer);
    printf("OK\n");
    return 0;
}

/* ---- Test 3: Output finite ---- */
static int test_output_finite(void) {
    printf("  Test: decoder_layer_output_finite... ");

    int hs = 128, num_heads = 4, num_kv = 2, head_dim = 32, isz = 256;
    int seq_len = 8;

    TextDecoderLayer* layer = decoder_layer_create(hs, num_heads, num_kv, head_dim, isz, 1e-5f);
    ASSERT_TRUE(layer != NULL, "should create layer");

    Tensor* input = tensor_create(2, (int[]){seq_len, hs});
    Tensor* output = tensor_create(2, (int[]){seq_len, hs});
    ASSERT_TRUE(input && output, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.2f);
    }

    decoder_layer_forward(layer, input, NULL, NULL, seq_len, output, NULL, 0, 0);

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
    decoder_layer_free(layer);
    printf("OK\n");
    return 0;
}

/* ---- Test 4: Deterministic output ---- */
static int test_deterministic(void) {
    printf("  Test: decoder_layer_deterministic... ");

    int hs = 128, num_heads = 4, num_kv = 2, head_dim = 32, isz = 256;
    int seq_len = 8;

    TextDecoderLayer* layer = decoder_layer_create(hs, num_heads, num_kv, head_dim, isz, 1e-5f);
    ASSERT_TRUE(layer != NULL, "should create layer");

    Tensor* input = tensor_create(2, (int[]){seq_len, hs});
    Tensor* out1 = tensor_create(2, (int[]){seq_len, hs});
    Tensor* out2 = tensor_create(2, (int[]){seq_len, hs});
    ASSERT_TRUE(input && out1 && out2, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.15f);
    }

    decoder_layer_forward(layer, input, NULL, NULL, seq_len, out1, NULL, 0, 0);
    decoder_layer_forward(layer, input, NULL, NULL, seq_len, out2, NULL, 0, 0);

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
    decoder_layer_free(layer);
    printf("OK\n");
    return 0;
}

int run_decoder_layer_tests(void) {
    printf("========================================\n");
    printf("  Decoder Layer Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_create_free();
    test_forward_shape();
    test_output_finite();
    test_deterministic();

    printf("\n  Decoder Layer: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
