/**
 * Tests for Text Model components (src/text/).
 *
 * Tests:
 *   1. lm_head_create_free — creation and cleanup
 *   2. lm_head_forward_shape — output shape correctness
 *   3. decoder_layer_create_free — creation and cleanup
 *   4. decoder_layer_forward_shape — output shape correctness
 *   5. text_model_create_free — creation and cleanup
 *   6. text_model_forward_shape — output shape correctness
 *   7. text_model_deterministic — deterministic output
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "lm_head.h"
#include "decoder_layer.h"
#include "text_model.h"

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

/* ---- LMHead Tests ---- */
static int test_lm_head_create_free(void) {
    printf("  Test: lm_head_create_free... ");
    LMHead* head = lm_head_create(128, 1000);
    ASSERT_TRUE(head != NULL, "lm_head_create should return non-NULL");
    ASSERT_TRUE(head->hidden_size == 128, "hidden_size should be 128");
    ASSERT_TRUE(head->vocab_size == 1000, "vocab_size should be 1000");
    ASSERT_TRUE(head->linear != NULL, "linear should exist");
    lm_head_free(head);
    printf("OK\n");
    return 0;
}

static int test_lm_head_forward_shape(void) {
    printf("  Test: lm_head_forward_shape... ");
    int hs = 64, vocab = 200, seq = 4;
    LMHead* head = lm_head_create(hs, vocab);
    ASSERT_TRUE(head != NULL, "should create lm_head");

    Tensor* input = tensor_create(2, (int[]){seq, hs});
    Tensor* logits = tensor_create(2, (int[]){seq, vocab});
    ASSERT_TRUE(input && logits, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.1f);
    }

    lm_head_forward(head, input, logits);

    ASSERT_TRUE(logits->ndim == 2, "logits should be 2D");
    ASSERT_TRUE(logits->shape[0] == seq, "seq dim");
    ASSERT_TRUE(logits->shape[1] == vocab, "vocab dim");

    tensor_free(input);
    tensor_free(logits);
    lm_head_free(head);
    printf("OK\n");
    return 0;
}

/* ---- Decoder Layer Tests ---- */
static int test_decoder_layer_create_free(void) {
    printf("  Test: decoder_layer_create_free... ");
    TextDecoderLayer* layer = decoder_layer_create(128, 4, 2, 128, 256, 1e-5f);
    ASSERT_TRUE(layer != NULL, "decoder_layer_create should return non-NULL");
    ASSERT_TRUE(layer->q_proj != NULL, "q_proj should exist");
    ASSERT_TRUE(layer->k_proj != NULL, "k_proj should exist");
    decoder_layer_free(layer);
    printf("OK\n");
    return 0;
}

static int test_decoder_layer_forward_shape(void) {
    printf("  Test: decoder_layer_forward_shape... ");
    int hs = 64, heads = 4, kv = 2, head_dim = 16, isz = 128, seq = 4;
    TextDecoderLayer* layer = decoder_layer_create(hs, heads, kv, head_dim, isz, 1e-5f);
    ASSERT_TRUE(layer != NULL, "should create layer");

    Tensor* input = tensor_create(2, (int[]){seq, hs});
    Tensor* output = tensor_create(2, (int[]){seq, hs});
    ASSERT_TRUE(input && output, "should create tensors");

    for (size_t i = 0; i < input->size; i++) {
        input->data[i] = bf16_from_fp32(0.1f);
    }

    decoder_layer_forward(layer, input, NULL, NULL, seq, output, NULL, 0, 0);

    ASSERT_TRUE(output->ndim == 2, "output should be 2D");
    ASSERT_TRUE(output->shape[0] == seq, "seq dim");
    ASSERT_TRUE(output->shape[1] == hs, "hs dim");

    int all_finite = 1;
    for (size_t i = 0; i < output->size; i++) {
        if (!bf16_isfinite(output->data[i])) { all_finite = 0; break; }
    }
    ASSERT_TRUE(all_finite, "output should be finite");

    tensor_free(input);
    tensor_free(output);
    decoder_layer_free(layer);
    printf("OK\n");
    return 0;
}

/* ---- TextModel Tests ---- */
static int test_text_model_create_free(void) {
    printf("  Test: text_model_create_free... ");
    int mrope[] = {8, 12, 12};
    TextModel* model = text_model_create(1000, 128, 2, 4, 2, 256, mrope, 10000.0f, 1e-5f);
    ASSERT_TRUE(model != NULL, "text_model_create should return non-NULL");
    ASSERT_TRUE(model->vocab_size == 1000, "vocab_size should be 1000");
    ASSERT_TRUE(model->hidden_size == 128, "hidden_size should be 128");
    ASSERT_TRUE(model->num_layers == 2, "num_layers should be 2");
    ASSERT_TRUE(model->embed_tokens != NULL, "embed_tokens should exist");
    ASSERT_TRUE(model->layers[0] != NULL, "layers[0] should exist");
    ASSERT_TRUE(model->lm_head != NULL, "lm_head should exist");
    text_model_free(model);
    printf("OK\n");
    return 0;
}

static int test_text_model_forward_shape(void) {
    printf("  Test: text_model_forward_shape... ");
    int vocab = 500, hs = 64, num_layers = 1, heads = 4, kv = 2, isz = 128;
    int seq = 4;
    int mrope[] = {8, 12, 12};

    TextModel* model = text_model_create(vocab, hs, num_layers, heads, kv, isz, mrope, 10000.0f, 1e-5f);
    ASSERT_TRUE(model != NULL, "should create model");

    /* Fill embedding table with small values */
    for (size_t i = 0; i < model->embed_tokens->size; i++) {
        model->embed_tokens->data[i] = bf16_from_fp32(0.01f);
    }

    int input_ids[] = {0, 1, 2, 3};
    Tensor* logits = tensor_create(2, (int[]){seq, vocab});
    ASSERT_TRUE(logits != NULL, "should create logits");

    text_model_forward(model, input_ids, seq, logits, NULL, NULL, 0);

    ASSERT_TRUE(logits->ndim == 2, "logits should be 2D");
    ASSERT_TRUE(logits->shape[0] == seq, "seq dim");
    ASSERT_TRUE(logits->shape[1] == vocab, "vocab dim");

    tensor_free(logits);
    text_model_free(model);
    printf("OK\n");
    return 0;
}

static int test_text_model_deterministic(void) {
    printf("  Test: text_model_deterministic... ");
    int vocab = 200, hs = 64, num_layers = 1, heads = 4, kv = 2, isz = 128;
    int seq = 4;
    int mrope[] = {8, 12, 12};

    TextModel* model = text_model_create(vocab, hs, num_layers, heads, kv, isz, mrope, 10000.0f, 1e-5f);
    ASSERT_TRUE(model != NULL, "should create model");

    for (size_t i = 0; i < model->embed_tokens->size; i++) {
        model->embed_tokens->data[i] = bf16_from_fp32(0.02f);
    }

    int input_ids[] = {0, 1, 2, 3};
    Tensor* logits1 = tensor_create(2, (int[]){seq, vocab});
    Tensor* logits2 = tensor_create(2, (int[]){seq, vocab});

    text_model_forward(model, input_ids, seq, logits1, NULL, NULL, 0);
    text_model_forward(model, input_ids, seq, logits2, NULL, NULL, 0);

    int same = 1;
    for (size_t i = 0; i < logits1->size; i++) {
        if (logits1->data[i] != logits2->data[i]) { same = 0; break; }
    }
    ASSERT_TRUE(same, "two forward passes should produce identical logits");

    tensor_free(logits1);
    tensor_free(logits2);
    text_model_free(model);
    printf("OK\n");
    return 0;
}

int run_text_model_tests(void) {
    printf("========================================\n");
    printf("  Text Model Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_lm_head_create_free();
    test_lm_head_forward_shape();
    test_decoder_layer_create_free();
    test_decoder_layer_forward_shape();
    test_text_model_create_free();
    test_text_model_forward_shape();
    test_text_model_deterministic();

    printf("\n  Text Model: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
