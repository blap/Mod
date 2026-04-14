/**
 * Tests for KV Cache integration in generation pipeline.
 *
 * TDD: These tests are written FIRST and will fail until implementation is complete.
 *
 * Tests:
 *   1. test_kv_cache_append_get — validates append and retrieve K/V
 *   2. test_decoder_layer_with_cache — layer forward with cache == without cache (same output)
 *   3. test_incremental_vs_full_match — incremental token == full sequence token
 *   4. test_generation_multi_token — generates 5 tokens sequentially with cache
 *   5. test_generation_e2e — plugin infer with 10 tokens
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "kv_cache.h"
#include "sampler.h"
#include "../text/decoder_layer.h"
#include "../text/text_model.h"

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

#define ASSERT_FLOAT_NEAR(a, b, eps, msg) do { \
    tests_run++; \
    if (fabsf((a) - (b)) > (eps)) { \
        printf("  FAIL: %s (line %d): expected %f, got %f\n", msg, __LINE__, (float)(b), (float)(a)); \
    } else { \
        tests_passed++; \
    } \
} while(0)

/* ============================================================================
 * Test 1: KV Cache Append & Get
 * ============================================================================ */
static int test_kv_cache_append_get(void) {
    printf("  Test: test_kv_cache_append_get... ");

    int num_layers = 2, max_seq = 64, num_kv = 8, head_dim = 128;
    KVCache* cache = kv_cache_create(num_layers, max_seq, num_kv, head_dim);
    ASSERT_TRUE(cache != NULL, "kv_cache_create should return non-NULL");
    ASSERT_TRUE(cache->current_len == 0, "current_len should start at 0");

    int kv_size = num_kv * head_dim;
    bf16* k_data = (bf16*)calloc(kv_size, sizeof(bf16));
    bf16* v_data = (bf16*)calloc(kv_size, sizeof(bf16));

    /* Fill with identifiable pattern */
    for (int i = 0; i < kv_size; i++) {
        k_data[i] = bf16_from_fp32(0.5f + i * 0.001f);
        v_data[i] = bf16_from_fp32(0.6f + i * 0.001f);
    }

    /* Append to layer 0 */
    kv_cache_append(cache, 0, k_data, v_data, 0);
    ASSERT_TRUE(cache->current_len == 1, "current_len should be 1 after append");

    /* Verify stored values */
    const Tensor* k = kv_cache_get_k(cache, 0);
    const Tensor* v = kv_cache_get_v(cache, 0);
    ASSERT_TRUE(k != NULL, "k cache should be non-NULL");
    ASSERT_TRUE(v != NULL, "v cache should be non-NULL");

    /* Check first stored value */
    float stored_k0 = bf16_to_fp32(k->data[0]);
    ASSERT_FLOAT_NEAR(stored_k0, 0.5f, 0.01f, "first k value should be ~0.5");

    float stored_v0 = bf16_to_fp32(v->data[0]);
    ASSERT_FLOAT_NEAR(stored_v0, 0.6f, 0.01f, "first v value should be ~0.6");

    /* Append second token to layer 0 (updates current_len) */
    for (int i = 0; i < kv_size; i++) {
        k_data[i] = bf16_from_fp32(0.7f);
        v_data[i] = bf16_from_fp32(0.8f);
    }
    kv_cache_append(cache, 0, k_data, v_data, 1);
    ASSERT_TRUE(cache->current_len == 2, "current_len should be 2 after second append");

    /* Also append to layer 1 at same position */
    kv_cache_append(cache, 1, k_data, v_data, 1);

    /* Layer 1 should have new values at pos 1 */
    const Tensor* k_l1 = kv_cache_get_k(cache, 1);
    float k_l1_pos1 = bf16_to_fp32(k_l1->data[kv_size]);
    ASSERT_FLOAT_NEAR(k_l1_pos1, 0.7f, 0.01f, "layer 1 pos 1 should be ~0.7");

    free(k_data);
    free(v_data);
    kv_cache_free(cache);
    printf("OK\n");
    return 0;
}

/* ============================================================================
 * Test 2: Decoder Layer with Cache — output matches prefill mode
 * ============================================================================
 * When we run a single token through a layer with KV cache (is_incremental=1),
 * the output hidden state should match running the same token through the layer
 * without cache (is_incremental=0, kv_cache=NULL) for seq_len=1.
 */
static int test_decoder_layer_with_cache(void) {
    printf("  Test: test_decoder_layer_with_cache... ");

    int hidden_size = 1536;
    int num_heads = 16;
    int num_kv_heads = 8;
    int intermediate_size = 4608;
    float rms_norm_eps = 1e-05f;
    int head_dim = hidden_size / num_heads; /* 96 — note: actual model uses 128 */

    TextDecoderLayer* layer = decoder_layer_create(hidden_size, num_heads, num_kv_heads,
                                                     head_dim, intermediate_size, rms_norm_eps);
    ASSERT_TRUE(layer != NULL, "decoder_layer_create should succeed");

    /* Initialize weights to 1.0 for deterministic output */
    for (int i = 0; i < hidden_size; i++) {
        layer->input_layernorm_weight[i] = bf16_from_fp32(1.0f);
        layer->post_self_attn_layernorm_weight[i] = bf16_from_fp32(1.0f);
        layer->post_attention_layernorm_weight[i] = bf16_from_fp32(1.0f);
        layer->post_mlp_layernorm_weight[i] = bf16_from_fp32(1.0f);
    }

    /* Create a single-token input */
    int seq_len = 1;
    bf16* input_data = (bf16*)calloc((size_t)seq_len * hidden_size, sizeof(bf16));
    bf16* out_prefill = (bf16*)calloc((size_t)seq_len * hidden_size, sizeof(bf16));
    bf16* out_incremental = (bf16*)calloc((size_t)seq_len * hidden_size, sizeof(bf16));

    /* Fill input with known pattern */
    for (int i = 0; i < hidden_size; i++) {
        input_data[i] = bf16_from_fp32(0.1f + i * 0.0001f);
    }

    Tensor input_tensor;
    input_tensor.data = input_data;
    input_tensor.shape = (int[]){seq_len, hidden_size};
    input_tensor.ndim = 2;
    input_tensor.size = (size_t)seq_len * hidden_size;
    input_tensor.owns_data = 0;
    input_tensor.strides = NULL;

    Tensor out_prefill_tensor;
    out_prefill_tensor.data = out_prefill;
    out_prefill_tensor.shape = (int[]){seq_len, hidden_size};
    out_prefill_tensor.ndim = 2;
    out_prefill_tensor.size = (size_t)seq_len * hidden_size;
    out_prefill_tensor.owns_data = 0;
    out_prefill_tensor.strides = NULL;

    Tensor out_incr_tensor;
    out_incr_tensor.data = out_incremental;
    out_incr_tensor.shape = (int[]){seq_len, hidden_size};
    out_incr_tensor.ndim = 2;
    out_incr_tensor.size = (size_t)seq_len * hidden_size;
    out_incr_tensor.owns_data = 0;
    out_incr_tensor.strides = NULL;

    /* Run without cache (prefill mode) */
    decoder_layer_forward(layer, &input_tensor, NULL, NULL, seq_len, &out_prefill_tensor, NULL, 0, 0);

    /* Run with cache (incremental mode) — cache starts empty, so first token should match prefill */
    KVCache* cache = kv_cache_create(1, 16, num_kv_heads, head_dim);
    decoder_layer_forward(layer, &input_tensor, NULL, NULL, seq_len, &out_incr_tensor, cache, 0, 1);

    /* Compare outputs: they should be identical */
    int match = 1;
    int max_diff_count = 0;
    for (int i = 0; i < hidden_size; i++) {
        float a = bf16_to_fp32(out_prefill[i]);
        float b = bf16_to_fp32(out_incremental[i]);
        if (fabsf(a - b) > 0.01f) {
            match = 0;
            max_diff_count++;
        }
    }
    ASSERT_TRUE(match == 1, "incremental output should match prefill output for first token");

    /* Verify cache was populated */
    ASSERT_TRUE(cache->current_len == 1, "cache should have 1 token after incremental forward");

    free(input_data);
    free(out_prefill);
    free(out_incremental);
    kv_cache_free(cache);
    decoder_layer_free(layer);
    printf("OK\n");
    return 0;
}

/* ============================================================================
 * Test 3: Incremental vs Full Match
 * ============================================================================
 * Generate token at position N using incremental mode (cache has 0..N-1).
 * Generate token at position N using full sequence mode (no cache, all tokens 0..N).
 * The resulting logits for position N should match.
 */
static int test_incremental_vs_full_match(void) {
    printf("  Test: test_incremental_vs_full_match... ");

    int vocab_size = 1000;  /* small vocab for test */
    int hidden_size = 256;   /* small hidden for speed */
    int num_layers = 1;
    int num_heads = 4;
    int num_kv_heads = 2;
    int intermediate_size = 512;
    int mrope[] = {16, 24, 24};
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-05f;
    int head_dim = hidden_size / num_heads; /* 64 */

    TextModel* model = text_model_create(vocab_size, hidden_size, num_layers,
                                          num_heads, num_kv_heads, intermediate_size,
                                          mrope, rope_theta, rms_norm_eps);
    ASSERT_TRUE(model != NULL, "text_model_create should succeed");

    /* Initialize embedding and layer weights to small random-ish values */
    for (size_t i = 0; i < model->embed_tokens->size; i++) {
        model->embed_tokens->data[i] = bf16_from_fp32(((float)(i % 100) - 50.0f) * 0.01f);
    }
    for (int l = 0; l < num_layers; l++) {
        TextDecoderLayer* layer = model->layers[l];
        for (int i = 0; i < hidden_size; i++) {
            layer->input_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_self_attn_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_attention_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_mlp_layernorm_weight[i] = bf16_from_fp32(1.0f);
        }
    }

    /* Create KV Cache */
    KVCache* kv_cache = kv_cache_create(num_layers, 64, num_kv_heads, head_dim);
    ASSERT_TRUE(kv_cache != NULL, "kv_cache_create should succeed");

    /* Input: 3 tokens */
    int input_ids[] = {10, 20, 30};
    int seq_len = 3;

    /* --- Full sequence forward (no cache) --- */
    Tensor* logits_full = tensor_create(2, (int[]){seq_len, vocab_size});
    text_model_forward(model, input_ids, seq_len, logits_full, NULL, NULL, 0);

    /* --- Incremental forward (with cache) --- */
    /* Step 1: token 0 */
    Tensor* logits_0 = tensor_create(2, (int[]){1, vocab_size});
    text_model_forward(model, input_ids, 1, logits_0, NULL, kv_cache, 1);

    /* Step 2: token 1 */
    Tensor* logits_1 = tensor_create(2, (int[]){1, vocab_size});
    text_model_forward(model, &input_ids[1], 1, logits_1, NULL, kv_cache, 1);

    /* Step 3: token 2 */
    Tensor* logits_2 = tensor_create(2, (int[]){1, vocab_size});
    text_model_forward(model, &input_ids[2], 1, logits_2, NULL, kv_cache, 1);

    /* Compare logits for position 2 (last token) */
    /* Full: logits_full at position 2 = logits_full->data[2 * vocab_size + v] */
    /* Incremental: logits_2->data[v] */
    int match = 1;
    for (int v = 0; v < vocab_size; v++) {
        float a = bf16_to_fp32(logits_full->data[2 * vocab_size + v]);
        float b = bf16_to_fp32(logits_2->data[v]);
        if (fabsf(a - b) > 0.1f) {  /* generous tolerance for bf16 */
            match = 0;
            break;
        }
    }
    ASSERT_TRUE(match == 1, "incremental logits should match full sequence logits for last position");

    tensor_free(logits_full);
    tensor_free(logits_0);
    tensor_free(logits_1);
    tensor_free(logits_2);
    kv_cache_free(kv_cache);
    text_model_free(model);
    printf("OK\n");
    return 0;
}

/* ============================================================================
 * Test 4: Multi-Token Generation with Cache
 * ============================================================================
 * Generate 5 tokens sequentially using KV cache. Each step uses incremental mode.
 * Verify that each step produces a valid token and cache grows correctly.
 */
static int test_generation_multi_token(void) {
    printf("  Test: test_generation_multi_token... ");

    int vocab_size = 500;
    int hidden_size = 256;
    int num_layers = 1;
    int num_heads = 4;
    int num_kv_heads = 2;
    int intermediate_size = 512;
    int mrope[] = {16, 24, 24};
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-05f;
    int head_dim = hidden_size / num_heads;

    TextModel* model = text_model_create(vocab_size, hidden_size, num_layers,
                                          num_heads, num_kv_heads, intermediate_size,
                                          mrope, rope_theta, rms_norm_eps);
    ASSERT_TRUE(model != NULL, "text_model_create should succeed");

    /* Init weights */
    for (size_t i = 0; i < model->embed_tokens->size; i++) {
        model->embed_tokens->data[i] = bf16_from_fp32(((float)(i % 100) - 50.0f) * 0.01f);
    }
    for (int l = 0; l < num_layers; l++) {
        TextDecoderLayer* layer = model->layers[l];
        for (int i = 0; i < hidden_size; i++) {
            layer->input_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_self_attn_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_attention_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_mlp_layernorm_weight[i] = bf16_from_fp32(1.0f);
        }
    }

    KVCache* kv_cache = kv_cache_create(num_layers, 64, num_kv_heads, head_dim);
    ASSERT_TRUE(kv_cache != NULL, "kv_cache_create should succeed");

    int num_tokens = 5;
    int* generated = (int*)calloc(num_tokens, sizeof(int));
    float* logits_fp32 = (float*)calloc(vocab_size, sizeof(float));
    Tensor* logits = tensor_create(2, (int[]){1, vocab_size});

    /* Generate all tokens incrementally (no prefill) */
    int input_id = 50;
    for (int step = 0; step < num_tokens; step++) {
        text_model_forward(model, &input_id, 1, logits, NULL, kv_cache, 1);

        for (int v = 0; v < vocab_size; v++) {
            logits_fp32[v] = bf16_to_fp32(logits->data[v]);
        }
        int next_token = sampler_greedy(logits_fp32, vocab_size);
        generated[step] = next_token;
        ASSERT_TRUE(generated[step] >= 0 && generated[step] < vocab_size,
                     "incremental token should be valid");

        /* Use generated token as next input */
        input_id = next_token;
    }

    /* Verify cache has all tokens */
    ASSERT_TRUE(kv_cache->current_len == num_tokens,
                 "cache should have all generated tokens");

    free(generated);
    free(logits_fp32);
    tensor_free(logits);
    kv_cache_free(kv_cache);
    text_model_free(model);
    printf("OK\n");
    return 0;
}

/* ============================================================================
 * Test 5: End-to-End Generation (simulated plugin infer)
 * ============================================================================
 * Simulates plugin inference loop with 10 tokens using full KV cache pipeline.
 * This tests the complete integration: prefill -> incremental loop -> sampling.
 */
static int test_generation_e2e(void) {
    printf("  Test: test_generation_e2e... ");

    /* Use a smaller model for reasonable test time */
    int vocab_size = 500;
    int hidden_size = 256;
    int num_layers = 1;
    int num_heads = 4;
    int num_kv_heads = 2;
    int intermediate_size = 512;
    int mrope[] = {16, 24, 24};
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-05f;
    int head_dim = hidden_size / num_heads;

    TextModel* model = text_model_create(vocab_size, hidden_size, num_layers,
                                          num_heads, num_kv_heads, intermediate_size,
                                          mrope, rope_theta, rms_norm_eps);
    ASSERT_TRUE(model != NULL, "text_model_create should succeed");

    /* Init weights */
    for (size_t i = 0; i < model->embed_tokens->size; i++) {
        model->embed_tokens->data[i] = bf16_from_fp32(((float)(i % 100) - 50.0f) * 0.01f);
    }
    for (int l = 0; l < num_layers; l++) {
        TextDecoderLayer* layer = model->layers[l];
        for (int i = 0; i < hidden_size; i++) {
            layer->input_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_self_attn_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_attention_layernorm_weight[i] = bf16_from_fp32(1.0f);
            layer->post_mlp_layernorm_weight[i] = bf16_from_fp32(1.0f);
        }
    }

    KVCache* kv_cache = kv_cache_create(num_layers, 64, num_kv_heads, head_dim);
    ASSERT_TRUE(kv_cache != NULL, "kv_cache_create should succeed");

    /* Simulate plugin generation loop */
    int max_tokens = 10;
    int* output_ids = (int*)calloc(max_tokens, sizeof(int));
    float* logits_fp32 = (float*)calloc(vocab_size, sizeof(float));
    Tensor* logits = tensor_create(2, (int[]){1, vocab_size});

    int prompt[] = {100, 200};  /* 2-token prompt */
    int prompt_len = 2;

    /* Reset cache */
    kv_cache_reset(kv_cache);

    /* Prefill each prompt token incrementally */
    for (int i = 0; i < prompt_len; i++) {
        text_model_forward(model, &prompt[i], 1, logits, NULL, kv_cache, 1);
    }

    /* Generate first token from last prompt token */
    for (int v = 0; v < vocab_size; v++) {
        logits_fp32[v] = bf16_to_fp32(logits->data[v]);
    }
    int next_token = sampler_greedy(logits_fp32, vocab_size);
    output_ids[0] = next_token;
    int generated = 1;

    /* Generate remaining tokens incrementally */
    for (int step = 1; step < max_tokens; step++) {
        int input_id = output_ids[step - 1];
        text_model_forward(model, &input_id, 1, logits, NULL, kv_cache, 1);

        for (int v = 0; v < vocab_size; v++) {
            logits_fp32[v] = bf16_to_fp32(logits->data[v]);
        }
        next_token = sampler_greedy(logits_fp32, vocab_size);
        output_ids[step] = next_token;
        generated++;
    }

    ASSERT_TRUE(generated == max_tokens, "should generate 10 tokens");

    /* Verify all tokens are valid */
    int all_valid = 1;
    for (int i = 0; i < generated; i++) {
        if (output_ids[i] < 0 || output_ids[i] >= vocab_size) {
            all_valid = 0;
            break;
        }
    }
    ASSERT_TRUE(all_valid == 1, "all generated tokens should be valid token IDs");

    /* Verify cache was used (current_len should reflect all tokens processed) */
    ASSERT_TRUE(kv_cache->current_len > 0, "cache should have tokens after generation");

    free(output_ids);
    free(logits_fp32);
    tensor_free(logits);
    kv_cache_free(kv_cache);
    text_model_free(model);
    printf("OK\n");
    return 0;
}

/* ============================================================================
 * Test 4: TDD - Incremental with pre-populated cache (Bug 2 regression test)
 * Tests that incremental mode correctly uses cached K/V values in attention.
 * ============================================================================
 */
static int test_incremental_with_prefilled_cache(void) {
    printf("  Test: test_incremental_with_prefilled_cache (TDD for Bug 2)... ");

    int vocab_size = 500;
    int hidden_size = 128;
    int num_layers = 1;
    int num_heads = 4;
    int num_kv_heads = 2;
    int head_dim = hidden_size / num_heads;  /* 32 */
    int intermediate_size = 256;

    /* Create text model */
    int mrope_section[3] = {16, 8, 8};
    TextModel* model = text_model_create(vocab_size, hidden_size, num_layers,
                                          num_heads, num_kv_heads, intermediate_size,
                                          mrope_section, 10000.0f, 1e-5f);
    ASSERT_TRUE(model != NULL, "should create model");

    /* Initialize weights with non-zero values for deterministic test */
    for (int i = 0; i < model->embed_tokens->size; i++) {
        model->embed_tokens->data[i] = bf16_from_fp32(0.01f);
    }
    for (int i = 0; i < model->lm_head->linear->weight->size; i++) {
        model->lm_head->linear->weight->data[i] = bf16_from_fp32(0.01f);
    }

    /* Create KV cache and prefill with 3 tokens */
    int max_seq = 16;
    KVCache* kv_cache = kv_cache_create(num_layers, max_seq, num_kv_heads, head_dim);
    ASSERT_TRUE(kv_cache != NULL, "should create cache");

    /* Simulate prefill: manually append 3 tokens to cache */
    int kv_size = num_kv_heads * head_dim;
    bf16* k_data = (bf16*)calloc(kv_size, sizeof(bf16));
    bf16* v_data = (bf16*)calloc(kv_size, sizeof(bf16));

    for (int pos = 0; pos < 3; pos++) {
        for (int i = 0; i < kv_size; i++) {
            k_data[i] = bf16_from_fp32((float)(pos + 1) * 0.1f);
            v_data[i] = bf16_from_fp32((float)(pos + 1) * 0.2f);
        }
        kv_cache_append(kv_cache, 0, k_data, v_data, pos);
    }
    free(k_data);
    free(v_data);

    ASSERT_TRUE(kv_cache->current_len == 3, "cache should have 3 tokens after prefill");

    /* Run incremental forward with a new token */
    int input_id = 100;
    Tensor* logits = tensor_create(2, (int[]){1, vocab_size});
    ASSERT_TRUE(logits != NULL, "should create logits tensor");

    text_model_forward(model, &input_id, 1, logits, NULL, kv_cache, 1);

    /* Verify cache was updated */
    ASSERT_TRUE(kv_cache->current_len == 4, "cache should have 4 tokens after incremental");

    /* Verify logits are non-zero (regression test for Bug 2) */
    int all_zero = 1;
    for (int v = 0; v < vocab_size && v < 50; v++) {
        if (bf16_to_fp32(logits->data[v]) != 0.0f) {
            all_zero = 0;
            break;
        }
    }
    ASSERT_TRUE(!all_zero, "incremental logits should be non-zero when cache is populated");

    tensor_free(logits);
    kv_cache_free(kv_cache);
    text_model_free(model);
    printf("OK\n");
    return 0;
}

/* ============================================================================
 * Test Runner
 * ============================================================================ */
int run_kv_generation_tests(void) {
    printf("========================================\n");
    printf("  KV Cache + Generation Integration Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_kv_cache_append_get();
    test_decoder_layer_with_cache();
    test_incremental_vs_full_match();
    test_generation_multi_token();
    test_generation_e2e();
    test_incremental_with_prefilled_cache();  /* TDD: Bug 2 regression test */

    printf("\n  KV Generation: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
