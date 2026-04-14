/**
 * Tests for Generation components (src/generation/).
 *
 * Tests:
 *   1. kv_cache_create_free — creation and cleanup
 *   2. kv_cache_append_get — append and retrieve K/V
 *   3. kv_cache_reset — reset clears current_len
 *   4. kv_cache_max_capacity — respects max_seq_len
 *   5. sampler_greedy — argmax returns correct index
 *   6. sampler_softmax — output sums to 1.0
 *   7. sampler_temperature — scales logits correctly
 *   8. sampler_top_k — returns valid index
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

/* ---- Test 1: Create and free ---- */
static int test_create_free(void) {
    printf("  Test: kv_cache_create_free... ");
    KVCache* cache = kv_cache_create(4, 128, 8, 64);
    ASSERT_TRUE(cache != NULL, "kv_cache_create should return non-NULL");
    ASSERT_TRUE(cache->num_layers == 4, "num_layers should be 4");
    ASSERT_TRUE(cache->max_seq_len == 128, "max_seq_len should be 128");
    ASSERT_TRUE(cache->num_kv_heads == 8, "num_kv_heads should be 8");
    ASSERT_TRUE(cache->head_dim == 64, "head_dim should be 64");
    ASSERT_TRUE(cache->current_len == 0, "current_len should start at 0");
    ASSERT_TRUE(cache->k_cache != NULL, "k_cache should exist");
    ASSERT_TRUE(cache->v_cache != NULL, "v_cache should exist");
    kv_cache_free(cache);
    printf("OK\n");
    return 0;
}

/* ---- Test 2: Append and get ---- */
static int test_append_get(void) {
    printf("  Test: kv_cache_append_get... ");
    int num_layers = 2, max_seq = 16, num_kv = 4, head_dim = 32;
    KVCache* cache = kv_cache_create(num_layers, max_seq, num_kv, head_dim);
    ASSERT_TRUE(cache != NULL, "should create cache");

    int kv_size = num_kv * head_dim;
    bf16* k_data = (bf16*)calloc(kv_size, sizeof(bf16));
    bf16* v_data = (bf16*)calloc(kv_size, sizeof(bf16));

    /* Fill with identifiable pattern */
    for (int i = 0; i < kv_size; i++) {
        k_data[i] = bf16_from_fp32(0.1f + i * 0.01f);
        v_data[i] = bf16_from_fp32(0.2f + i * 0.01f);
    }

    /* Append token 0 to layer 0 */
    kv_cache_append(cache, 0, k_data, v_data, 0);
    ASSERT_TRUE(cache->current_len == 1, "current_len should be 1 after first append");

    /* Append token 1 to layer 0 */
    for (int i = 0; i < kv_size; i++) {
        k_data[i] = bf16_from_fp32(0.3f);
        v_data[i] = bf16_from_fp32(0.4f);
    }
    kv_cache_append(cache, 0, k_data, v_data, 1);
    ASSERT_TRUE(cache->current_len == 2, "current_len should be 2 after second append");

    /* Verify stored values */
    const Tensor* k = kv_cache_get_k(cache, 0);
    const Tensor* v = kv_cache_get_v(cache, 0);
    ASSERT_TRUE(k != NULL, "k cache should be non-NULL");
    ASSERT_TRUE(v != NULL, "v cache should be non-NULL");
    ASSERT_TRUE(k->size == (size_t)max_seq * kv_size, "k cache size correct");

    /* Check first token's first value */
    float stored_k0 = bf16_to_fp32(k->data[0]);
    ASSERT_TRUE(fabsf(stored_k0 - 0.1f) < 0.01f, "first k value should be ~0.1");

    /* Check second token's first value */
    float stored_k1 = bf16_to_fp32(k->data[kv_size]);
    ASSERT_TRUE(fabsf(stored_k1 - 0.3f) < 0.01f, "second k value should be ~0.3");

    free(k_data);
    free(v_data);
    kv_cache_free(cache);
    printf("OK\n");
    return 0;
}

/* ---- Test 3: Reset ---- */
static int test_reset(void) {
    printf("  Test: kv_cache_reset... ");
    KVCache* cache = kv_cache_create(2, 16, 4, 32);
    ASSERT_TRUE(cache != NULL, "should create cache");

    int kv_size = 4 * 32;
    bf16* k_data = (bf16*)calloc(kv_size, sizeof(bf16));
    bf16* v_data = (bf16*)calloc(kv_size, sizeof(bf16));

    kv_cache_append(cache, 0, k_data, v_data, 0);
    kv_cache_append(cache, 0, k_data, v_data, 1);
    ASSERT_TRUE(cache->current_len == 2, "should have 2 tokens");

    kv_cache_reset(cache);
    ASSERT_TRUE(cache->current_len == 0, "current_len should be 0 after reset");

    free(k_data); free(v_data);
    kv_cache_free(cache);
    printf("OK\n");
    return 0;
}

/* ---- Test 4: Max capacity ---- */
static int test_max_capacity(void) {
    printf("  Test: kv_cache_max_capacity... ");
    int max_seq = 4;
    KVCache* cache = kv_cache_create(1, max_seq, 2, 16);
    ASSERT_TRUE(cache != NULL, "should create cache");

    int kv_size = 2 * 16;
    bf16* k_data = (bf16*)calloc(kv_size, sizeof(bf16));
    bf16* v_data = (bf16*)calloc(kv_size, sizeof(bf16));

    for (int i = 0; i < max_seq + 2; i++) {
        kv_cache_append(cache, 0, k_data, v_data, i);
    }
    ASSERT_TRUE(cache->current_len == max_seq, "should not exceed max_seq_len");

    free(k_data); free(v_data);
    kv_cache_free(cache);
    printf("OK\n");
    return 0;
}

/* ---- Sampler Tests ---- */
static int test_sampler_greedy(void) {
    printf("  Test: sampler_greedy... ");
    float logits[] = {0.1f, 0.5f, 0.9f, 0.3f, 0.7f};
    int result = sampler_greedy(logits, 5);
    ASSERT_TRUE(result == 2, "greedy should return index 2 (max=0.9)");
    printf("OK\n");
    return 0;
}

static int test_sampler_softmax(void) {
    printf("  Test: sampler_softmax... ");
    float logits[] = {1.0f, 2.0f, 3.0f};
    sampler_softmax(logits, 3);

    float sum = 0.0f;
    int all_positive = 1;
    for (int i = 0; i < 3; i++) {
        if (logits[i] < 0.0f) all_positive = 0;
        sum += logits[i];
    }
    ASSERT_TRUE(all_positive, "softmax outputs should be positive");
    ASSERT_TRUE(fabsf(sum - 1.0f) < 0.001f, "softmax outputs should sum to ~1.0");
    printf("OK\n");
    return 0;
}

static int test_sampler_temperature(void) {
    printf("  Test: sampler_temperature... ");
    float logits[] = {1.0f, 2.0f, 3.0f};
    float orig[] = {1.0f, 2.0f, 3.0f};

    sampler_apply_temperature(logits, 3, 2.0f);

    ASSERT_TRUE(fabsf(logits[0] - 0.5f) < 0.001f, "logit[0] should be 0.5 after T=2");
    ASSERT_TRUE(fabsf(logits[1] - 1.0f) < 0.001f, "logit[1] should be 1.0 after T=2");
    ASSERT_TRUE(fabsf(logits[2] - 1.5f) < 0.001f, "logit[2] should be 1.5 after T=2");

    /* Verify temperature flattens distribution */
    float logits_hot[] = {1.0f, 2.0f, 3.0f};
    float logits_cold[] = {1.0f, 2.0f, 3.0f};
    sampler_apply_temperature(logits_hot, 3, 0.1f);
    sampler_apply_temperature(logits_cold, 3, 10.0f);
    sampler_softmax(logits_hot, 3);
    sampler_softmax(logits_cold, 3);

    /* Hot (low T) should be more peaked: max value closer to 1 */
    float max_hot = -FLT_MAX, max_cold = -FLT_MAX;
    for (int i = 0; i < 3; i++) {
        if (logits_hot[i] > max_hot) max_hot = logits_hot[i];
        if (logits_cold[i] > max_cold) max_cold = logits_cold[i];
    }
    ASSERT_TRUE(max_hot > max_cold, "hot distribution should be more peaked");
    printf("OK\n");
    return 0;
}

static int test_sampler_top_k(void) {
    printf("  Test: sampler_top_k... ");
    float logits[] = {0.1f, 0.2f, 10.0f, 0.3f, 0.4f};
    /* With k=1, should always return index 2 */
    int result = sampler_top_k(logits, 5, 1, 1.0f);
    ASSERT_TRUE(result == 2, "top_k with k=1 should return max index");

    /* With k=5, should return a valid index */
    result = sampler_top_k(logits, 5, 5, 1.0f);
    ASSERT_TRUE(result >= 0 && result < 5, "top_k should return valid index");
    printf("OK\n");
    return 0;
}

int run_generation_tests(void) {
    printf("========================================\n");
    printf("  Generation Tests\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_create_free();
    test_append_get();
    test_reset();
    test_max_capacity();
    test_sampler_greedy();
    test_sampler_softmax();
    test_sampler_temperature();
    test_sampler_top_k();

    printf("\n  Generation: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}
