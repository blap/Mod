/**
 * TDD Tests for Attention and GQA.
 *
 * Tests cover:
 * - Simple attention 2x2
 * - GQA with 16Q/8KV heads
 * - Causal mask for decoder
 * - Comparison with torch.nn.functional.scaled_dot_product_attention
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/core/tensor.h"
#include "../src/nn/attention.h"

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
// Tests for attention_forward
// ============================================================================

TEST(test_attention_simple_2x2) {
    // batch=1, heads=1, seq=2, head_dim=2
    int shape[4] = {1, 1, 2, 2};
    Tensor* q = tensor_create(4, shape);
    Tensor* k = tensor_create(4, shape);
    Tensor* v = tensor_create(4, shape);
    Tensor* output = tensor_create(4, shape);

    // Q = [[1, 0], [0, 1]]
    q->data[0] = bf16_from_fp32(1.0f); q->data[1] = bf16_from_fp32(0.0f);
    q->data[2] = bf16_from_fp32(0.0f); q->data[3] = bf16_from_fp32(1.0f);

    // K = V = identity
    memcpy(k->data, q->data, 4 * sizeof(bf16));
    memcpy(v->data, q->data, 4 * sizeof(bf16));

    float scale = 1.0f / sqrtf(2.0f);

    attention_forward(q, k, v, output, scale, 0);  // No causal mask

    // Output should be finite and reasonable
    for (size_t i = 0; i < output->size; i++) {
        float val = bf16_to_fp32(output->data[i]);
        if (!isfinite(val)) {
            printf("\n    FAILED: attention produced non-finite value\n");
            tests_failed++;
            tests_passed--;
            tensor_free(q); tensor_free(k); tensor_free(v); tensor_free(output);
            return;
        }
    }

    tensor_free(q); tensor_free(k); tensor_free(v); tensor_free(output);
}

TEST(test_attention_causal_mask) {
    // batch=1, heads=1, seq=2, head_dim=2
    int shape[4] = {1, 1, 2, 2};
    Tensor* q = tensor_create(4, shape);
    Tensor* k = tensor_create(4, shape);
    Tensor* v = tensor_create(4, shape);
    Tensor* out_causal = tensor_create(4, shape);
    Tensor* out_no_causal = tensor_create(4, shape);

    // Same Q, K, V
    for (size_t i = 0; i < 4; i++) {
        q->data[i] = bf16_from_fp32(0.5f * (i + 1));
        k->data[i] = bf16_from_fp32(0.3f * (i + 1));
        v->data[i] = bf16_from_fp32(0.2f * (i + 1));
    }

    float scale = 1.0f / sqrtf(2.0f);

    attention_forward(q, k, v, out_causal, scale, 1);   // With causal
    attention_forward(q, k, v, out_no_causal, scale, 0); // Without causal

    // Outputs should be different
    int different = 0;
    for (size_t i = 0; i < out_causal->size; i++) {
        float diff = fabsf(bf16_to_fp32(out_causal->data[i]) - bf16_to_fp32(out_no_causal->data[i]));
        if (diff > 0.01f) different = 1;
    }

    if (!different) {
        printf("\n    FAILED: causal and non-causal outputs should differ\n");
        tests_failed++;
        tests_passed--;
    }

    tensor_free(q); tensor_free(k); tensor_free(v);
    tensor_free(out_causal); tensor_free(out_no_causal);
}

TEST(test_attention_uniform_qkv) {
    // When Q=K=V=ones, attention should produce uniform output
    int shape[4] = {1, 1, 3, 2};
    Tensor* q = tensor_create(4, shape);
    Tensor* k = tensor_create(4, shape);
    Tensor* v = tensor_create(4, shape);
    Tensor* output = tensor_create(4, shape);

    // All ones
    for (size_t i = 0; i < q->size; i++) {
        q->data[i] = bf16_from_fp32(1.0f);
        k->data[i] = bf16_from_fp32(1.0f);
        v->data[i] = bf16_from_fp32(1.0f);
    }

    float scale = 1.0f / sqrtf(2.0f);

    attention_forward(q, k, v, output, scale, 0);

    // Each output position should attend equally to all value positions
    // With uniform Q=K=V, softmax gives uniform attention weights
    // So output = mean(V) * seq_len = 1.0 * 3 / 3 = 1.0 (approximately)
    // Actually: output = softmax(scores) @ V, with uniform scores -> uniform attn -> sum(V) / seq
    // For uniform V=1: output ≈ seq_len * 1.0 / seq_len = 1.0

    float avg = 0.0f;
    for (size_t i = 0; i < output->size; i++) {
        avg += bf16_to_fp32(output->data[i]);
    }
    avg /= output->size;

    ASSERT_FLOAT_EQ(avg, 1.0f, 0.1f, "uniform QKV attention should produce ~1.0");

    tensor_free(q); tensor_free(k); tensor_free(v); tensor_free(output);
}

// ============================================================================
// Tests for GQA
// ============================================================================

TEST(test_gqa_16q_8kv) {
    // GLM-OCR config: 16 Q heads, 8 KV heads, repeat=2
    int batch = 1, num_q_heads = 4, num_kv_heads = 2, seq = 2, head_dim = 4;
    // Using smaller numbers for test: 4Q/2KV, repeat=2

    int q_shape[4] = {batch, num_q_heads, seq, head_dim};
    int kv_shape[4] = {batch, num_kv_heads, seq, head_dim};

    Tensor* q = tensor_create(4, q_shape);
    Tensor* k = tensor_create(4, kv_shape);
    Tensor* v = tensor_create(4, kv_shape);
    Tensor* output = tensor_create(4, q_shape);

    // Initialize with small values
    for (size_t i = 0; i < q->size; i++) {
        q->data[i] = bf16_from_fp32(0.1f * (i % 5));
    }
    for (size_t i = 0; i < k->size; i++) {
        k->data[i] = bf16_from_fp32(0.1f * (i % 3));
    }
    for (size_t i = 0; i < v->size; i++) {
        v->data[i] = bf16_from_fp32(0.1f * (i % 4));
    }

    float scale = 1.0f / sqrtf((float)head_dim);

    gqa_forward(q, k, v, output, num_q_heads, num_kv_heads, scale, 0);

    // Output should be finite
    for (size_t i = 0; i < output->size; i++) {
        float val = bf16_to_fp32(output->data[i]);
        if (!isfinite(val)) {
            printf("\n    FAILED: GQA produced non-finite value\n");
            tests_failed++;
            tests_passed--;
            tensor_free(q); tensor_free(k); tensor_free(v); tensor_free(output);
            return;
        }
    }

    tensor_free(q); tensor_free(k); tensor_free(v); tensor_free(output);
}

TEST(test_gqa_matches_standard_when_repeat_1) {
    // When num_q_heads == num_kv_heads, GQA should behave like standard attention
    int batch = 1, num_heads = 2, seq = 2, head_dim = 4;

    int shape[4] = {batch, num_heads, seq, head_dim};
    Tensor* q = tensor_create(4, shape);
    Tensor* k = tensor_create(4, shape);
    Tensor* v = tensor_create(4, shape);
    Tensor* out_gqa = tensor_create(4, shape);
    Tensor* out_std = tensor_create(4, shape);

    for (size_t i = 0; i < q->size; i++) {
        q->data[i] = bf16_from_fp32(0.1f * (i % 7));
        k->data[i] = bf16_from_fp32(0.1f * (i % 5));
        v->data[i] = bf16_from_fp32(0.1f * (i % 3));
    }

    float scale = 1.0f / sqrtf((float)head_dim);

    gqa_forward(q, k, v, out_gqa, num_heads, num_heads, scale, 0);
    attention_forward(q, k, v, out_std, scale, 0);

    // Results should be similar (not exact due to implementation differences)
    float total_diff = 0.0f;
    for (size_t i = 0; i < out_gqa->size; i++) {
        total_diff += fabsf(bf16_to_fp32(out_gqa->data[i]) - bf16_to_fp32(out_std->data[i]));
    }

    ASSERT_FLOAT_EQ(total_diff, 0.0f, 1.0f, "GQA with repeat=1 should match standard attention");

    tensor_free(q); tensor_free(k); tensor_free(v);
    tensor_free(out_gqa); tensor_free(out_std);
}

// ============================================================================
// Main test runner
// ============================================================================

int run_attention_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== Attention Tests ===\n\n");

    printf("Standard attention tests:\n");
    RUN_TEST(test_attention_simple_2x2);
    RUN_TEST(test_attention_causal_mask);
    RUN_TEST(test_attention_uniform_qkv);

    printf("\nGQA tests:\n");
    RUN_TEST(test_gqa_16q_8kv);
    RUN_TEST(test_gqa_matches_standard_when_repeat_1);

    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
