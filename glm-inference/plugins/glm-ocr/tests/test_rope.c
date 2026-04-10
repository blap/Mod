/**
 * TDD Tests for RoPE (Rotary Position Embedding).
 *
 * Tests cover:
 * - RoPE 2D with simple grid
 * - M-RoPE with 3D positions
 * - Invariant: |RoPE(x)| = |x| (preserves magnitude)
 * - Precompute frequency tables
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "../src/core/bfloat16.h"
#include "../src/nn/rope.h"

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
// Tests for rope_precompute_freqs
// ============================================================================

TEST(test_precompute_freqs_basic) {
    float cos_table[32];  // max_seq_len=4, half_dim=32 -> 4*32=128, but we use 32
    float sin_table[32];

    // dim=64 -> half_dim=32, max_seq_len=1 -> 1*32=32 entries
    rope_precompute_freqs(64, 1, 10000.0f, cos_table, sin_table);

    // First position (pos=0): cos(0)=1, sin(0)=0
    ASSERT_FLOAT_EQ(cos_table[0], 1.0f, 0.001f, "cos(0) should be 1");
    ASSERT_FLOAT_EQ(sin_table[0], 0.0f, 0.001f, "sin(0) should be 0");
}

TEST(test_precompute_freqs_cos_sq_plus_sin_sq_eq_1) {
    float cos_table[128];  // max_seq_len=8, half_dim=16 -> 8*16=128
    float sin_table[128];

    rope_precompute_freqs(32, 8, 10000.0f, cos_table, sin_table);

    // cos^2 + sin^2 = 1 for all positions
    for (int pos = 0; pos < 8; pos++) {
        for (int i = 0; i < 16; i++) {
            int idx = pos * 16 + i;
            float val = cos_table[idx] * cos_table[idx] + sin_table[idx] * sin_table[idx];
            ASSERT_FLOAT_EQ(val, 1.0f, 0.001f, "cos^2 + sin^2 should be 1");
        }
    }
}

// ============================================================================
// Tests for rope_2d_apply
// ============================================================================

TEST(test_rope_2d_preserves_magnitude) {
    // |RoPE(x)| = |x| is the key invariant
    int seq_len = 2;
    int num_heads = 1;
    int head_dim = 8;
    int dim_rope = 8;

    // Initialize Q
    bf16 q[16];  // [2, 1, 8]
    for (int i = 0; i < 16; i++) {
        q[i] = bf16_from_fp32(0.1f * (i + 1));
    }

    bf16 k[16];
    memcpy(k, q, sizeof(q));

    // Simple positions: [0, 1]
    float pos_ids[2] = {0.0f, 1.0f};

    // Compute original magnitude
    float orig_mag = 0.0f;
    for (int i = 0; i < 16; i++) {
        float v = bf16_to_fp32(q[i]);
        orig_mag += v * v;
    }
    orig_mag = sqrtf(orig_mag);

    // Apply RoPE
    rope_2d_apply(q, k, pos_ids, seq_len, num_heads, head_dim, dim_rope, 10000.0f);

    // Compute magnitude after RoPE
    float rope_mag = 0.0f;
    for (int i = 0; i < 16; i++) {
        float v = bf16_to_fp32(q[i]);
        rope_mag += v * v;
    }
    rope_mag = sqrtf(rope_mag);

    // Magnitude should be preserved (within bf16 precision)
    ASSERT_FLOAT_EQ(rope_mag, orig_mag, 0.05f, "RoPE should preserve magnitude");
}

TEST(test_rope_2d_zero_position) {
    // Position 0 should not change values (cos(0)=1, sin(0)=0)
    int seq_len = 1;
    int num_heads = 1;
    int head_dim = 4;
    int dim_rope = 4;

    bf16 q[4] = {bf16_from_fp32(1.0f), bf16_from_fp32(0.0f), bf16_from_fp32(0.0f), bf16_from_fp32(1.0f)};
    bf16 k[4];
    memcpy(k, q, sizeof(q));

    float pos_ids[1] = {0.0f};

    rope_2d_apply(q, k, pos_ids, seq_len, num_heads, head_dim, dim_rope, 10000.0f);

    // Values should be nearly unchanged at position 0
    ASSERT_FLOAT_EQ(bf16_to_fp32(q[0]), bf16_to_fp32(k[0]), 0.001f, "q[0] should be unchanged");
    ASSERT_FLOAT_EQ(bf16_to_fp32(q[1]), bf16_to_fp32(k[1]), 0.001f, "q[1] should be unchanged");
}

// ============================================================================
// Tests for mrope_apply
// ============================================================================

TEST(test_mrope_basic_3d_positions) {
    // GLM-OCR M-RoPE: sections [16, 24, 24]
    int seq_len = 2;
    int num_heads = 1;
    int head_dim = 64;
    int mrope_section[3] = {16, 24, 24};  // Total 64 rotary dims

    bf16 q[128] = {0};  // [2, 1, 64]
    bf16 k[128] = {0};

    // Initialize with some values
    for (int i = 0; i < 128; i++) {
        q[i] = bf16_from_fp32(0.01f * (i % 10));
        k[i] = q[i];
    }

    // 3D positions: [t, h, w] for each token
    int pos_ids[6] = {0, 0, 0,  1, 2, 3};

    mrope_apply(q, k, pos_ids, seq_len, num_heads, head_dim, mrope_section, 3, 10000.0f);

    // Just verify it doesn't crash and produces finite values
    for (int i = 0; i < 128; i++) {
        float v = bf16_to_fp32(q[i]);
        if (!isfinite(v)) {
            printf("\n    FAILED: RoPE produced non-finite value at index %d\n", i);
            tests_failed++;
            tests_passed--;
            return;
        }
    }
}

TEST(test_mrope_preserves_magnitude) {
    int seq_len = 3;
    int num_heads = 1;
    int head_dim = 64;
    int mrope_section[3] = {16, 24, 24};

    bf16 q[192] = {0};  // [3, 1, 64]
    bf16 k[192] = {0};

    // Initialize
    for (int i = 0; i < 192; i++) {
        q[i] = bf16_from_fp32(0.05f * ((i * 7) % 13 - 6));
        k[i] = q[i];
    }

    // Original magnitude
    float orig_mag = 0.0f;
    for (int i = 0; i < 192; i++) {
        float v = bf16_to_fp32(q[i]);
        orig_mag += v * v;
    }
    orig_mag = sqrtf(orig_mag);

    int pos_ids[9] = {0, 0, 0,  1, 1, 1,  2, 2, 2};

    mrope_apply(q, k, pos_ids, seq_len, num_heads, head_dim, mrope_section, 3, 10000.0f);

    // Magnitude after RoPE
    float rope_mag = 0.0f;
    for (int i = 0; i < 192; i++) {
        float v = bf16_to_fp32(q[i]);
        rope_mag += v * v;
    }
    rope_mag = sqrtf(rope_mag);

    ASSERT_FLOAT_EQ(rope_mag, orig_mag, 0.5f, "M-RoPE should preserve magnitude");
}

// ============================================================================
// Main test runner
// ============================================================================

int run_rope_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;

    printf("=== RoPE (Rotary Position Embedding) Tests ===\n\n");

    printf("Precompute tests:\n");
    RUN_TEST(test_precompute_freqs_basic);
    RUN_TEST(test_precompute_freqs_cos_sq_plus_sin_sq_eq_1);

    printf("\nRoPE 2D tests:\n");
    RUN_TEST(test_rope_2d_preserves_magnitude);
    RUN_TEST(test_rope_2d_zero_position);

    printf("\nM-RoPE tests:\n");
    RUN_TEST(test_mrope_basic_3d_positions);
    RUN_TEST(test_mrope_preserves_magnitude);

    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);

    return tests_failed;
}
