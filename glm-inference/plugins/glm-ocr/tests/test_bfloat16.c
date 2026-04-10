/**
 * TDD Tests for bfloat16 type and operations.
 * 
 * Following TDD principles:
 * 1. Write test first (will fail)
 * 2. Implement minimum to pass
 * 3. Refactor
 * 4. Validate against Python reference
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <string.h>

// Include the actual implementation
#include "../src/core/bfloat16.h"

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

#define ASSERT_EQ(a, b, msg) do { \
    if ((a) != (b)) { \
        printf("\n    FAILED: %s\n    Expected: %d, Got: %d\n", msg, (int)(b), (int)(a)); \
        tests_failed++; \
        tests_passed--; \
        return; \
    } \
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
// Tests for bf16 <-> fp32 conversion
// ============================================================================

TEST(test_bf16_from_fp32_zero) {
    bf16 result = bf16_from_fp32(0.0f);
    ASSERT_EQ(result, 0, "bf16_from_fp32(0.0f) should be 0");
}

TEST(test_bf16_from_fp32_one) {
    bf16 result = bf16_from_fp32(1.0f);
    // 1.0f in bf16 is 0x3F80 (same exponent as fp32, truncated mantissa)
    ASSERT_EQ(result, 0x3F80, "bf16_from_fp32(1.0f) should be 0x3F80");
}

TEST(test_bf16_from_fp32_negative_one) {
    bf16 result = bf16_from_fp32(-1.0f);
    // -1.0f in bf16 is 0xBF80
    ASSERT_EQ(result, 0xBF80, "bf16_from_fp32(-1.0f) should be 0xBF80");
}

TEST(test_bf16_from_fp32_small_value) {
    bf16 result = bf16_from_fp32(0.5f);
    // 0.5f in bf16 is 0x3F00
    ASSERT_EQ(result, 0x3F00, "bf16_from_fp32(0.5f) should be 0x3F00");
}

TEST(test_bf16_to_fp32_roundtrip) {
    float original = 3.14159f;
    bf16 compressed = bf16_from_fp32(original);
    float decompressed = bf16_to_fp32(compressed);
    
    // bf16 has ~2 decimal digits of precision
    ASSERT_FLOAT_EQ(decompressed, original, 0.01f, 
                    "bf16 roundtrip should preserve ~2 decimal digits");
}

TEST(test_bf16_special_values_nan) {
    // NaN in bf16: exponent all 1s, mantissa non-zero
    // 0x7FC0 is qNaN in bf16
    bf16 nan_bf16 = 0x7FC0;
    float nan_fp32 = bf16_to_fp32(nan_bf16);
    
    // NaN != NaN by IEEE 754
    int is_nan = (nan_fp32 != nan_fp32);
    ASSERT_EQ(is_nan, 1, "bf16 NaN should convert to fp32 NaN");
}

TEST(test_bf16_special_values_infinity) {
    // +Infinity in bf16: 0x7F80
    bf16 inf_bf16 = 0x7F80;
    float inf_fp32 = bf16_to_fp32(inf_bf16);
    
    ASSERT_EQ(isinf(inf_fp32), 1, "bf16 0x7F80 should convert to +infinity");
    ASSERT_EQ(inf_fp32 > 1e30f, 1, "infinity should be very large");
}

// ============================================================================
// Tests for bf16 arithmetic operations
// ============================================================================

TEST(test_bf16_add) {
    bf16 a = 0x3F80;  // 1.0
    bf16 b = 0x4000;  // 2.0
    bf16 result = bf16_add(a, b);
    
    // 1.0 + 2.0 = 3.0 = 0x4040 in bf16
    ASSERT_EQ(result, 0x4040, "bf16_add(1.0, 2.0) should be 3.0 (0x4040)");
}

TEST(test_bf16_mul) {
    bf16 a = 0x3F80;  // 1.0
    bf16 b = 0x4000;  // 2.0
    bf16 result = bf16_mul(a, b);
    
    // 1.0 * 2.0 = 2.0 = 0x4000 in bf16
    ASSERT_EQ(result, 0x4000, "bf16_mul(1.0, 2.0) should be 2.0 (0x4000)");
}

// ============================================================================
// Tests for bf16 activation functions
// ============================================================================

TEST(test_bf16_silu) {
    // SiLU(x) = x * sigmoid(x)
    // SiLU(0) = 0
    bf16 zero = 0x0000;
    bf16 result = bf16_silu(zero);
    ASSERT_EQ(result, 0x0000, "bf16_silu(0) should be 0");
}

TEST(test_bf16_gelu) {
    // GELU(0) ≈ 0
    bf16 zero = 0x0000;
    bf16 result = bf16_gelu(zero);
    // GELU(0) should be very close to 0
    ASSERT_EQ(result, 0x0000, "bf16_gelu(0) should be ~0");
}

// ============================================================================
// Main test runner for bfloat16
// ============================================================================

int run_bfloat16_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;
    
    printf("=== bfloat16 Tests ===\n\n");
    
    // Conversion tests
    printf("Conversion tests:\n");
    RUN_TEST(test_bf16_from_fp32_zero);
    RUN_TEST(test_bf16_from_fp32_one);
    RUN_TEST(test_bf16_from_fp32_negative_one);
    RUN_TEST(test_bf16_from_fp32_small_value);
    RUN_TEST(test_bf16_to_fp32_roundtrip);
    
    // Special values
    printf("\nSpecial values:\n");
    RUN_TEST(test_bf16_special_values_nan);
    RUN_TEST(test_bf16_special_values_infinity);
    
    // Arithmetic
    printf("\nArithmetic:\n");
    RUN_TEST(test_bf16_add);
    RUN_TEST(test_bf16_mul);
    
    // Activations
    printf("\nActivation functions:\n");
    RUN_TEST(test_bf16_silu);
    RUN_TEST(test_bf16_gelu);
    
    // Summary
    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);
    
    return tests_failed;
}
