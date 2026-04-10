/**
 * TDD Tests for Tensor structure and operations.
 * 
 * Following TDD: write tests first, then implement.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <string.h>

// Include the actual implementations
#include "../src/core/bfloat16.h"
#include "../src/core/tensor.h"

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

#define ASSERT_NOT_NULL(ptr, msg) do { \
    if ((ptr) == NULL) { \
        printf("\n    FAILED: %s\n    Expected non-NULL pointer\n", msg); \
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
// Tests for tensor creation
// ============================================================================

TEST(test_tensor_create_1d) {
    int shape[] = {10};
    Tensor* t = tensor_create(1, shape);
    
    ASSERT_NOT_NULL(t, "tensor_create should return non-NULL");
    ASSERT_EQ(t->ndim, 1, "ndim should be 1");
    ASSERT_EQ(t->shape[0], 10, "shape[0] should be 10");
    ASSERT_EQ(tensor_size(t), 10, "size should be 10");
    ASSERT_NOT_NULL(t->data, "data should be allocated");
    
    tensor_free(t);
}

TEST(test_tensor_create_2d) {
    int shape[] = {3, 4};
    Tensor* t = tensor_create(2, shape);
    
    ASSERT_NOT_NULL(t, "tensor_create should return non-NULL");
    ASSERT_EQ(t->ndim, 2, "ndim should be 2");
    ASSERT_EQ(t->shape[0], 3, "shape[0] should be 3");
    ASSERT_EQ(t->shape[1], 4, "shape[1] should be 4");
    ASSERT_EQ(tensor_size(t), 12, "size should be 12 (3*4)");
    
    tensor_free(t);
}

TEST(test_tensor_create_3d) {
    int shape[] = {2, 3, 4};
    Tensor* t = tensor_create(3, shape);
    
    ASSERT_NOT_NULL(t, "tensor_create should return non-NULL");
    ASSERT_EQ(t->ndim, 3, "ndim should be 3");
    ASSERT_EQ(tensor_size(t), 24, "size should be 24 (2*3*4)");
    
    tensor_free(t);
}

TEST(test_tensor_create_4d_vision_style) {
    // Typical vision tensor: (batch, channels, height, width)
    int shape[] = {1, 3, 336, 336};
    Tensor* t = tensor_create(4, shape);
    
    ASSERT_NOT_NULL(t, "tensor_create should return non-NULL");
    ASSERT_EQ(t->ndim, 4, "ndim should be 4");
    ASSERT_EQ(tensor_size(t), 338688, "size should be 338688 (1*3*336*336)");
    
    tensor_free(t);
}

TEST(test_tensor_create_zero_size) {
    int shape[] = {0};
    Tensor* t = tensor_create(1, shape);
    
    // Should handle zero size gracefully
    ASSERT_NOT_NULL(t, "tensor_create should return non-NULL even for size 0");
    ASSERT_EQ(tensor_size(t), 0, "size should be 0");
    
    tensor_free(t);
}

// ============================================================================
// Tests for tensor operations
// ============================================================================

TEST(test_tensor_size_calculation) {
    int shape[] = {5, 10, 2};
    Tensor* t = tensor_create(3, shape);
    
    ASSERT_EQ(tensor_size(t), 100, "size should be 100 (5*10*2)");
    
    tensor_free(t);
}

TEST(test_tensor_shape_equality) {
    int shape1[] = {3, 4, 5};
    int shape2[] = {3, 4, 5};
    int shape3[] = {5, 4, 3};
    
    Tensor* t1 = tensor_create(3, shape1);
    Tensor* t2 = tensor_create(3, shape2);
    Tensor* t3 = tensor_create(3, shape3);
    
    ASSERT_EQ(tensor_shape_eq(t1, t2), 1, "t1 and t2 should have same shape");
    ASSERT_EQ(tensor_shape_eq(t1, t3), 0, "t1 and t3 should have different shape");
    
    tensor_free(t1);
    tensor_free(t2);
    tensor_free(t3);
}

TEST(test_tensor_fill_and_access) {
    int shape[] = {5};
    Tensor* t = tensor_create(1, shape);
    
    // Fill with pattern
    for (int i = 0; i < 5; i++) {
        t->data[i] = bf16_from_fp32((float)i * 0.5f);
    }
    
    // Verify
    for (int i = 0; i < 5; i++) {
        float expected = (float)i * 0.5f;
        float actual = bf16_to_fp32(t->data[i]);
        ASSERT_FLOAT_EQ(actual, expected, 0.01f, "tensor data should match");
    }
    
    tensor_free(t);
}

// ============================================================================
// Main test runner for tensor
// ============================================================================

int run_tensor_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;
    
    printf("=== Tensor Tests ===\n\n");
    
    // Creation tests
    printf("Creation tests:\n");
    RUN_TEST(test_tensor_create_1d);
    RUN_TEST(test_tensor_create_2d);
    RUN_TEST(test_tensor_create_3d);
    RUN_TEST(test_tensor_create_4d_vision_style);
    RUN_TEST(test_tensor_create_zero_size);
    
    // Operations tests
    printf("\nOperations tests:\n");
    RUN_TEST(test_tensor_size_calculation);
    RUN_TEST(test_tensor_shape_equality);
    RUN_TEST(test_tensor_fill_and_access);
    
    // Summary
    printf("\n=== Test Summary ===\n");
    printf("Total:  %d\n", tests_run);
    printf("Passed: %d\n", tests_passed);
    printf("Failed: %d\n", tests_failed);
    
    return tests_failed;
}
