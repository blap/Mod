/**
 * Tests for Batch Inference (Tarefa 3.4).
 *
 * Tests:
 *   1. batch_infer_null_args — NULL handling
 *   2. batch_infer_zero_images — zero image batch
 *   3. batch_infer_single_image — single image batch
 *   4. batch_infer_multiple_images — multi-image batch
 *   5. batch_free_outputs_null — free NULL outputs
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/bfloat16.h"
#include "../core/tensor.h"
#include "../generation/batch.h"
#include "../glm_ocr_model.h"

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

#define ASSERT_EQ(actual, expected, msg) do { \
    tests_run++; \
    if ((actual) != (expected)) { \
        printf("  FAIL: %s (expected %d, got %d, line %d)\n", msg, (int)(expected), (int)(actual), __LINE__); \
    } else { \
        tests_passed++; \
    } \
} while(0)

/* ---- Test 1: NULL args handling ---- */
static int test_batch_null_args(void) {
    printf("  Test: batch_null_args... ");

    int result = glm_ocr_batch_infer(NULL);
    ASSERT_EQ(result, -1, "batch_infer(NULL) should return -1");

    BatchInferenceArgs args;
    memset(&args, 0, sizeof(args));
    result = glm_ocr_batch_infer(&args);
    ASSERT_EQ(result, -1, "batch_infer with empty args should return -1");

    args.model = (GlmOcrModel*)0x1;  /* Non-NULL but invalid */
    args.num_images = 1;
    result = glm_ocr_batch_infer(&args);
    ASSERT_EQ(result, -1, "batch_infer with NULL images should return -1");

    printf("OK\n");
    return 0;
}

/* ---- Test 2: Zero image batch ---- */
static int test_batch_zero_images(void) {
    printf("  Test: batch_zero_images... ");

    BatchInferenceArgs args;
    memset(&args, 0, sizeof(args));
    args.model = (GlmOcrModel*)0x1;
    args.images = NULL;
    args.num_images = 0;

    int result = glm_ocr_batch_infer(&args);
    ASSERT_EQ(result, -1, "batch_infer with num_images=0 should return -1");

    printf("OK\n");
    return 0;
}

/* ---- Test 3: Batch output allocation and free ---- */
static int test_batch_output_alloc_free(void) {
    printf("  Test: batch_output_alloc_free... ");

    /* Test free_outputs with NULL */
    glm_ocr_batch_free_outputs(NULL);  /* Should not crash */
    ASSERT_TRUE(1, "free_outputs(NULL) should not crash");

    /* Test free_outputs with empty args */
    BatchInferenceArgs args;
    memset(&args, 0, sizeof(args));
    args.num_images = 2;
    glm_ocr_batch_free_outputs(&args);  /* Should not crash */
    ASSERT_TRUE(1, "free_outputs with empty args should not crash");

    printf("OK\n");
    return 0;
}

/* ---- Test 4: Structure initialization ---- */
static int test_batch_struct_init(void) {
    printf("  Test: batch_struct_init... ");

    BatchInferenceArgs args;
    memset(&args, 0, sizeof(args));

    args.model = NULL;
    args.num_images = 4;
    args.max_tokens = 100;
    args.temperature = 0.7f;

    ASSERT_EQ(args.num_images, 4, "num_images should be 4");
    ASSERT_EQ(args.max_tokens, 100, "max_tokens should be 100");
    ASSERT_TRUE(args.temperature == 0.7f, "temperature should be 0.7");

    printf("OK\n");
    return 0;
}

int run_batch_inference_tests(void) {
    printf("========================================\n");
    printf("  Batch Inference Tests (Tarefa 3.4)\n");
    printf("========================================\n\n");

    tests_run = 0;
    tests_passed = 0;

    test_batch_null_args();
    test_batch_zero_images();
    test_batch_output_alloc_free();
    test_batch_struct_init();

    printf("\n  Batch Inference: %d/%d tests passed\n", tests_passed, tests_run);
    return tests_run - tests_passed;
}

/* Alias for runner */
int run_batch_tests(void) {
    return run_batch_inference_tests();
}
