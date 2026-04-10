/**
 * Test runner for batch inference tests.
 */
extern int run_batch_tests(void);

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR Batch Inference Tests\n");
    printf("========================================\n\n");

    int failures = run_batch_tests();

    printf("\n========================================\n");
    if (failures == 0) {
        printf("  ALL TESTS PASSED!\n");
    } else {
        printf("  %d TEST(S) FAILED!\n", failures);
    }
    printf("========================================\n");

    return failures > 0 ? 1 : 0;
}
