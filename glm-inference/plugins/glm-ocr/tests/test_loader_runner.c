/**
 * Main test runner for GLM-OCR Loader & Model components (Phase 1.7).
 */

#include <stdio.h>

extern int run_loader_model_tests(void);

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR Loader & Model Tests (Phase 1.7)\n");
    printf("========================================\n\n");

    int total_failures = 0;
    total_failures += run_loader_model_tests();

    printf("\n");
    printf("========================================\n");
    printf("  Overall Summary\n");
    printf("========================================\n");

    if (total_failures == 0) {
        printf("  ALL TESTS PASSED!\n");
    } else {
        printf("  %d test(s) FAILED\n", total_failures);
    }

    printf("========================================\n");

    return total_failures > 0 ? 1 : 0;
}
