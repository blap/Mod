/**
 * Main test runner for GLM-OCR Generation components (Phase 1.6).
 */

#include <stdio.h>

extern int run_generation_tests(void);

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR Generation Tests (Phase 1.6)\n");
    printf("========================================\n\n");

    int total_failures = 0;
    total_failures += run_generation_tests();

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
