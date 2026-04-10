/**
 * Main test runner for GLM-OCR Vision Encoder components (Phase 1.4).
 */

#include <stdio.h>

extern int run_patch_embed_tests(void);
extern int run_vision_block_tests(void);
extern int run_patch_merger_tests(void);
extern int run_vision_model_tests(void);

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR Vision Tests (Phase 1.4)\n");
    printf("========================================\n\n");

    int total_failures = 0;

    total_failures += run_patch_embed_tests();
    printf("\n");
    total_failures += run_vision_block_tests();
    printf("\n");
    total_failures += run_patch_merger_tests();
    printf("\n");
    total_failures += run_vision_model_tests();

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
