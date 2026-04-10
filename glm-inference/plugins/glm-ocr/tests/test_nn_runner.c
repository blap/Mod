/**
 * Main test runner for GLM-OCR neural network components (Phase 1.3).
 */

#include <stdio.h>

extern int run_linear_tests(void);
extern int run_conv_tests(void);
extern int run_rope_tests(void);
extern int run_attention_tests(void);

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR NN Tests (Phase 1.3)\n");
    printf("========================================\n\n");

    int total_failures = 0;

    printf("========================================\n");
    printf("  Linear Layer Tests\n");
    printf("========================================\n\n");
    total_failures += run_linear_tests();

    printf("\n");
    printf("========================================\n");
    printf("  Convolution Tests\n");
    printf("========================================\n\n");
    total_failures += run_conv_tests();

    printf("\n");
    printf("========================================\n");
    printf("  RoPE Tests\n");
    printf("========================================\n\n");
    total_failures += run_rope_tests();

    printf("\n");
    printf("========================================\n");
    printf("  Attention Tests\n");
    printf("========================================\n\n");
    total_failures += run_attention_tests();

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
