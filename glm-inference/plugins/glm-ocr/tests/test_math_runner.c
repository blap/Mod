/**
 * Main test runner for GLM-OCR math components (Phase 1.2).
 *
 * Compiles and runs all math unit tests.
 */

#include <stdio.h>

extern int run_matmul_tests(void);
extern int run_elementwise_tests(void);
extern int run_softmax_tests(void);
extern int run_layernorm_tests(void);

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR Math Tests (Phase 1.2)\n");
    printf("========================================\n\n");

    int total_failures = 0;

    // Run matmul tests
    printf("========================================\n");
    printf("  Matmul Tests\n");
    printf("========================================\n\n");
    total_failures += run_matmul_tests();

    printf("\n");

    // Run elementwise tests
    printf("========================================\n");
    printf("  Elementwise Tests\n");
    printf("========================================\n\n");
    total_failures += run_elementwise_tests();

    printf("\n");

    // Run softmax tests
    printf("========================================\n");
    printf("  Softmax Tests\n");
    printf("========================================\n\n");
    total_failures += run_softmax_tests();

    printf("\n");

    // Run layernorm tests
    printf("========================================\n");
    printf("  LayerNorm Tests\n");
    printf("========================================\n\n");
    total_failures += run_layernorm_tests();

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
