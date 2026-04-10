/**
 * Main test runner for GLM-OCR core components.
 * 
 * Compiles and runs all unit tests.
 * Following TDD: tests should fail first, then pass after implementation.
 */

#include <stdio.h>

// We'll compile the tests separately and link them together
// This is just the entry point

extern int run_bfloat16_tests(void);
extern int run_tensor_tests(void);

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR Core Tests (TDD)\n");
    printf("========================================\n\n");
    
    int total_failures = 0;
    
    // Run bfloat16 tests
    printf("========================================\n");
    printf("  bfloat16 Tests\n");
    printf("========================================\n\n");
    total_failures += run_bfloat16_tests();
    
    printf("\n");
    
    // Run tensor tests
    printf("========================================\n");
    printf("  Tensor Tests\n");
    printf("========================================\n\n");
    total_failures += run_tensor_tests();
    
    printf("\n");
    printf("========================================\n");
    printf("  Overall Summary\n");
    printf("========================================\n");
    
    if (total_failures == 0) {
        printf("  ALL TESTS PASSED! ✓\n");
    } else {
        printf("  %d test(s) FAILED ✗\n", total_failures);
    }
    
    printf("========================================\n");
    
    return total_failures > 0 ? 1 : 0;
}
