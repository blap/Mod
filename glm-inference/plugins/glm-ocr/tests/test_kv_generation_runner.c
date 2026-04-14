/**
 * Runner for KV Cache + Generation Integration Tests.
 */

#include <stdio.h>

/* Test function from test_kv_generation.c */
extern int run_kv_generation_tests(void);

int main(void) {
    int failures = run_kv_generation_tests();
    
    if (failures == 0) {
        printf("\n========================================\n");
        printf("  ALL KV GENERATION TESTS PASSED\n");
        printf("========================================\n");
        return 0;
    } else {
        printf("\n========================================\n");
        printf("  %d TEST(S) FAILED\n", failures);
        printf("========================================\n");
        return 1;
    }
}
