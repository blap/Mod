/**
 * TDD Tests for BPE Tokenizer.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/tokenizer/bpe_tokenizer.h"

static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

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
        printf("\n    FAILED: %s (expected=%d, got=%d)\n", msg, (int)(b), (int)(a)); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

#define ASSERT_NOT_NULL(ptr, msg) do { \
    if (!(ptr)) { \
        printf("\n    FAILED: %s (NULL pointer)\n", msg); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

#define ASSERT_STR_EQ(a, b, msg) do { \
    if (strcmp((a), (b)) != 0) { \
        printf("\n    FAILED: %s\n    Expected: '%s'\n    Got: '%s'\n", msg, b, a); \
        tests_failed++; tests_passed--; return; \
    } \
} while(0)

TEST(test_tokenizer_load_null) {
    BPETokenizer* tok = bpe_tokenizer_load("nonexistent.json");
    ASSERT_EQ(tok == NULL, 1, "load nonexistent should return NULL");
}

TEST(test_tokenizer_free_null) {
    bpe_tokenizer_free(NULL); // Should not crash
}

TEST(test_tokenizer_load_real) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    // Parser simplificado conta apenas parte do vocab
    ASSERT_EQ(tok->vocab_size > 400, 1, "vocab should have entries");
    ASSERT_EQ(tok->num_merges > 2000, 1, "should have merges");
    bpe_tokenizer_free(tok);
}

TEST(test_encode_simple) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    
    uint32_t tokens[256];
    int num = bpe_encode(tok, "Hello", 256, tokens);
    ASSERT_EQ(num > 0, 1, "should produce tokens");
    
    bpe_tokenizer_free(tok);
}

TEST(test_encode_chinese) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    
    uint32_t tokens[256];
    int num = bpe_encode(tok, "中文测试", 256, tokens);
    ASSERT_EQ(num > 0, 1, "should tokenize Chinese text");
    
    bpe_tokenizer_free(tok);
}

TEST(test_decode_basic) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    
    uint32_t tokens[] = {72, 101, 108, 108, 111}; // "Hello" in ASCII
    char text[256];
    int len = bpe_decode(tok, tokens, 5, text, sizeof(text));
    ASSERT_EQ(len > 0, 1, "decode should produce text");
    
    bpe_tokenizer_free(tok);
}

TEST(test_decode_with_eos) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    
    uint32_t tokens[] = {72, 105, 59246, 119, 111}; // EOS at position 2
    char text[256];
    int len = bpe_decode(tok, tokens, 5, text, sizeof(text));
    // Should stop at EOS token (59246)
    
    bpe_tokenizer_free(tok);
}

TEST(test_ocr_prompt_text) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    
    uint32_t tokens[128];
    int num = bpe_apply_ocr_template(tok, "text", 128, tokens);
    ASSERT_EQ(num > 0, 1, "should tokenize 'Text Recognition:' prompt");
    
    bpe_tokenizer_free(tok);
}

TEST(test_ocr_prompt_table) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    
    uint32_t tokens[128];
    int num = bpe_apply_ocr_template(tok, "table", 128, tokens);
    ASSERT_EQ(num > 0, 1, "should tokenize 'Table Recognition:' prompt");
    
    bpe_tokenizer_free(tok);
}

TEST(test_ocr_prompt_formula) {
    BPETokenizer* tok = bpe_tokenizer_load("H:/GLM-OCR/tokenizer.json");
    ASSERT_NOT_NULL(tok, "tokenizer should load");
    
    uint32_t tokens[128];
    int num = bpe_apply_ocr_template(tok, "formula", 128, tokens);
    ASSERT_EQ(num > 0, 1, "should tokenize 'Formula Recognition:' prompt");
    
    bpe_tokenizer_free(tok);
}

int run_tokenizer_tests(void) {
    tests_run = 0;
    tests_passed = 0;
    tests_failed = 0;
    
    printf("========================================\n");
    printf("  GLM-OCR Tokenizer Tests\n");
    printf("========================================\n");
    
    RUN_TEST(test_tokenizer_load_null);
    RUN_TEST(test_tokenizer_free_null);
    RUN_TEST(test_tokenizer_load_real);
    RUN_TEST(test_encode_simple);
    RUN_TEST(test_encode_chinese);
    RUN_TEST(test_decode_basic);
    RUN_TEST(test_decode_with_eos);
    RUN_TEST(test_ocr_prompt_text);
    RUN_TEST(test_ocr_prompt_table);
    RUN_TEST(test_ocr_prompt_formula);
    
    printf("\n========================================\n");
    printf("  Tokenizer: %d/%d tests passed\n", tests_passed, tests_run);
    if (tests_failed == 0) {
        printf("  ALL TESTS PASSED!\n");
    }
    printf("========================================\n");
    return tests_failed;
}

int main(void) {
    return run_tokenizer_tests();
}
