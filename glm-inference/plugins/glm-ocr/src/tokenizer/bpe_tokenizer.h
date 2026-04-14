#ifndef BPE_TOKENIZER_H
#define BPE_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>

#define MAX_VOCAB_SIZE 65536
#define MAX_MERGES 120000
#define MAX_TOKEN_LEN 512

typedef struct {
    uint32_t id;
    char str[MAX_TOKEN_LEN];
    int len;
} TokenEntry;

typedef struct {
    uint32_t first_id;
    uint32_t second_id;
    uint32_t merged_id;
} MergeRule;

typedef struct {
    TokenEntry* vocab;           // id → token string
    uint32_t vocab_size;
    MergeRule* merges;           // BPE merge rules
    uint32_t num_merges;
    uint32_t eos_token_ids[4];   // EOS tokens (59246, 59253, etc.)
    int num_eos_tokens;
    uint32_t pad_token_id;
    uint32_t image_token_id;
    uint32_t image_start_id;
    uint32_t image_end_id;
} BPETokenizer;

/**
 * Load tokenizer from HF tokenizer.json
 */
BPETokenizer* bpe_tokenizer_load(const char* path);

/**
 * Encode text → token IDs
 */
int bpe_encode(BPETokenizer* tok, const char* text, int max_tokens, uint32_t* out_tokens);

/**
 * Decode token IDs → text
 */
int bpe_decode(BPETokenizer* tok, const uint32_t* tokens, int num_tokens, char* out_text, int max_len);

/* Convert UTF-8 to Windows console code page (DRY: single conversion function) */
#ifdef _WIN32
int utf8_to_console(const char* utf8, char* out, int max_len);
#endif

/**
 * Apply chat template for OCR
 * prompt_type: "text", "table", "formula"
 */
int bpe_apply_ocr_template(BPETokenizer* tok, const char* prompt_type, int max_tokens, uint32_t* out_tokens);

/**
 * Free tokenizer
 */
void bpe_tokenizer_free(BPETokenizer* tok);

#endif
