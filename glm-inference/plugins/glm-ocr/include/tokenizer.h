#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * BPE Tokenizer for GLM-OCR
 * 
 * Loads vocabulary from binary format (vocab.bin) and merges from
 * tokenizer_data.json. Implements full BPE encoding and ByteLevel decoding.
 */

/* Opaque tokenizer handle */
typedef struct BPETokenizer BPETokenizer;

/* Tokenization result */
typedef struct {
    int* tokens;       /* Array of token IDs */
    int  length;       /* Number of tokens */
    int  capacity;     /* Allocated capacity */
} TokenArray;

/**
 * Load tokenizer from data files.
 * @param tokenizer_data_path  Path to tokenizer_data.json (contains merges, added tokens, config)
 * @param vocab_bin_path       Path to vocab.bin (binary vocab file)
 * @returns Opaque tokenizer handle, or NULL on failure
 */
BPETokenizer* bpe_tokenizer_load(const char* tokenizer_data_path, const char* vocab_bin_path);

/**
 * Tokenize text into token IDs (BPE encoding).
 * @param tok      Tokenizer handle
 * @param text     Input text (UTF-8)
 * @param out_len  Output: number of tokens
 * @returns Dynamically allocated array of token IDs. Caller must free().
 */
int* bpe_tokenize(const BPETokenizer* tok, const char* text, int* out_len);

/**
 * Detokenize token IDs back to text (ByteLevel decoding).
 * @param tok     Tokenizer handle
 * @param tokens  Array of token IDs
 * @param len     Number of tokens
 * @returns Dynamically allocated string. Caller must free().
 */
char* bpe_detokenize(const BPETokenizer* tok, const int* tokens, int len);

/**
 * Apply chat template (simplified Jinja-like rendering).
 * Produces the same output as transformers' apply_chat_template.
 * @param tok                    Tokenizer handle
 * @param messages_json          JSON array of messages: [{"role":"user","content":"..."}]
 * @param add_generation_prompt  If non-zero, append assistant prompt suffix
 * @param out_len                Output: number of tokens
 * @returns Token IDs for the formatted prompt. Caller must free().
 */
int* apply_chat_template(const BPETokenizer* tok,
                         const char* messages_json,
                         int add_generation_prompt,
                         int* out_len);

/**
 * Apply chat template with raw text messages (no JSON needed).
 * @param tok                    Tokenizer handle
 * @param roles                  Array of role strings: ["user", "assistant", ...]
 * @param contents               Array of content strings
 * @param num_messages           Number of messages
 * @param add_generation_prompt  If non-zero, append assistant prompt suffix
 * @param out_len                Output: number of tokens
 * @returns Token IDs. Caller must free().
 */
int* apply_chat_template_raw(const BPETokenizer* tok,
                             const char** roles,
                             const char** contents,
                             int num_messages,
                             int add_generation_prompt,
                             int* out_len);

/**
 * Free tokenizer resources.
 */
void bpe_tokenizer_free(BPETokenizer* tok);

/**
 * Get special token ID by name.
 */
int bpe_get_special_token_id(const BPETokenizer* tok, const char* name);

/**
 * Get vocab size.
 */
int bpe_vocab_size(const BPETokenizer* tok);

/**
 * Tokenize and return TokenArray struct (convenience).
 */
TokenArray bpe_tokenize_array(const BPETokenizer* tok, const char* text);

/**
 * Free token array.
 */
void token_array_free(TokenArray arr);

#ifdef __cplusplus
}
#endif

#endif /* TOKENIZER_H */
