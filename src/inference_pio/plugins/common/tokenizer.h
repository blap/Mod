/**
 * Qwen3-VL-2B Tokenizer - C API
 *
 * High-performance BPE tokenizer for Qwen3-VL-2B model.
 * Vocabulary size: 151936 tokens
 *
 * Special tokens:
 * - BOS: 151643
 * - EOS: 151645
 * - PAD: 151643
 * - UNK: 151643
 *
 * Usage:
 *   QwenTokenizer* tokenizer = create_tokenizer("vocab.json");
 *   int32_t* tokens = encode(tokenizer, "Hello world", &num_tokens, 1, 0);
 *   char* text = decode(tokenizer, tokens, num_tokens);
 *   destroy_tokenizer(tokenizer);
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libtokenizer.dll tokenizer.cpp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libtokenizer.so tokenizer.cpp -std=c++17
 */

#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

// Export macro for Windows DLL
#ifdef _WIN32
#define TOKENIZER_EXPORT __declspec(dllexport)
#else
#define TOKENIZER_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Constants
// ============================================================================

#define QWEN_VOCAB_SIZE 151936
#define QWEN_BOS_TOKEN 151643
#define QWEN_EOS_TOKEN 151645
#define QWEN_PAD_TOKEN 151643
#define QWEN_UNK_TOKEN 151643
#define MAX_TOKEN_LEN 256
#define MAX_MERGE_LEN 512

// ============================================================================
// Data Structures
// ============================================================================

/**
 * Qwen3-VL Tokenizer structure.
 */
typedef struct QwenTokenizer {
    // Vocabulary
    char** vocab;           // Array of token strings
    size_t vocab_size;      // Should be 151936
    
    // BPE merges
    char** merges;          // Array of merge rules
    size_t num_merges;      // Number of merge rules
    
    // Special tokens
    int32_t pad_token;
    int32_t eos_token;
    int32_t bos_token;
    int32_t unk_token;
    
    // Cache for fast lookup (optional)
    void* vocab_hash;       // Hash table for O(1) lookup
    
    // State
    int initialized;        // 1 if loaded successfully
} QwenTokenizer;

// ============================================================================
// Creation / Destruction
// ============================================================================

/**
 * Create tokenizer from vocabulary file.
 *
 * @param vocab_path Path to vocabulary file (JSON or TXT, one token per line)
 * @return Pointer to QwenTokenizer, or NULL on failure
 */
TOKENIZER_EXPORT QwenTokenizer* create_tokenizer(const char* vocab_path);

/**
 * Create tokenizer from vocabulary and merges files.
 *
 * @param vocab_path Path to vocabulary file
 * @param merges_path Path to BPE merges file (one merge per line: "tokenA tokenB")
 * @return Pointer to QwenTokenizer, or NULL on failure
 */
TOKENIZER_EXPORT QwenTokenizer* create_tokenizer_from_files(
    const char* vocab_path,
    const char* merges_path
);

/**
 * Destroy tokenizer and free all memory.
 *
 * @param tokenizer Pointer to QwenTokenizer
 */
TOKENIZER_EXPORT void destroy_tokenizer(QwenTokenizer* tokenizer);

/**
 * Check if tokenizer is initialized.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @return 1 if initialized, 0 otherwise
 */
TOKENIZER_EXPORT int tokenizer_is_initialized(const QwenTokenizer* tokenizer);

// ============================================================================
// Encoding (Text -> Tokens)
// ============================================================================

/**
 * Tokenize text to token IDs (without special tokens).
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param text Input text string (UTF-8)
 * @param num_tokens Output: number of tokens generated
 * @return Array of token IDs (caller must free), or NULL on failure
 */
TOKENIZER_EXPORT int32_t* tokenize(
    QwenTokenizer* tokenizer,
    const char* text,
    size_t* num_tokens
);

/**
 * Encode text to token IDs with optional special tokens.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param text Input text string (UTF-8)
 * @param num_tokens Output: number of tokens generated
 * @param add_bos Add BOS token at beginning if 1
 * @param add_eos Add EOS token at end if 1
 * @return Array of token IDs (caller must free), or NULL on failure
 */
TOKENIZER_EXPORT int32_t* encode(
    QwenTokenizer* tokenizer,
    const char* text,
    size_t* num_tokens,
    int add_bos,
    int add_eos
);

/**
 * Encode batch of texts.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param texts Array of text strings
 * @param num_texts Number of texts
 * @param add_bos Add BOS token if 1
 * @param add_eos Add EOS token if 1
 * @return Array of token arrays (caller must free each and the array)
 */
TOKENIZER_EXPORT int32_t** encode_batch(
    QwenTokenizer* tokenizer,
    const char** texts,
    size_t num_texts,
    int add_bos,
    int add_eos
);

// ============================================================================
// Decoding (Tokens -> Text)
// ============================================================================

/**
 * Detokenize token IDs to text.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param tokens Array of token IDs
 * @param num_tokens Number of tokens
 * @return Decoded text string (caller must free with free_string())
 */
TOKENIZER_EXPORT char* detokenize(
    QwenTokenizer* tokenizer,
    const int32_t* tokens,
    size_t num_tokens
);

/**
 * Decode token IDs to text (alias for detokenize).
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param tokens Array of token IDs (can be -1 terminated)
 * @param num_tokens Number of tokens (use -1 for -1 terminated)
 * @return Decoded text string (caller must free with free_string())
 */
TOKENIZER_EXPORT char* decode(
    QwenTokenizer* tokenizer,
    const int32_t* tokens,
    size_t num_tokens
);

/**
 * Decode batch of token arrays.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param token_arrays Array of token arrays
 * @param num_arrays Number of arrays
 * @return Array of strings (caller must free each and the array)
 */
TOKENIZER_EXPORT char** decode_batch(
    QwenTokenizer* tokenizer,
    const int32_t** token_arrays,
    size_t num_arrays
);

/**
 * Decode single token ID to string.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param token_id Token ID to decode
 * @return Token string (caller must free with free_string())
 */
TOKENIZER_EXPORT char* decode_token(
    QwenTokenizer* tokenizer,
    int32_t token_id
);

// ============================================================================
// Special Tokens
// ============================================================================

/**
 * Get BOS token ID.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @return BOS token ID (default: 151643)
 */
TOKENIZER_EXPORT int32_t tokenizer_get_bos(const QwenTokenizer* tokenizer);

/**
 * Get EOS token ID.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @return EOS token ID (default: 151645)
 */
TOKENIZER_EXPORT int32_t tokenizer_get_eos(const QwenTokenizer* tokenizer);

/**
 * Get PAD token ID.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @return PAD token ID (default: 151643)
 */
TOKENIZER_EXPORT int32_t tokenizer_get_pad(const QwenTokenizer* tokenizer);

/**
 * Get UNK token ID.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @return UNK token ID (default: 151643)
 */
TOKENIZER_EXPORT int32_t tokenizer_get_unk(const QwenTokenizer* tokenizer);

/**
 * Get vocabulary size.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @return Vocabulary size
 */
TOKENIZER_EXPORT size_t tokenizer_get_vocab_size(const QwenTokenizer* tokenizer);

/**
 * Check if token ID is a special token.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param token_id Token ID to check
 * @return 1 if special token, 0 otherwise
 */
TOKENIZER_EXPORT int tokenizer_is_special(const QwenTokenizer* tokenizer, int32_t token_id);

// ============================================================================
// Utilities
// ============================================================================

/**
 * Get vocabulary size.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @return Vocabulary size (should be 151936)
 */
TOKENIZER_EXPORT size_t get_tokenizer_vocab_size(const QwenTokenizer* tokenizer);

/**
 * Get token string by ID.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param token_id Token ID
 * @return Token string (do not free, owned by tokenizer)
 */
TOKENIZER_EXPORT const char* get_token_by_id(const QwenTokenizer* tokenizer, int32_t token_id);

/**
 * Get token ID by string.
 *
 * @param tokenizer Pointer to QwenTokenizer
 * @param token Token string
 * @return Token ID, or -1 if not found
 */
TOKENIZER_EXPORT int32_t get_id_by_token(const QwenTokenizer* tokenizer, const char* token);

/**
 * Free string returned by tokenizer.
 *
 * @param str String to free
 */
TOKENIZER_EXPORT void free_string(char* str);

/**
 * Free int array returned by tokenizer.
 *
 * @param arr Array to free
 */
TOKENIZER_EXPORT void free_int_array(int32_t* arr);

/**
 * Free batch of token arrays.
 *
 * @param arrays Array of token arrays
 * @param num_arrays Number of arrays
 */
TOKENIZER_EXPORT void free_token_batch(int32_t** arrays, size_t num_arrays);

/**
 * Free batch of strings.
 *
 * @param strings Array of strings
 * @param num_strings Number of strings
 */
TOKENIZER_EXPORT void free_string_batch(char** strings, size_t num_strings);

#ifdef __cplusplus
}
#endif

#endif // TOKENIZER_H
