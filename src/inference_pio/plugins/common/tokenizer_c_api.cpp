/**
 * Tokenizer C API Wrapper
 * 
 * Wraps C++ tokenizer with C API for DLL export.
 */

#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

__declspec(dllexport)
QwenTokenizer* tokenizer_create(const char* vocab_path) {
    return create_tokenizer(vocab_path);
}

__declspec(dllexport)
void tokenizer_destroy(QwenTokenizer* tokenizer) {
    destroy_tokenizer(tokenizer);
}

__declspec(dllexport)
size_t tok_get_vocab_size(const QwenTokenizer* tokenizer) {
    return get_tokenizer_vocab_size(tokenizer);
}

__declspec(dllexport)
int tok_is_initialized(const QwenTokenizer* tokenizer) {
    return tokenizer_is_initialized(tokenizer);
}

__declspec(dllexport)
int32_t* tokenizer_encode(
    QwenTokenizer* tokenizer,
    const char* text,
    size_t* num_tokens,
    int add_bos,
    int add_eos
) {
    return encode(tokenizer, text, num_tokens, add_bos, add_eos);
}

__declspec(dllexport)
char* tokenizer_decode(
    QwenTokenizer* tokenizer,
    const int32_t* tokens,
    size_t num_tokens
) {
    return decode(tokenizer, tokens, num_tokens);
}

__declspec(dllexport)
int32_t tok_get_eos(const QwenTokenizer* tokenizer) {
    return tokenizer_get_eos(tokenizer);
}

__declspec(dllexport)
int32_t tok_get_bos(const QwenTokenizer* tokenizer) {
    return tokenizer_get_bos(tokenizer);
}

__declspec(dllexport)
void tokenizer_free_string(char* str) {
    free_string(str);
}

__declspec(dllexport)
void tokenizer_free_int_array(int32_t* arr) {
    free_int_array(arr);
}

#ifdef __cplusplus
}
#endif
