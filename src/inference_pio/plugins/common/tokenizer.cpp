/**
 * Tokenizer vocabulary parser
 * 
 * Supported formats:
 * 1. JSON (HuggingFace tokenizer.json) - PRIMARY
 * 2. TXT (vocab_indexed.txt) - FALLBACK for performance
 * 
 * UTF-8 Support: Full (1-4 byte sequences)
 * Fixed: 2026-03-13 - UTF-8 pointer advancement bug
 */

#include "tokenizer.h"
#include "exports.h"

// Ensure C linkage and export for Windows
#ifdef _WIN32
#define EXPORT_FUNC extern "C" __declspec(dllexport)
#else
#define EXPORT_FUNC extern "C"
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <windows.h>
#include <ctype.h>
#include <math.h>

#ifdef __cplusplus
#include <unordered_map>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>

using namespace std;
#endif

// ============================================================================
// Simple JSON Parser for HuggingFace tokenizer.json format
// ============================================================================

/**
 * Skip whitespace in JSON string
 */
static const char* skip_whitespace(const char* p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

/**
 * Parse a JSON string value (assumes p points to opening quote)
 * Returns allocated string (caller must free)
 *
 * Handles escape sequences:
 * - Simple: \n, \t, \r, \\, \"
 * - Unicode: \uXXXX (converts to UTF-8)
 */
static char* parse_json_string(const char** pp) {
    const char* p = *pp;

    if (*p != '"') return NULL;
    p++; // Skip opening quote

    const char* start = p;
    size_t len = 0;

    // First pass: calculate required length
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            if (!*p) break;
            len++;
            p++;
        } else if ((unsigned char)*p >= 0x80) {
            unsigned char c = (unsigned char)*p;
            if ((c & 0xE0) == 0xC0) {
                len++;
                p += 2;
            } else if ((c & 0xF0) == 0xE0) {
                len++;
                p += 3;
            } else if ((c & 0xF8) == 0xF0) {
                len++;
                p += 4;
            } else {
                len++;
                p++;
            }
        } else {
            len++;
            p++;
        }
    }

    if (*p != '"') return NULL;

    // Allocate result
    char* result = (char*)malloc(len + 10);
    if (!result) return NULL;

    // Second pass: copy string with escape handling
    p = start;
    char* dst = result;
    while (*p && *p != '"') {
        if (*p == '\\' && *(p+1)) {
            p++;
            switch (*p) {
                case 'n': *dst++ = '\n'; break;
                case 't': *dst++ = '\t'; break;
                case 'r': *dst++ = '\r'; break;
                case '\\': *dst++ = '\\'; break;
                case '"': *dst++ = '"'; break;
                case '/': *dst++ = '/'; break;
                case 'b': *dst++ = '\b'; break;
                case 'f': *dst++ = '\f'; break;
                case 'u': {
                    // Parse \uXXXX Unicode escape
                    if (*(p+1) && *(p+2) && *(p+3) && *(p+4)) {
                        char hex[5] = {p[1], p[2], p[3], p[4], '\0'};
                        unsigned int codepoint = (unsigned int)strtoul(hex, NULL, 16);

                        // Convert to UTF-8
                        if (codepoint < 0x80) {
                            *dst++ = (char)codepoint;
                        } else if (codepoint < 0x800) {
                            *dst++ = (char)(0xC0 | (codepoint >> 6));
                            *dst++ = (char)(0x80 | (codepoint & 0x3F));
                        } else {
                            *dst++ = (char)(0xE0 | (codepoint >> 12));
                            *dst++ = (char)(0x80 | ((codepoint >> 6) & 0x3F));
                            *dst++ = (char)(0x80 | (codepoint & 0x3F));
                        }
                        p += 4;
                    }
                    break;
                }
                default: *dst++ = *p; break;
            }
            p++;
        } else {
            *dst++ = *p++;
        }
    }
    *dst = '\0';

    if (*p == '"') p++;
    *pp = p;

    return result;
}

/**
 * Parse a JSON integer value
 */
static int parse_json_int(const char** pp) {
    const char* p = *pp;
    p = skip_whitespace(p);

    int sign = 1;
    if (*p == '-') {
        sign = -1;
        p++;
    }

    int value = 0;
    while (*p >= '0' && *p <= '9') {
        value = value * 10 + (*p - '0');
        p++;
    }

    *pp = p;
    return sign * value;
}

/**
 * Find key in JSON object and return pointer to its value
 * Format: "...\"key\": value..."
 */
static const char* find_json_key(const char* json, const char* key) {
    if (!json || !key) return NULL;

    char search_pattern[1024];
    snprintf(search_pattern, sizeof(search_pattern), "\"%s\"", key);

    const char* p = strstr(json, search_pattern);
    if (!p) {
        return NULL;
    }

    p += strlen(search_pattern);
    p = skip_whitespace(p);
    
    if (*p != ':') {
        return NULL;
    }
    p++;

    return skip_whitespace(p);
}

// ============================================================================
// Vocabulary Parsing
// ============================================================================

/**
 * Parse vocabulary from TXT format
 * Two supported formats:
 * 1. Indexed: "token<TAB>index" (one per line)
 * 2. Simple: "token" (one per line, index is implicit)
 *
 * Returns number of tokens loaded, or -1 on error
 * Sets *vocab_out to allocated vocab array (caller must free)
 * Sets *vocab_size_out to vocabulary size
 */
static int parse_vocab_txt(const char* txt_path, char*** vocab_out, size_t* vocab_size_out) {
    if (!txt_path || !vocab_out || !vocab_size_out) {
        return -1;
    }

    FILE* file = fopen(txt_path, "rb");
    if (!file) {
        fprintf(stderr, "[Tokenizer] ERROR: Cannot open vocab file: %s\n", txt_path);
        return -1;
    }

    const size_t MAX_VOCAB_SIZE = QWEN_VOCAB_SIZE;
    char** vocab = (char**)calloc(MAX_VOCAB_SIZE, sizeof(char*));
    if (!vocab) {
        fprintf(stderr, "[Tokenizer] ERROR: Failed to allocate vocab array\n");
        fclose(file);
        return -1;
    }

    char line[4096];
    int count = 0;
    int max_index = -1;

    while (fgets(line, sizeof(line), file)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r')) {
            line[--len] = '\0';
        }

        if (len == 0) continue;

        char* tab_pos = strchr(line, '\t');
        char* token_str;
        int index;

        if (tab_pos) {
            *tab_pos = '\0';
            token_str = line;
            index = atoi(tab_pos + 1);
        } else {
            token_str = line;
            index = count;
        }

        if (index < 0 || index >= (int)MAX_VOCAB_SIZE) {
            fprintf(stderr, "[Tokenizer] WARNING: Skipping token with invalid index %d\n", index);
            continue;
        }

        vocab[index] = (char*)malloc(len + 1);
        if (!vocab[index]) {
            fprintf(stderr, "[Tokenizer] ERROR: Failed to allocate token string\n");
            break;
        }
        strcpy(vocab[index], token_str);

        if (index > max_index) {
            max_index = index;
        }
        count++;
    }

    fclose(file);

    *vocab_out = vocab;
    *vocab_size_out = (size_t)(max_index + 1);

    return count;
}

/**
 * Parse vocabulary from HuggingFace tokenizer.json format
 * Expected format: {"model": {"vocab": {"token1": 0, "token2": 1, ...}}}
 * Or flat format: {"vocab": {"token1": 0, "token2": 1, ...}}
 *
 * Returns number of tokens loaded, or -1 on error
 * Sets *vocab_out to allocated vocab array (caller must free)
 * Sets *vocab_size_out to vocabulary size
 */
static int parse_vocab_json(const char* json_content, char*** vocab_out, size_t* vocab_size_out) {
    if (!json_content || !vocab_out || !vocab_size_out) {
        return -1;
    }

    const char* p = json_content;
    int found_vocab = 0;

    // Try nested format: {"model": {"vocab": {...}}}
    const char* model_ptr = find_json_key(json_content, "model");
    if (model_ptr && *model_ptr == '{') {
        const char* vocab_ptr = find_json_key(model_ptr, "vocab");
        if (vocab_ptr) {
            p = vocab_ptr;
            found_vocab = 1;
        }
    }

    // Try flat format: {"vocab": {...}}
    if (!found_vocab) {
        const char* vocab_ptr = find_json_key(json_content, "vocab");
        if (vocab_ptr) {
            p = vocab_ptr;
            found_vocab = 1;
        }
    }

    if (!found_vocab) {
        // Direct format: {"token": index, ...}
        p = json_content;
    }

    if (*p != '{') {
        fprintf(stderr, "[Tokenizer] ERROR: Could not find vocab object in JSON\n");
        return -1;
    }
    p++;

    const size_t MAX_VOCAB_SIZE = QWEN_VOCAB_SIZE;
    char** vocab = (char**)calloc(MAX_VOCAB_SIZE, sizeof(char*));
    if (!vocab) {
        fprintf(stderr, "[Tokenizer] ERROR: Failed to allocate vocab array\n");
        return -1;
    }

    int count = 0;
    int max_index = -1;

    while (*p && *p != '}') {
        p = skip_whitespace(p);
        if (*p == '}') break;

        char* token = parse_json_string(&p);
        if (!token) {
            fprintf(stderr, "[Tokenizer] ERROR: Failed to parse token string\n");
            break;
        }

        if (*p != ':') {
            free(token);
            fprintf(stderr, "[Tokenizer] ERROR: Expected ':' after token\n");
            break;
        }
        p++;

        p = skip_whitespace(p);

        int index = parse_json_int(&p);
        if (index < 0 || index >= (int)MAX_VOCAB_SIZE) {
            fprintf(stderr, "[Tokenizer] WARNING: Skipping token with invalid index %d\n", index);
            free(token);
        } else {
            vocab[index] = token;
            if (index > max_index) {
                max_index = index;
            }
            count++;
        }

        p = skip_whitespace(p);
        if (*p == ',') {
            p++;
        }
    }

    *vocab_out = vocab;
    *vocab_size_out = (size_t)(max_index + 1);

    return count;
}

// ============================================================================
// Internal Structures (C++ only)
// ============================================================================

#ifdef __cplusplus

struct TokenizerInternal {
    unordered_map<string, int> token_to_id;
    unordered_map<int, string> id_to_token;
    vector<pair<string, string>> bpe_merges;

    int bos_token;
    int eos_token;
    int pad_token;
    int unk_token;
};

#endif

// ============================================================================
// Helper Functions
// ============================================================================

static char* duplicate_string(const char* str) {
    if (!str) return NULL;
    size_t len = strlen(str);
    char* dup = (char*)malloc(len + 1);
    if (dup) {
        strcpy(dup, str);
    }
    return dup;
}

static void trim_newline(char* str) {
    if (!str) return;
    size_t len = strlen(str);
    while (len > 0 && (str[len-1] == '\n' || str[len-1] == '\r' || str[len-1] == ' ')) {
        str[--len] = '\0';
    }
}

// ============================================================================
// Creation / Destruction
// ============================================================================

EXPORT_FUNC QwenTokenizer* create_tokenizer(const char* vocab_path) {
    return create_tokenizer_from_files(vocab_path, NULL);
}

EXPORT_FUNC QwenTokenizer* create_tokenizer_from_files(
    const char* vocab_path,
    const char* merges_path
) {
    if (!vocab_path) {
        fprintf(stderr, "[Tokenizer] ERROR: vocab_path is NULL\n");
        return NULL;
    }

    QwenTokenizer* tokenizer = (QwenTokenizer*)calloc(1, sizeof(QwenTokenizer));
    if (!tokenizer) {
        fprintf(stderr, "[Tokenizer] ERROR: Failed to allocate memory\n");
        return NULL;
    }

    tokenizer->bos_token = QWEN_BOS_TOKEN;
    tokenizer->eos_token = QWEN_EOS_TOKEN;
    tokenizer->pad_token = QWEN_PAD_TOKEN;
    tokenizer->unk_token = QWEN_UNK_TOKEN;
    tokenizer->vocab = NULL;
    tokenizer->vocab_size = 0;
    tokenizer->merges = NULL;
    tokenizer->num_merges = 0;
    tokenizer->vocab_hash = NULL;
    tokenizer->initialized = 0;

    const char* ext = strrchr(vocab_path, '.');
    int is_json = (ext && (strcmp(ext, ".json") == 0));
    int is_txt = (ext && (strcmp(ext, ".txt") == 0));

    if (is_json) {
        // JSON Format (HuggingFace tokenizer.json) - PRIMARY
        // Try pre-converted TXT first for performance
        fprintf(stderr, "[Tokenizer] Loading JSON vocabulary: %s\n", vocab_path);

        char txt_path[1024];
        snprintf(txt_path, sizeof(txt_path), "%s", vocab_path);
        char* json_pos = strstr(txt_path, "tokenizer.json");
        if (json_pos) {
            strcpy(json_pos, "vocab_indexed.txt");
        }

        char** vocab = NULL;
        size_t vocab_size = 0;
        int count = -1;

        // Try TXT fallback first (faster)
        FILE* test_file = fopen(txt_path, "r");
        if (test_file) {
            fclose(test_file);
            count = parse_vocab_txt(txt_path, &vocab, &vocab_size);
        }

        // If TXT not available, parse JSON directly
        if (count < 0 || !vocab) {
            FILE* vocab_file = fopen(vocab_path, "rb");
            if (!vocab_file) {
                fprintf(stderr, "[Tokenizer] ERROR: Cannot open vocabulary file: %s\n", vocab_path);
                free(tokenizer);
                return NULL;
            }

            fseek(vocab_file, 0, SEEK_END);
            long file_size = ftell(vocab_file);
            fseek(vocab_file, 0, SEEK_SET);

            if (file_size <= 0) {
                fprintf(stderr, "[Tokenizer] ERROR: Vocabulary file is empty\n");
                fclose(vocab_file);
                free(tokenizer);
                return NULL;
            }

            char* json_content = (char*)malloc(file_size + 1);
            if (!json_content) {
                fprintf(stderr, "[Tokenizer] ERROR: Failed to allocate JSON buffer\n");
                fclose(vocab_file);
                free(tokenizer);
                return NULL;
            }

            size_t bytes_read = fread(json_content, 1, file_size, vocab_file);
            json_content[bytes_read] = '\0';
            fclose(vocab_file);

            count = parse_vocab_json(json_content, &vocab, &vocab_size);
            free(json_content);
        }

        if (count < 0 || !vocab) {
            fprintf(stderr, "[Tokenizer] ERROR: Failed to parse vocabulary\n");
            free(tokenizer);
            return NULL;
        }

        tokenizer->vocab = vocab;
        tokenizer->vocab_size = vocab_size;

    } else if (is_txt) {
        // TXT Format - FALLBACK for performance
        fprintf(stderr, "[Tokenizer] Loading TXT vocabulary: %s\n", vocab_path);

        char** vocab = NULL;
        size_t vocab_size = 0;
        int count = parse_vocab_txt(vocab_path, &vocab, &vocab_size);

        if (count < 0 || !vocab) {
            fprintf(stderr, "[Tokenizer] ERROR: Failed to parse TXT vocabulary\n");
            free(tokenizer);
            return NULL;
        }

        tokenizer->vocab = vocab;
        tokenizer->vocab_size = vocab_size;
    }

    // Load BPE merges if provided
    if (merges_path) {
        FILE* merges_file = fopen(merges_path, "r");
        if (!merges_file) {
            fprintf(stderr, "[Tokenizer] WARNING: Cannot open merges file: %s\n", merges_path);
        } else {
            size_t merge_count = 0;
            char line[MAX_TOKEN_LEN];
            while (fgets(line, sizeof(line), merges_file)) {
                merge_count++;
            }
            rewind(merges_file);

            tokenizer->merges = (char**)malloc(merge_count * sizeof(char*));
            if (!tokenizer->merges) {
                fprintf(stderr, "[Tokenizer] WARNING: Failed to allocate merges array\n");
            } else {
                size_t m = 0;
                while (fgets(line, sizeof(line), merges_file) && m < merge_count) {
                    trim_newline(line);
                    if (strlen(line) > 0) {
                        tokenizer->merges[m] = duplicate_string(line);
                        if (tokenizer->merges[m]) {
                            m++;
                        }
                    }
                }
                tokenizer->num_merges = m;
            }
            fclose(merges_file);
        }
    }

    tokenizer->initialized = 1;

    printf("[Tokenizer] Loaded %zu tokens, %zu merges\n",
           tokenizer->vocab_size, tokenizer->num_merges);
    printf("[Tokenizer] Special tokens: BOS=%d, EOS=%d, PAD=%d, UNK=%d\n",
           tokenizer->bos_token, tokenizer->eos_token,
           tokenizer->pad_token, tokenizer->unk_token);

    return tokenizer;
}

EXPORT_FUNC void destroy_tokenizer(QwenTokenizer* tokenizer) {
    if (!tokenizer) return;

    if (tokenizer->vocab) {
        for (size_t i = 0; i < tokenizer->vocab_size; i++) {
            if (tokenizer->vocab[i]) {
                free(tokenizer->vocab[i]);
            }
        }
        free(tokenizer->vocab);
    }

    if (tokenizer->merges) {
        for (size_t i = 0; i < tokenizer->num_merges; i++) {
            if (tokenizer->merges[i]) {
                free(tokenizer->merges[i]);
            }
        }
        free(tokenizer->merges);
    }

    if (tokenizer->vocab_hash) {
        free(tokenizer->vocab_hash);
    }

    free(tokenizer);
}

EXPORT_FUNC int tokenizer_is_initialized(const QwenTokenizer* tokenizer) {
    return tokenizer ? tokenizer->initialized : 0;
}

// ============================================================================
// BPE Tokenization (Internal)
// ============================================================================

#ifdef __cplusplus

static vector<string> split_into_chars(const string& text) {
    vector<string> chars;

    for (size_t i = 0; i < text.size(); ) {
        size_t char_len = 1;
        if ((text[i] & 0x80) == 0) {
            char_len = 1;
        } else if ((text[i] & 0xE0) == 0xC0) {
            char_len = 2;
        } else if ((text[i] & 0xF0) == 0xE0) {
            char_len = 3;
        } else if ((text[i] & 0xF8) == 0xF0) {
            char_len = 4;
        }

        if (i + char_len <= text.size()) {
            chars.push_back(text.substr(i, char_len));
            i += char_len;
        } else {
            i++;
        }
    }

    return chars;
}

static void apply_bpe_merges(
    vector<string>& tokens,
    const vector<pair<string, string>>& merges
) {
    for (const auto& merge : merges) {
        bool changed = true;
        while (changed) {
            changed = false;

            for (size_t i = 0; i < tokens.size() - 1; i++) {
                if (tokens[i] == merge.first && tokens[i+1] == merge.second) {
                    tokens[i] = tokens[i] + tokens[i+1];
                    tokens.erase(tokens.begin() + i + 1);
                    changed = true;
                    break;
                }
            }
        }
    }
}

#endif

// Simple word-level tokenization (fallback)
static int32_t* simple_tokenize(
    QwenTokenizer* tokenizer,
    const char* text,
    size_t* num_tokens
) {
    if (!tokenizer || !text || !num_tokens) {
        if (num_tokens) *num_tokens = 0;
        return NULL;
    }

#ifdef __cplusplus
    TokenizerInternal* internal = (TokenizerInternal*)tokenizer->vocab_hash;

    vector<int32_t> token_ids;
    string text_str(text);
    string word;

    for (char c : text_str) {
        if (isspace((unsigned char)c)) {
            if (!word.empty()) {
                int32_t id = -1;

                if (internal && !internal->token_to_id.empty()) {
                    auto it = internal->token_to_id.find(word);
                    if (it != internal->token_to_id.end()) {
                        id = it->second;
                    }
                } else {
                    for (size_t i = 0; i < tokenizer->vocab_size; i++) {
                        if (tokenizer->vocab[i] && strcmp(tokenizer->vocab[i], word.c_str()) == 0) {
                            id = (int32_t)i;
                            break;
                        }
                    }
                }

                if (id >= 0) {
                    token_ids.push_back(id);
                } else {
                    for (char wc : word) {
                        string char_str(1, wc);
                        int32_t char_id = -1;

                        if (internal && !internal->token_to_id.empty()) {
                            auto it = internal->token_to_id.find(char_str);
                            if (it != internal->token_to_id.end()) {
                                char_id = it->second;
                            }
                        } else {
                            for (size_t i = 0; i < tokenizer->vocab_size; i++) {
                                if (tokenizer->vocab[i] && strcmp(tokenizer->vocab[i], char_str.c_str()) == 0) {
                                    char_id = (int32_t)i;
                                    break;
                                }
                            }
                        }

                        if (char_id >= 0) {
                            token_ids.push_back(char_id);
                        } else {
                            token_ids.push_back(tokenizer->unk_token);
                        }
                    }
                }

                word.clear();
            }
        } else {
            word += c;
        }
    }

    if (!word.empty()) {
        int32_t id = -1;

        if (internal && !internal->token_to_id.empty()) {
            auto it = internal->token_to_id.find(word);
            if (it != internal->token_to_id.end()) {
                id = it->second;
            }
        } else {
            for (size_t i = 0; i < tokenizer->vocab_size; i++) {
                if (tokenizer->vocab[i] && strcmp(tokenizer->vocab[i], word.c_str()) == 0) {
                    id = (int32_t)i;
                    break;
                }
            }
        }

        if (id >= 0) {
            token_ids.push_back(id);
        } else {
            for (char wc : word) {
                string char_str(1, wc);
                int32_t char_id = -1;

                if (internal && !internal->token_to_id.empty()) {
                    auto it = internal->token_to_id.find(char_str);
                    if (it != internal->token_to_id.end()) {
                        char_id = it->second;
                    }
                } else {
                    for (size_t i = 0; i < tokenizer->vocab_size; i++) {
                        if (tokenizer->vocab[i] && strcmp(tokenizer->vocab[i], char_str.c_str()) == 0) {
                            char_id = (int32_t)i;
                            break;
                        }
                    }
                }

                if (char_id >= 0) {
                    token_ids.push_back(char_id);
                } else {
                    token_ids.push_back(tokenizer->unk_token);
                }
            }
        }
    }

    *num_tokens = token_ids.size();
    int32_t* result = (int32_t*)malloc(token_ids.size() * sizeof(int32_t));
    if (result) {
        memcpy(result, token_ids.data(), token_ids.size() * sizeof(int32_t));
    }

    return result;
#else
    size_t max_tokens = strlen(text) + 1;
    int32_t* token_ids = (int32_t*)malloc(max_tokens * sizeof(int32_t));
    if (!token_ids) {
        *num_tokens = 0;
        return NULL;
    }

    size_t count = 0;
    const char* p = text;

    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;

        const char* word_start = p;
        while (*p && !isspace((unsigned char)*p)) p++;
        size_t word_len = p - word_start;

        if (word_len > 0) {
            int32_t id = -1;
            for (size_t i = 0; i < tokenizer->vocab_size; i++) {
                if (tokenizer->vocab[i] &&
                    strlen(tokenizer->vocab[i]) == word_len &&
                    strncmp(tokenizer->vocab[i], word_start, word_len) == 0) {
                    id = (int32_t)i;
                    break;
                }
            }

            if (id >= 0) {
                token_ids[count++] = id;
            } else {
                for (size_t i = 0; i < word_len; i++) {
                    char char_str[2] = {word_start[i], '\0'};
                    int32_t char_id = -1;

                    for (size_t j = 0; j < tokenizer->vocab_size; j++) {
                        if (tokenizer->vocab[j] && strcmp(tokenizer->vocab[j], char_str) == 0) {
                            char_id = (int32_t)j;
                            break;
                        }
                    }

                    if (char_id >= 0) {
                        token_ids[count++] = char_id;
                    } else {
                        token_ids[count++] = tokenizer->unk_token;
                    }
                }
            }
        }
    }

    *num_tokens = count;
    return token_ids;
#endif
}

// ============================================================================
// Encoding (Public API)
// ============================================================================

int32_t* tokenize(
    QwenTokenizer* tokenizer,
    const char* text,
    size_t* num_tokens
) {
    return simple_tokenize(tokenizer, text, num_tokens);
}

EXPORT_FUNC int32_t* encode(
    QwenTokenizer* tokenizer,
    const char* text,
    size_t* num_tokens,
    int add_bos,
    int add_eos
) {
    if (!tokenizer || !text || !num_tokens) {
        if (num_tokens) *num_tokens = 0;
        return NULL;
    }

    size_t base_count;
    int32_t* base_tokens = simple_tokenize(tokenizer, text, &base_count);

    if (!base_tokens || base_count == 0) {
        *num_tokens = 0;
        return NULL;
    }

    size_t extra = (add_bos ? 1 : 0) + (add_eos ? 1 : 0);
    size_t total = base_count + extra;

    int32_t* result = (int32_t*)malloc(total * sizeof(int32_t));
    if (!result) {
        free(base_tokens);
        *num_tokens = 0;
        return NULL;
    }

    size_t idx = 0;

    if (add_bos) {
        result[idx++] = tokenizer->bos_token;
    }

    memcpy(&result[idx], base_tokens, base_count * sizeof(int32_t));
    idx += base_count;

    if (add_eos) {
        result[idx++] = tokenizer->eos_token;
    }

    free(base_tokens);
    *num_tokens = total;

    return result;
}

int32_t** encode_batch(
    QwenTokenizer* tokenizer,
    const char** texts,
    size_t num_texts,
    int add_bos,
    int add_eos
) {
    if (!tokenizer || !texts || num_texts == 0) {
        return NULL;
    }

    int32_t** results = (int32_t**)malloc(num_texts * sizeof(int32_t*));
    if (!results) return NULL;

    for (size_t i = 0; i < num_texts; i++) {
        size_t num_tokens;
        results[i] = encode(tokenizer, texts[i], &num_tokens, add_bos, add_eos);
    }

    return results;
}

// ============================================================================
// Decoding (Public API)
// ============================================================================

char* detokenize(
    QwenTokenizer* tokenizer,
    const int32_t* tokens,
    size_t num_tokens
) {
    return decode(tokenizer, tokens, num_tokens);
}

EXPORT_FUNC char* decode(
    QwenTokenizer* tokenizer,
    const int32_t* tokens,
    size_t num_tokens
) {
    if (!tokenizer || !tokens || num_tokens == 0) {
        char* empty = (char*)malloc(1);
        if (empty) empty[0] = '\0';
        return empty;
    }

#ifdef __cplusplus
    string result;
    bool first = true;

    for (size_t i = 0; i < num_tokens; i++) {
        int32_t token_id = tokens[i];

        if (token_id == tokenizer->bos_token ||
            token_id == tokenizer->eos_token ||
            token_id == tokenizer->pad_token ||
            token_id == tokenizer->unk_token) {
            continue;
        }

        const char* token_str = get_token_by_id(tokenizer, token_id);

        if (token_str && token_str[0] != '\0') {
            if (!first && !result.empty()) {
                result += " ";
            }
            result += token_str;
            first = false;
        }
    }

    char* cstr = (char*)malloc(result.length() + 1);
    if (cstr) {
        strcpy(cstr, result.c_str());
    }
    return cstr;
#else
    size_t total_len = 0;
    size_t count = 0;

    for (size_t i = 0; i < num_tokens; i++) {
        int32_t token_id = tokens[i];

        if (token_id == tokenizer->bos_token ||
            token_id == tokenizer->eos_token ||
            token_id == tokenizer->pad_token ||
            token_id == tokenizer->unk_token) {
            continue;
        }

        const char* token_str = get_token_by_id(tokenizer, token_id);
        if (token_str && token_str[0] != '\0') {
            total_len += strlen(token_str);
            count++;
        }
    }

    if (count > 1) {
        total_len += count - 1;
    }

    char* result = (char*)malloc(total_len + 1);
    if (!result) return NULL;

    result[0] = '\0';
    int first = 1;

    for (size_t i = 0; i < num_tokens; i++) {
        int32_t token_id = tokens[i];

        if (token_id == tokenizer->bos_token ||
            token_id == tokenizer->eos_token ||
            token_id == tokenizer->pad_token ||
            token_id == tokenizer->unk_token) {
            continue;
        }

        const char* token_str = get_token_by_id(tokenizer, token_id);
        if (token_str && token_str[0] != '\0') {
            if (!first && strlen(result) > 0) {
                strcat(result, " ");
            }
            strcat(result, token_str);
            first = 0;
        }
    }

    return result;
#endif
}

char** decode_batch(
    QwenTokenizer* tokenizer,
    const int32_t** token_arrays,
    size_t num_arrays
) {
    if (!tokenizer || !token_arrays || num_arrays == 0) {
        return NULL;
    }

    char** results = (char**)malloc(num_arrays * sizeof(char*));
    if (!results) return NULL;

    for (size_t i = 0; i < num_arrays; i++) {
        size_t count = 0;
        const int32_t* arr = token_arrays[i];
        while (arr && arr[count] != -1) count++;

        results[i] = decode(tokenizer, token_arrays[i], count);
    }

    return results;
}

EXPORT_FUNC char* decode_token(
    QwenTokenizer* tokenizer,
    int32_t token_id
) {
    if (!tokenizer) {
        char* empty = (char*)malloc(1);
        if (empty) empty[0] = '\0';
        return empty;
    }

    if (token_id < 0 || (size_t)token_id >= tokenizer->vocab_size) {
        char* unk = (char*)malloc(6);
        if (unk) strcpy(unk, "<unk>");
        return unk;
    }

    return duplicate_string(tokenizer->vocab[token_id]);
}

// ============================================================================
// Special Tokens
// ============================================================================

EXPORT_FUNC int32_t tokenizer_get_bos(const QwenTokenizer* tokenizer) {
    return tokenizer ? tokenizer->bos_token : QWEN_BOS_TOKEN;
}

EXPORT_FUNC int32_t tokenizer_get_eos(const QwenTokenizer* tokenizer) {
    return tokenizer ? tokenizer->eos_token : QWEN_EOS_TOKEN;
}

EXPORT_FUNC int32_t tokenizer_get_pad(const QwenTokenizer* tokenizer) {
    return tokenizer ? tokenizer->pad_token : QWEN_PAD_TOKEN;
}

EXPORT_FUNC int32_t tokenizer_get_unk(const QwenTokenizer* tokenizer) {
    return tokenizer ? tokenizer->unk_token : QWEN_UNK_TOKEN;
}

EXPORT_FUNC size_t tokenizer_get_vocab_size(const QwenTokenizer* tokenizer) {
    return tokenizer ? tokenizer->vocab_size : 0;
}

EXPORT_FUNC int tokenizer_is_special(const QwenTokenizer* tokenizer, int32_t token_id) {
    if (!tokenizer) return 0;
    return (token_id == tokenizer->bos_token ||
            token_id == tokenizer->eos_token ||
            token_id == tokenizer->pad_token ||
            token_id == tokenizer->unk_token);
}

// ============================================================================
// Utilities
// ============================================================================

EXPORT_FUNC size_t get_tokenizer_vocab_size(const QwenTokenizer* tokenizer) {
    return tokenizer ? tokenizer->vocab_size : 0;
}

EXPORT_FUNC const char* get_token_by_id(const QwenTokenizer* tokenizer, int32_t token_id) {
    if (!tokenizer || token_id < 0 || (size_t)token_id >= tokenizer->vocab_size) {
        return NULL;
    }
    const char* token_str = tokenizer->vocab[token_id];
    if (!token_str || token_str[0] == '\0') {
        return NULL;
    }
    return token_str;
}

EXPORT_FUNC int32_t get_id_by_token(const QwenTokenizer* tokenizer, const char* token) {
    if (!tokenizer || !token) return -1;

#ifdef __cplusplus
    TokenizerInternal* internal = (TokenizerInternal*)tokenizer->vocab_hash;
    if (internal && !internal->token_to_id.empty()) {
        auto it = internal->token_to_id.find(string(token));
        if (it != internal->token_to_id.end()) {
            return it->second;
        }
    }
#endif

    for (size_t i = 0; i < tokenizer->vocab_size; i++) {
        if (tokenizer->vocab[i] && strcmp(tokenizer->vocab[i], token) == 0) {
            return (int32_t)i;
        }
    }

    return -1;
}

EXPORT_FUNC void free_string(char* str) {
    if (str) free(str);
}

EXPORT_FUNC void free_int_array(int32_t* arr) {
    if (arr) free(arr);
}

EXPORT_FUNC void free_token_batch(int32_t** arrays, size_t num_arrays) {
    if (!arrays || num_arrays == 0) return;

    for (size_t i = 0; i < num_arrays; i++) {
        if (arrays[i]) free(arrays[i]);
    }
    free(arrays);
}

EXPORT_FUNC void free_string_batch(char** strings, size_t num_strings) {
    if (!strings || num_strings == 0) return;

    for (size_t i = 0; i < num_strings; i++) {
        if (strings[i]) free(strings[i]);
    }
    free(strings);
}
