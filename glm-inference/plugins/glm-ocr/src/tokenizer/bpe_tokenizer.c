/**
 * BPE Tokenizer implementation for GLM-OCR.
 * 
 * Loads HuggingFace tokenizer.json and provides encode/decode functions.
 * Uses simple JSON parsing to avoid external dependencies.
 */

#include "bpe_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

// Simple JSON helpers
static const char* json_find_key(const char* json, const char* key) {
    char search[512];
    snprintf(search, sizeof(search), "\"%s\"", key);
    return strstr(json, search);
}

static const char* json_skip_value(const char* p) {
    if (!p) return NULL;
    p = strchr(p, ':');
    if (!p) return NULL;
    p++;
    while (*p && isspace(*p)) p++;
    return p;
}

static uint32_t json_read_uint(const char* p) {
    if (!p) return 0;
    return (uint32_t)strtoul(p, NULL, 10);
}

BPETokenizer* bpe_tokenizer_load(const char* path) {
    printf("Loading tokenizer from: %s\n", path);
    
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open: %s\n", path);
        return NULL;
    }
    
    // Read file
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    
    char* json = (char*)malloc(fsize + 1);
    fread(json, 1, fsize, f);
    json[fsize] = '\0';
    fclose(f);
    
    printf("  File size: %ld bytes\n", fsize);
    
    BPETokenizer* tok = (BPETokenizer*)calloc(1, sizeof(BPETokenizer));
    
    // Extract vocab size (from "model":{"vocab":{...}})
    const char* vocab = json_find_key(json, "vocab");
    if (vocab) {
        vocab = json_skip_value(vocab);
        if (vocab && *vocab == '{') {
            // Count entries by counting commas at top level
            int depth = 0;
            uint32_t count = 0;
            for (const char* p = vocab; *p; p++) {
                if (*p == '{') depth++;
                else if (*p == '}') {
                    depth--;
                    if (depth == 0) break;
                }
                else if (*p == ',' && depth == 1) count++;
            }
            tok->vocab_size = count + 1;
            printf("  Vocab size: %u\n", tok->vocab_size);
        }
    }
    
    // Extract merges
    const char* merges = json_find_key(json, "merges");
    if (merges) {
        merges = json_skip_value(merges);
        if (merges && *merges == '[') {
            int depth = 0;
            uint32_t count = 0;
            for (const char* p = merges; *p; p++) {
                if (*p == '[') depth++;
                else if (*p == ']') {
                    depth--;
                    if (depth == 0) break;
                }
                else if (*p == ',' && depth == 1) count++;
            }
            tok->num_merges = count + 1;
            printf("  Merges: %u\n", tok->num_merges);
        }
    }
    
    // Extract added_tokens
    const char* added = json_find_key(json, "added_tokens");
    if (added) {
        added = json_skip_value(added);
        if (added && *added == '[') {
            // Count added tokens
            int depth = 0;
            uint32_t count = 0;
            for (const char* p = added; *p; p++) {
                if (*p == '{') depth++;
                else if (*p == '}') depth--;
                else if (*p == ',' && depth == 1) count++;
            }
            printf("  Added tokens: %u\n", count + 1);
        }
    }
    
    // Set default special token IDs (from config.json)
    tok->eos_token_ids[0] = 59246;
    tok->eos_token_ids[1] = 59253;
    tok->num_eos_tokens = 2;
    tok->pad_token_id = 59246;
    tok->image_token_id = 59280;
    tok->image_start_id = 59256;
    tok->image_end_id = 59257;
    
    free(json);
    printf("  Tokenizer loaded successfully\n");
    return tok;
}

int bpe_encode(BPETokenizer* tok, const char* text, int max_tokens, uint32_t* out_tokens) {
    if (!tok || !text || !out_tokens) return 0;
    
    // Simplified implementation: character-level tokenization
    // Full BPE would require complete vocab and merge table
    
    int num_tokens = 0;
    int len = strlen(text);
    
    for (int i = 0; i < len && num_tokens < max_tokens; i++) {
        // For now, use byte values as token IDs
        // This is a placeholder until full BPE is implemented
        out_tokens[num_tokens++] = (uint32_t)(unsigned char)text[i];
    }
    
    return num_tokens;
}

int bpe_decode(BPETokenizer* tok, const uint32_t* tokens, int num_tokens, char* out_text, int max_len) {
    if (!tok || !tokens || !out_text) return 0;
    
    int pos = 0;
    for (int i = 0; i < num_tokens && pos < max_len - 1; i++) {
        // Check for EOS
        for (int j = 0; j < tok->num_eos_tokens; j++) {
            if (tokens[i] == tok->eos_token_ids[j]) {
                out_text[pos] = '\0';
                return pos;
            }
        }
        
        // Skip special tokens
        if (tokens[i] < 32 || tokens[i] >= tok->vocab_size) continue;
        
        // Simple byte-to-char conversion
        if (tokens[i] < 128) {
            out_text[pos++] = (char)tokens[i];
        }
    }
    out_text[pos] = '\0';
    return pos;
}

int bpe_apply_ocr_template(BPETokenizer* tok, const char* prompt_type, int max_tokens, uint32_t* out_tokens) {
    if (!tok || !prompt_type || !out_tokens) return 0;
    
    // Build prompt text based on type
    const char* prompt = NULL;
    if (strcmp(prompt_type, "text") == 0) {
        prompt = "Text Recognition:";
    } else if (strcmp(prompt_type, "table") == 0) {
        prompt = "Table Recognition:";
    } else if (strcmp(prompt_type, "formula") == 0) {
        prompt = "Formula Recognition:";
    } else {
        prompt = prompt_type; // Use as-is
    }
    
    // Tokenize the prompt
    return bpe_encode(tok, prompt, max_tokens, out_tokens);
}

void bpe_tokenizer_free(BPETokenizer* tok) {
    if (tok) {
        free(tok->vocab);
        free(tok->merges);
        free(tok);
    }
}
