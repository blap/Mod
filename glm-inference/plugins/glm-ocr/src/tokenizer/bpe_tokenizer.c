/**
 * BPE Tokenizer Implementation
 * 
 * Loads tokenizer.json from HuggingFace format and provides encode/decode.
 */

#include "bpe_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

/* ============================================================================
 * Minimal JSON helpers
 * ============================================================================ */

static const char* json_skip_ws(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

/* Skip a JSON value (string, number, bool, null, object, array) */
static const char* json_skip_value(const char* p) {
    p = json_skip_ws(p);
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && *(p+1)) p++;
            p++;
        }
        if (*p == '"') p++;
    } else if (*p == '{') {
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '{') depth++;
            else if (*p == '}') depth--;
            else if (*p == '"') { p++; while (*p && *p != '"') { if (*p == '\\' && *(p+1)) p++; p++; } }
            p++;
        }
    } else if (*p == '[') {
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '[') depth++;
            else if (*p == ']') depth--;
            else if (*p == '"') { p++; while (*p && *p != '"') { if (*p == '\\' && *(p+1)) p++; p++; } }
            p++;
        }
    } else {
        while (*p && *p != ',' && *p != '}' && *p != ']') p++;
    }
    return p;
}

/* Find key in JSON: returns pointer to the colon after "key" */
static const char* json_find_colon(const char* json, const char* key) {
    char search[256];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char* pos = strstr(json, search);
    if (!pos) return NULL;
    pos += strlen(search);
    pos = json_skip_ws(pos);
    if (*pos == ':') return pos;
    return NULL;
}

/* Decode a JSON string (handles escape sequences including \uHHHH and \xHH) */
static const char* json_decode_string(const char* p, char* out, size_t out_size) {
    p = json_skip_ws(p);
    if (*p != '"') return NULL;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i < out_size - 4) { /* reserve space for UTF-8 */
        if (*p == '\\' && *(p+1)) {
            p++;
            switch (*p) {
                case 'n': out[i++] = '\n'; break;
                case 't': out[i++] = '\t'; break;
                case 'r': out[i++] = '\r'; break;
                case '\\': out[i++] = '\\'; break;
                case '"': out[i++] = '"'; break;
                case '/': out[i++] = '/'; break;
                case 'b': out[i++] = '\b'; break;
                case 'f': out[i++] = '\f'; break;
                case 'x': {
                    /* \xHH - hex byte */
                    p++;
                    char hex[3] = {0};
                    if (*p && isxdigit((unsigned char)*p)) hex[0] = *p++;
                    if (*p && isxdigit((unsigned char)*p)) hex[1] = *p++;
                    unsigned char byte = (unsigned char)strtol(hex, NULL, 16);
                    if (byte < 0x80) {
                        out[i++] = (char)byte;
                    } else if (byte < 0xC0) {
                        /* Invalid start byte, skip */
                    } else if (byte < 0xE0) {
                        out[i++] = (char)byte; /* Will be completed by next bytes */
                    } else if (byte < 0xF0) {
                        out[i++] = (char)byte;
                    } else {
                        out[i++] = (char)byte;
                    }
                    p--; /* back up for loop increment */
                    break;
                }
                case 'u': {
                    /* \uHHHH - Unicode code point */
                    p++;
                    char hex[5] = {0};
                    int h;
                    for (h = 0; h < 4 && *p && isxdigit((unsigned char)*p); h++) {
                        hex[h] = *p++;
                    }
                    hex[h] = '\0';
                    uint32_t cp = (uint32_t)strtol(hex, NULL, 16);
                    
                    /* Encode as UTF-8 */
                    if (cp < 0x80) {
                        out[i++] = (char)cp;
                    } else if (cp < 0x800) {
                        out[i++] = (char)(0xC0 | (cp >> 6));
                        out[i++] = (char)(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        out[i++] = (char)(0xE0 | (cp >> 12));
                        out[i++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[i++] = (char)(0x80 | (cp & 0x3F));
                    } else {
                        out[i++] = (char)(0xF0 | (cp >> 18));
                        out[i++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                        out[i++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[i++] = (char)(0x80 | (cp & 0x3F));
                    }
                    p--; /* back up for loop increment */
                    break;
                }
                default: out[i++] = *p; break;
            }
        } else {
            out[i++] = *p;
        }
        p++;
    }
    out[i] = '\0';
    if (*p == '"') p++;
    return p;
}

/* ============================================================================
 * Load tokenizer from HF tokenizer.json
 * ============================================================================ */

BPETokenizer* bpe_tokenizer_load(const char* path) {
    if (!path) return NULL;
    
    printf("Loading tokenizer from: %s\n", path);
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open: %s\n", path);
        return NULL;
    }

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    
    /* Bounds check: limit to 100MB to prevent overflow */
    if (fsize <= 0 || fsize > 100 * 1024 * 1024) {
        fprintf(stderr, "Invalid file size: %ld bytes\n", fsize);
        fclose(f);
        return NULL;
    }

    char* json = (char*)malloc((size_t)fsize + 1);
    if (!json) { fclose(f); return NULL; }
    size_t bytes_read = fread(json, 1, (size_t)fsize, f);
    json[bytes_read] = '\0';
    fclose(f);

    printf("  File size: %ld bytes\n", fsize);

    BPETokenizer* tok = (BPETokenizer*)calloc(1, sizeof(BPETokenizer));
    if (!tok) { free(json); return NULL; }

    /* Parse vocab: "model":{"vocab":{"token_string": id, ...}} */
    const char* vocab_colon = json_find_colon(json, "vocab");
    if (vocab_colon) {
        const char* vocab_start = json_skip_ws(vocab_colon + 1);
        if (*vocab_start == '{') {
            /* First pass: count entries */
            uint32_t count = 0;
            int depth = 1;
            const char* p = vocab_start + 1;
            while (*p && depth > 0) {
                if (*p == '{') depth++;
                else if (*p == '}') { depth--; if (depth == 0) break; }
                else if (*p == ',' && depth == 1) count++;
                else if (*p == '"' && depth == 1) {
                    /* This is a key - skip to colon then comma */
                    p++;
                    while (*p && *p != '"') { if (*p == '\\' && *(p+1)) p++; p++; }
                    p = json_skip_ws(p + 1);
                    if (*p == ':') p++;
                    p = json_skip_value(p);
                    continue;
                }
                p++;
            }
            count++; /* last entry doesn't have comma */
            
            printf("  Vocab entries: %u\n", count);
            
            /* Allocate vocab table */
            tok->vocab = (TokenEntry*)calloc(count, sizeof(TokenEntry));
            if (tok->vocab) {
                /* Second pass: parse entries */
                uint32_t idx = 0;
                depth = 1;
                p = vocab_start + 1;
                while (*p && depth > 0 && idx < count) {
                    if (*p == '{') depth++;
                    else if (*p == '}') { depth--; if (depth == 0) break; }
                    else if (*p == '"' && depth == 1) {
                        char token_str[MAX_TOKEN_LEN];
                        const char* after_key = json_decode_string(p, token_str, sizeof(token_str));
                        if (after_key) {
                            p = json_skip_ws(after_key);
                            if (*p == ':') {
                                p++;
                                p = json_skip_ws(p);
                                uint32_t token_id = (uint32_t)atoi(p);
                                
                                if (token_id < count) {
                                    tok->vocab[token_id].id = token_id;
                                    tok->vocab[token_id].len = (int)strlen(token_str);
                                    memcpy(tok->vocab[token_id].str, token_str, tok->vocab[token_id].len);
                                    tok->vocab[token_id].str[tok->vocab[token_id].len] = '\0';
                                    
                                    /* Debug: print first 10 and last 5 entries */
                                    if (idx < 10 || idx > count - 5) {
                                        printf("    [%u] id=%u len=%d str=\"", idx, token_id, tok->vocab[token_id].len);
                                        for (int b = 0; b < tok->vocab[token_id].len && b < 20; b++) {
                                            unsigned char byte = (unsigned char)token_str[b];
                                            if (byte >= 0x20 && byte < 0x7F) putchar(byte);
                                            else printf("\\x%02x", byte);
                                        }
                                        printf("\"\n");
                                    }
                                    idx++;
                                }
                                p = json_skip_value(p);
                                continue;
                            }
                        }
                    }
                    p++;
                }
                tok->vocab_size = count;
            }
        }
    }

    /* Parse merges (count only for now, skip full parsing) */
    const char* merges_colon = json_find_colon(json, "merges");
    if (merges_colon) {
        const char* merges_start = json_skip_ws(merges_colon + 1);
        if (*merges_start == '[') {
            int depth = 1;
            uint32_t count = 0;
            const char* p = merges_start + 1;
            while (*p && depth > 0) {
                if (*p == '[') depth++;
                else if (*p == ']') { depth--; if (depth == 0) break; }
                else if (*p == ',' && depth == 1) count++;
                p++;
            }
            count++;
            tok->num_merges = count;
            printf("  Merges: %u\n", tok->num_merges);
        }
    }

    /* Extract added_tokens count */
    const char* added_colon = json_find_colon(json, "added_tokens");
    if (added_colon) {
        const char* added_start = json_skip_ws(added_colon + 1);
        if (*added_start == '[') {
            int depth = 1;
            uint32_t count = 0;
            const char* p = added_start + 1;
            while (*p && depth > 0) {
                if (*p == '{') depth++;
                else if (*p == '}') depth--;
                else if (*p == ',' && depth == 1) count++;
                p++;
            }
            count++;
            printf("  Added tokens: %u\n", count);
        }
    }

    /* Set default special token IDs (from GLM-OCR config.json) */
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

/* ============================================================================
 * Encode text → token IDs (simplified: byte-level)
 * ============================================================================ */

int bpe_encode(BPETokenizer* tok, const char* text, int max_tokens, uint32_t* out_tokens) {
    if (!tok || !text || !out_tokens) return 0;

    int count = 0;
    for (int i = 0; text[i] && count < max_tokens; i++) {
        uint8_t byte = (uint8_t)text[i];
        out_tokens[count++] = (uint32_t)byte;
    }
    return count;
}

/* ============================================================================
 * Decode token IDs → text (using vocab table, with UTF-8 conversion)
 * ============================================================================ */

/* Helper: encode a Unicode code point as UTF-8, returns bytes written */
static int encode_utf8(uint32_t cp, char* out) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    } else {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
}

int bpe_decode(BPETokenizer* tok, const uint32_t* tokens, int num_tokens, char* out_text, int max_len) {
    if (!tok || !tokens || !out_text) return 0;

    int pos = 0;
    for (int i = 0; i < num_tokens && pos < max_len - 4; i++) {
        uint32_t token_id = tokens[i];

        /* Check for EOS tokens - stop decoding */
        int is_eos = 0;
        for (int j = 0; j < tok->num_eos_tokens; j++) {
            if (token_id == tok->eos_token_ids[j]) {
                is_eos = 1;
                break;
            }
        }
        if (is_eos) break;

        /* Skip image special tokens */
        if (token_id == tok->image_start_id || token_id == tok->image_end_id) continue;
        if (token_id == tok->image_token_id) continue;

        /* Skip unknown tokens */
        if (!tok->vocab || token_id >= tok->vocab_size || tok->vocab[token_id].len <= 0) continue;

        /* Get token string from vocab */
        int len = tok->vocab[token_id].len;
        const char* str = tok->vocab[token_id].str;

        /* Copy token bytes to output - vocab strings are already UTF-8 decoded */
        for (int j = 0; j < len && pos < max_len - 1; j++) {
            out_text[pos++] = str[j];
        }
    }
    out_text[pos] = '\0';
    return pos;
}

/* Convert UTF-8 to Windows console code page (DRY: single conversion function) */
#ifdef _WIN32
#include <windows.h>

int utf8_to_console(const char* utf8, char* out, int max_len) {
    if (!utf8 || !out) return 0;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, NULL, 0);
    if (wlen == 0) {
        strncpy(out, utf8, max_len - 1);
        out[max_len - 1] = '\0';
        return (int)strlen(out);
    }
    wchar_t* wbuf = (wchar_t*)malloc(wlen * sizeof(wchar_t));
    if (!wbuf) {
        strncpy(out, utf8, max_len - 1);
        out[max_len - 1] = '\0';
        return (int)strlen(out);
    }
    MultiByteToWideChar(CP_UTF8, 0, utf8, -1, wbuf, wlen);
    int len = WideCharToMultiByte(CP_ACP, 0, wbuf, -1, out, max_len, NULL, NULL);
    free(wbuf);
    return len;
}
#endif

/* ============================================================================
 * Apply OCR template prompt
 * ============================================================================ */

int bpe_apply_ocr_template(BPETokenizer* tok, const char* prompt_type, int max_tokens, uint32_t* out_tokens) {
    if (!tok || !prompt_type || !out_tokens) return 0;

    const char* prompt = NULL;
    if (strcmp(prompt_type, "text") == 0) {
        prompt = "Text Recognition:";
    } else if (strcmp(prompt_type, "table") == 0) {
        prompt = "Table Recognition:";
    } else if (strcmp(prompt_type, "formula") == 0) {
        prompt = "Formula Recognition:";
    } else {
        prompt = prompt_type;
    }

    return bpe_encode(tok, prompt, max_tokens, out_tokens);
}

/* ============================================================================
 * Free tokenizer
 * ============================================================================ */

void bpe_tokenizer_free(BPETokenizer* tok) {
    if (tok) {
        free(tok->vocab);
        free(tok->merges);
        free(tok);
    }
}
