#include "safetensors.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

/* ============================================================================
 * Minimal JSON helpers — robust, bounded parsing
 * ============================================================================ */

static const char* json_skip_ws(const char* p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

/* Parse JSON integer array starting at '[' — returns count of ints parsed */
static int json_parse_int_array_bounded(const char* p, const char* end, int* out, int max_len) {
    if (p >= end || *p != '[') return 0;
    p++;
    int count = 0;
    while (p < end && *p != ']' && count < max_len) {
        p = json_skip_ws(p, end);
        if (*p == ']') break;
        if (*p == '-' || (*p >= '0' && *p <= '9')) {
            out[count++] = atoi(p);
            if (*p == '-') p++;
            while (p < end && *p >= '0' && *p <= '9') p++;
        } else break;
        p = json_skip_ws(p, end);
        if (*p == ',') { p++; continue; }
    }
    return count;
}

/* Find the next occurrence of key after pos, but before end */
static const char* json_find_key(const char* pos, const char* end, const char* key) {
    char search[256];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char* found = pos;
    while ((found = strstr(found, search)) != NULL && found < end) {
        /* Verify this isn't inside a string value (simple check: should be followed by ':') */
        const char* after_key = found + strlen(search);
        const char* colon = json_skip_ws(after_key, end);
        if (colon < end && *colon == ':') return found;
        found++;
    }
    return NULL;
}

/* Extract the string value for a key found at pos (which points to the key's opening quote) */
static const char* extract_string_value(const char* key_pos, const char* end, char* out, size_t out_size) {
    /* Find the colon after the key */
    const char* p = key_pos;
    while (p < end && *p != ':') p++;
    if (p >= end) return NULL;
    p++;
    p = json_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t i = 0;
    while (p < end && *p != '"' && i < out_size - 1) {
        if (*p == '\\' && p + 1 < end) {
            p++;
            switch (*p) {
                case 'n': out[i++] = '\n'; break;
                case 't': out[i++] = '\t'; break;
                case '"': out[i++] = '"'; break;
                case '\\': out[i++] = '\\'; break;
                default: out[i++] = *p; break;
            }
        } else {
            out[i++] = *p;
        }
        p++;
    }
    out[i] = '\0';
    return p;
}

/* ============================================================================
 * SafetensorsMmap (zero-copy)
 * ============================================================================ */

SafetensorsMmap* safetensors_load_mmap(const char* path) {
    if (!path) return NULL;

    SafetensorsMmap* sm = (SafetensorsMmap*)calloc(1, sizeof(SafetensorsMmap));
    if (!sm) return NULL;
    sm->owns_mapping = 1;

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "safetensors_load_mmap: CreateFile failed (err=%lu)\n", GetLastError());
        free(sm); return NULL;
    }
    sm->file_handle = (void*)hFile;

    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) { CloseHandle(hFile); free(sm); return NULL; }
    sm->file_size = (size_t)fileSize.QuadPart;

    HANDLE hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) { CloseHandle(hFile); free(sm); return NULL; }
    void* mapped = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);
    if (!mapped) { CloseHandle(hFile); free(sm); return NULL; }
    sm->mapped_data = mapped;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { free(sm); return NULL; }
    sm->file_handle = (void*)(intptr_t)fd;
    struct stat st;
    if (fstat(fd, &st) < 0) { close(fd); free(sm); return NULL; }
    sm->file_size = (size_t)st.st_size;
    void* mapped = mmap(NULL, sm->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { close(fd); free(sm); return NULL; }
    sm->mapped_data = mapped;
#endif

    if (sm->file_size < 8) { safetensors_mmap_free(sm); return NULL; }

    uint64_t header_len = 0;
    memcpy(&header_len, sm->mapped_data, sizeof(uint64_t));
    if (8 + header_len > sm->file_size) { safetensors_mmap_free(sm); return NULL; }

    sm->header_size = (size_t)header_len;
    const char* hdr = (const char*)sm->mapped_data + 8;
    const char* hdr_end = hdr + sm->header_size;

    sm->header_json = (char*)malloc(sm->header_size + 1);
    if (!sm->header_json) { safetensors_mmap_free(sm); return NULL; }
    memcpy(sm->header_json, hdr, sm->header_size);
    sm->header_json[sm->header_size] = '\0';

    /* Count tensors */
    int num_tensors = 0;
    const char* p = hdr;
    while ((p = json_find_key(p, hdr_end, "dtype")) != NULL) { num_tensors++; p++; }

    sm->num_tensors = num_tensors;
    sm->tensors = (SafetensorInfo*)calloc(num_tensors, sizeof(SafetensorInfo));
    if (!sm->tensors) { safetensors_mmap_free(sm); return NULL; }

    /* Parse each tensor: for each "dtype", find its key (name) by searching backward */
    int idx = 0;
    p = hdr;
    while (idx < num_tensors && (p = json_find_key(p, hdr_end, "dtype")) != NULL) {
        const char* dtype_pos = p;

        /* Find tensor name: search backward from dtype_pos for "name": */
        const char* name_search = dtype_pos;
        const char* name_start = NULL, *name_end = NULL;
        /* Look for opening quote of key before the value object */
        while (name_search > hdr) {
            if (*name_search == '"') {
                /* Check if this is a key (followed by ":") */
                const char* after_quote = name_search + 1;
                while (after_quote < hdr_end && (*after_quote == ' ' || *after_quote == '\t' || *after_quote == '\n' || *after_quote == '\r')) after_quote++;
                if (after_quote < hdr_end && *after_quote == ':') {
                    name_end = name_search;
                    /* Find the opening quote of this key */
                    const char* qs = name_search - 1;
                    while (qs > hdr && *qs != '"') qs--;
                    if (*qs == '"') name_start = qs;
                    break;
                }
            }
            name_search--;
        }

        if (name_start && name_end) {
            size_t name_len = (size_t)((name_end - 1) - (name_start + 1) + 1);
            if (name_len > 0 && name_len < 512) {
                char name_buf[512];
                memcpy(name_buf, name_start + 1, name_len);
                name_buf[name_len] = '\0';
                sm->tensors[idx].name = strdup(name_buf);
            }
        }

        /* Parse shape */
        int shape[8];
        int ndim = 0;
        const char* shape_key = json_find_key(dtype_pos, hdr_end, "shape");
        if (shape_key) {
            const char* val_pos = shape_key;
            while (val_pos < hdr_end && *val_pos != ':') val_pos++;
            if (val_pos < hdr_end) {
                val_pos = json_skip_ws(val_pos + 1, hdr_end);
                if (val_pos < hdr_end && *val_pos == '[') {
                    ndim = json_parse_int_array_bounded(val_pos, hdr_end, shape, 8);
                }
            }
        }
        sm->tensors[idx].ndim = ndim;
        if (ndim > 0 && ndim <= 8) {
            sm->tensors[idx].shape = (int*)malloc(ndim * sizeof(int));
            if (sm->tensors[idx].shape) {
                memcpy(sm->tensors[idx].shape, shape, ndim * sizeof(int));
            } else {
                sm->tensors[idx].ndim = 0;  /* Mark as invalid */
            }
        }

        uint64_t size = 1;
        for (int i = 0; i < ndim; i++) size *= shape[i];
        sm->tensors[idx].size = size;

        /* Parse data_offsets - MUST use uint64_t as offsets can exceed 2GB */
        uint64_t offset = 0;
        const char* offset_key = json_find_key(dtype_pos, hdr_end, "data_offsets");
        if (offset_key) {
            const char* val_pos = offset_key;
            while (val_pos < hdr_end && *val_pos != ':') val_pos++;
            if (val_pos < hdr_end) {
                val_pos = json_skip_ws(val_pos + 1, hdr_end);
                if (val_pos < hdr_end && *val_pos == '[') {
                    /* Parse uint64 values (can be > 2GB) */
                    uint64_t uoffsets[2] = {0, 0};
                    int n = 0;
                    val_pos++; /* skip '[' */
                    while (val_pos < hdr_end && *val_pos != ']' && n < 2) {
                        val_pos = json_skip_ws(val_pos, hdr_end);
                        if (*val_pos >= '0' && *val_pos <= '9') {
                            uoffsets[n] = 0;
                            while (val_pos < hdr_end && *val_pos >= '0' && *val_pos <= '9') {
                                uoffsets[n] = uoffsets[n] * 10 + (*val_pos - '0');
                                val_pos++;
                            }
                            n++;
                        }
                        val_pos = json_skip_ws(val_pos, hdr_end);
                        if (*val_pos == ',') val_pos++;
                    }
                    if (n >= 1) offset = uoffsets[0];
                }
            }
        }
        sm->tensors[idx].offset = offset;

        idx++;
        p++;
    }

    fprintf(stdout, "[safetensors] Loaded %d tensors via mmap (%.2f MB file)\n",
            sm->num_tensors, sm->file_size / (1024.0 * 1024.0));

    return sm;
}

void safetensors_mmap_free(SafetensorsMmap* sm) {
    if (!sm) return;
    for (int i = 0; i < sm->num_tensors; i++) {
        free(sm->tensors[i].name);
        free(sm->tensors[i].shape);
    }
    free(sm->tensors);
    free(sm->header_json);
    if (sm->owns_mapping && sm->mapped_data) {
#ifdef _WIN32
        UnmapViewOfFile(sm->mapped_data);
        if (sm->file_handle && sm->file_handle != INVALID_HANDLE_VALUE) CloseHandle((HANDLE)sm->file_handle);
#else
        munmap(sm->mapped_data, sm->file_size);
        if (sm->file_handle) close((int)(intptr_t)sm->file_handle);
#endif
    }
    free(sm);
}

const SafetensorInfo* safetensors_mmap_find(const SafetensorsMmap* sm, const char* name) {
    if (!sm || !name) return NULL;
    for (int i = 0; i < sm->num_tensors; i++) {
        if (sm->tensors[i].name && strcmp(sm->tensors[i].name, name) == 0)
            return &sm->tensors[i];
    }
    return NULL;
}

const bf16* safetensors_mmap_get_data(const SafetensorsMmap* sm, const char* name, uint64_t* out_size) {
    const SafetensorInfo* info = safetensors_mmap_find(sm, name);
    if (!info) return NULL;
    if (out_size) *out_size = info->size;
    const uint8_t* data_base = (const uint8_t*)sm->mapped_data + 8 + sm->header_size;
    return (const bf16*)(data_base + info->offset);
}

int safetensors_mmap_num_tensors(const SafetensorsMmap* sm) {
    return sm ? sm->num_tensors : 0;
}

const SafetensorInfo* safetensors_mmap_get_info(const SafetensorsMmap* sm, int index) {
    if (!sm || index < 0 || index >= sm->num_tensors) return NULL;
    return &sm->tensors[index];
}

/* ============================================================================
 * Legacy API (full copy) — also uses the robust parser
 * ============================================================================ */

SafetensorsFile* safetensors_load(const char* path) {
    if (!path) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    size_t file_size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    if (file_size < 8) { fclose(f); return NULL; }
    uint64_t header_len = 0;
    fread(&header_len, 8, 1, f);
    char* header_json = (char*)malloc(header_len + 1);
    if (!header_json) { fclose(f); return NULL; }
    fread(header_json, 1, header_len, f);
    header_json[header_len] = '\0';

    /* Load data */
    uint64_t data_size = file_size - 8 - header_len;
    uint8_t* data = (uint8_t*)malloc(data_size);
    if (data) fread(data, 1, data_size, f);
    fclose(f);

    /* Count tensors */
    int num_tensors = 0;
    const char* p = header_json;
    const char* end = header_json + header_len;
    while ((p = json_find_key(p, end, "dtype")) != NULL) { num_tensors++; p++; }

    SafetensorsFile* sf = (SafetensorsFile*)calloc(1, sizeof(SafetensorsFile));
    if (!sf) { free(data); free(header_json); fclose(f); return NULL; }
    sf->num_tensors = num_tensors;
    sf->tensors = (SafetensorInfo*)calloc(num_tensors, sizeof(SafetensorInfo));
    if (!sf->tensors) { free(sf); free(data); free(header_json); return NULL; }
    sf->data = data;
    sf->data_size = data_size;

    /* Parse tensors (same logic as mmap) */
    int idx = 0;
    p = header_json;
    while (idx < num_tensors && (p = json_find_key(p, end, "dtype")) != NULL) {
        const char* dtype_pos = p;
        const char* name_search = dtype_pos;
        const char* name_start = NULL, *name_end = NULL;
        while (name_search > header_json) {
            if (*name_search == '"') {
                const char* after_quote = name_search + 1;
                while (after_quote < end && (*after_quote == ' ' || *after_quote == '\t' || *after_quote == '\n')) after_quote++;
                if (after_quote < end && *after_quote == ':') {
                    name_end = name_search;
                    const char* qs = name_search - 1;
                    while (qs > header_json && *qs != '"') qs--;
                    if (*qs == '"') name_start = qs;
                    break;
                }
            }
            name_search--;
        }
        if (name_start && name_end) {
            size_t name_len = (size_t)((name_end - 1) - (name_start + 1) + 1);
            if (name_len > 0 && name_len < 512) {
                char name_buf[512];
                memcpy(name_buf, name_start + 1, name_len);
                name_buf[name_len] = '\0';
                sf->tensors[idx].name = strdup(name_buf);
            }
        }

        int shape[8];
        int ndim = 0;
        const char* shape_key = json_find_key(dtype_pos, end, "shape");
        if (shape_key) {
            const char* vp = shape_key;
            while (vp < end && *vp != ':') vp++;
            if (vp < end) {
                vp = json_skip_ws(vp + 1, end);
                if (vp < end && *vp == '[') ndim = json_parse_int_array_bounded(vp, end, shape, 8);
            }
        }
        sf->tensors[idx].ndim = ndim;
        if (ndim > 0 && ndim <= 8) {
            sf->tensors[idx].shape = (int*)malloc(ndim * sizeof(int));
            memcpy(sf->tensors[idx].shape, shape, ndim * sizeof(int));
        }
        uint64_t size = 1;
        for (int i = 0; i < ndim; i++) size *= shape[i];
        sf->tensors[idx].size = size;

        uint64_t offset = 0;
        const char* offset_key = json_find_key(dtype_pos, end, "data_offsets");
        if (offset_key) {
            const char* vp = offset_key;
            while (vp < end && *vp != ':') vp++;
            if (vp < end) {
                vp = json_skip_ws(vp + 1, end);
                if (vp < end && *vp == '[') {
                    /* Parse uint64 values (can be > 2GB) */
                    uint64_t uoffsets[2] = {0, 0};
                    int n = 0;
                    vp++;
                    while (vp < end && *vp != ']' && n < 2) {
                        vp = json_skip_ws(vp, end);
                        if (*vp >= '0' && *vp <= '9') {
                            uoffsets[n] = 0;
                            while (vp < end && *vp >= '0' && *vp <= '9') {
                                uoffsets[n] = uoffsets[n] * 10 + (*vp - '0');
                                vp++;
                            }
                            n++;
                        }
                        vp = json_skip_ws(vp, end);
                        if (*vp == ',') vp++;
                    }
                    if (n >= 1) offset = uoffsets[0];
                }
            }
        }
        sf->tensors[idx].offset = offset;
        idx++;
        p++;
    }

    free(header_json);
    return sf;
}

void safetensors_free(SafetensorsFile* sf) {
    if (!sf) return;
    for (int i = 0; i < sf->num_tensors; i++) {
        free(sf->tensors[i].name);
        free(sf->tensors[i].shape);
    }
    free(sf->tensors);
    free(sf->data);
    free(sf);
}

const SafetensorInfo* safetensors_find(const SafetensorsFile* sf, const char* name) {
    if (!sf || !name) return NULL;
    for (int i = 0; i < sf->num_tensors; i++) {
        if (sf->tensors[i].name && strcmp(sf->tensors[i].name, name) == 0)
            return &sf->tensors[i];
    }
    return NULL;
}

const void* safetensors_get_data(const SafetensorsFile* sf, const char* name, uint64_t* out_size) {
    const SafetensorInfo* info = safetensors_find(sf, name);
    if (!info) return NULL;
    if (out_size) *out_size = info->size;
    return (const void*)(sf->data + info->offset);
}
