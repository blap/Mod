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
 * Minimal JSON string extraction — no full parser needed
 * ============================================================================ */

static const char* json_find_string(const char* json, const char* key, char* out, size_t out_size) {
    char search[256];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char* pos = strstr(json, search);
    if (!pos) return NULL;

    pos = strchr(pos + strlen(search), ':');
    if (!pos) return NULL;
    pos++;

    /* Skip whitespace */
    while (*pos == ' ' || *pos == '\t' || *pos == '\n' || *pos == '\r') pos++;

    if (*pos != '"') return NULL;
    pos++;

    size_t i = 0;
    while (*pos && *pos != '"' && i < out_size - 1) {
        out[i++] = *pos++;
    }
    out[i] = '\0';
    return out;
}

static const char* json_find_value(const char* json, const char* key) {
    static char buf[512];
    return json_find_string(json, key, buf, sizeof(buf));
}

static int json_find_int(const char* json, const char* key) {
    char search[256];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char* pos = strstr(json, search);
    if (!pos) return -1;

    pos = strchr(pos + strlen(search), ':');
    if (!pos) return -1;
    pos++;

    while (*pos == ' ' || *pos == '\t' || *pos == '\n' || *pos == '\r') pos++;
    return (int)atoi(pos);
}

static int json_find_array_int(const char* json, const char* key, int* out, int max_out) {
    char search[256];
    snprintf(search, sizeof(search), "\"%s\"", key);
    const char* pos = strstr(json, search);
    if (!pos) return 0;

    pos = strchr(pos + strlen(search), ':');
    if (!pos) return 0;
    pos++;

    while (*pos == ' ' || *pos == '\t' || *pos == '\n' || *pos == '\r') pos++;
    if (*pos != '[') return 0;
    pos++;

    int count = 0;
    while (*pos && *pos != ']' && count < max_out) {
        while (*pos == ' ' || *pos == ',' || *pos == '\n' || *pos == '\r') pos++;
        if (*pos == ']') break;
        out[count++] = atoi(pos);
        while (*pos && *pos != ',' && *pos != ']') pos++;
    }
    return count;
}

/* ============================================================================
 * SafetensorsFile (full copy) — existing API
 * ============================================================================ */

SafetensorsFile* safetensors_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "safetensors_load: cannot open '%s'\n", path);
        return NULL;
    }

    /* Read header length */
    uint64_t header_len = 0;
    if (fread(&header_len, sizeof(uint64_t), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    /* Read header JSON */
    char* header = (char*)malloc(header_len + 1);
    if (!header) { fclose(f); return NULL; }
    if (fread(header, 1, header_len, f) != header_len) {
        free(header); fclose(f); return NULL;
    }
    header[header_len] = '\0';

    /* Count tensors: count "dtype" occurrences in header */
    int num_tensors = 0;
    const char* p = header;
    while ((p = strstr(p, "\"dtype\"")) != NULL) {
        num_tensors++;
        p++;
    }

    SafetensorsFile* sf = (SafetensorsFile*)calloc(1, sizeof(SafetensorsFile));
    if (!sf) { free(header); fclose(f); return NULL; }

    sf->num_tensors = num_tensors;
    sf->tensors = (SafetensorInfo*)calloc(num_tensors, sizeof(SafetensorInfo));
    if (!sf->tensors) { free(sf); free(header); fclose(f); return NULL; }

    /* Read data section */
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    sf->data_size = (uint64_t)(file_size - 8 - header_len);
    sf->data = (uint8_t*)malloc(sf->data_size);
    if (!sf->data) { free(sf->tensors); free(sf); free(header); fclose(f); return NULL; }

    fseek(f, 8 + header_len, SEEK_SET);
    if (fread(sf->data, 1, sf->data_size, f) != sf->data_size) {
        free(sf->data); free(sf->tensors); free(sf); free(header); fclose(f);
        return NULL;
    }
    fclose(f);

    /* Parse tensor metadata from JSON header */
    int idx = 0;
    p = header;
    while (idx < num_tensors && (p = strstr(p, "\"dtype\"")) != NULL) {
        /* Go back to find tensor name (the key before this block) */
        const char* obj_start = p;
        while (obj_start > header && *obj_start != '{') obj_start--;
        const char* name_search = obj_start;
        while (name_search > header && (*name_search == '{' || *name_search == ' ' || *name_search == ',' || *name_search == '\n' || *name_search == '\r')) name_search--;
        while (name_search > header && (*name_search == ' ' || *name_search == '\n' || *name_search == '\r')) name_search--;
        if (*name_search == '"') {
            const char* name_end = name_search;
            while (name_search > header && *name_search != '"') name_search--;
            const char* name_start = name_search + 1;
            size_t name_len = (size_t)(name_end - name_start);
            if (name_len > 0 && name_len < 256) {
                char name_buf[256];
                memcpy(name_buf, name_start, name_len);
                name_buf[name_len] = '\0';
                sf->tensors[idx].name = strdup(name_buf);
            }
        }

        /* Parse shape */
        int shape[8];
        int ndim = json_find_array_int(obj_start, "shape", shape, 8);
        sf->tensors[idx].ndim = ndim;
        if (ndim > 0) {
            sf->tensors[idx].shape = (int*)malloc(ndim * sizeof(int));
            memcpy(sf->tensors[idx].shape, shape, ndim * sizeof(int));
        }

        /* Calculate size */
        uint64_t size = 1;
        for (int i = 0; i < ndim; i++) size *= shape[i];
        sf->tensors[idx].size = size;

        /* Parse data_offsets */
        int offsets[2];
        int n_off = json_find_array_int(obj_start, "data_offsets", offsets, 2);
        if (n_off == 2) {
            sf->tensors[idx].offset = (uint64_t)offsets[0];
        }

        idx++;
        p++;
    }

    free(header);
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
        if (sf->tensors[i].name && strcmp(sf->tensors[i].name, name) == 0) {
            return &sf->tensors[i];
        }
    }
    return NULL;
}

const void* safetensors_get_data(const SafetensorsFile* sf, const char* name, uint64_t* out_size) {
    const SafetensorInfo* info = safetensors_find(sf, name);
    if (!info) return NULL;
    if (out_size) *out_size = info->size;
    return (const void*)(sf->data + info->offset);
}

/* ============================================================================
 * SafetensorsMmap (zero-copy) — new API
 * ============================================================================ */

SafetensorsMmap* safetensors_load_mmap(const char* path) {
    if (!path) return NULL;

    SafetensorsMmap* sm = (SafetensorsMmap*)calloc(1, sizeof(SafetensorsMmap));
    if (!sm) return NULL;

    sm->owns_mapping = 1;

#ifdef _WIN32
    /* Windows mmap via CreateFileMapping + MapViewOfFile */
    HANDLE hFile = CreateFileA(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "safetensors_load_mmap: CreateFile failed for '%s' (err=%lu)\n",
                path, GetLastError());
        free(sm);
        return NULL;
    }
    sm->file_handle = (void*)hFile;

    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) {
        fprintf(stderr, "safetensors_load_mmap: GetFileSizeEx failed\n");
        CloseHandle(hFile);
        free(sm);
        return NULL;
    }
    sm->file_size = (size_t)fileSize.QuadPart;

    HANDLE hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) {
        fprintf(stderr, "safetensors_load_mmap: CreateFileMapping failed (err=%lu)\n", GetLastError());
        CloseHandle(hFile);
        free(sm);
        return NULL;
    }

    void* mapped = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);  /* Can close mapping object after MapViewOfFile */
    if (!mapped) {
        fprintf(stderr, "safetensors_load_mmap: MapViewOfFile failed (err=%lu)\n", GetLastError());
        CloseHandle(hFile);
        free(sm);
        return NULL;
    }
    sm->mapped_data = mapped;

#else
    /* POSIX mmap */
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "safetensors_load_mmap: open failed for '%s'\n", path);
        free(sm);
        return NULL;
    }
    sm->file_handle = (void*)(intptr_t)fd;

    struct stat st;
    if (fstat(fd, &st) < 0) {
        fprintf(stderr, "safetensors_load_mmap: fstat failed\n");
        close(fd);
        free(sm);
        return NULL;
    }
    sm->file_size = (size_t)st.st_size;

    void* mapped = mmap(NULL, sm->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "safetensors_load_mmap: mmap failed\n");
        close(fd);
        free(sm);
        return NULL;
    }
    sm->mapped_data = mapped;
#endif

    /* Parse header: first 8 bytes = header length (little-endian uint64) */
    if (sm->file_size < 8) {
        fprintf(stderr, "safetensors_load_mmap: file too small (%zu bytes)\n", sm->file_size);
        safetensors_mmap_free(sm);
        return NULL;
    }

    uint64_t header_len = 0;
    memcpy(&header_len, sm->mapped_data, sizeof(uint64_t));

    if (8 + header_len > sm->file_size) {
        fprintf(stderr, "safetensors_load_mmap: header_len (%llu) exceeds file_size (%zu)\n",
                (unsigned long long)header_len, sm->file_size);
        safetensors_mmap_free(sm);
        return NULL;
    }

    sm->header_size = (size_t)header_len;

    /* Extract header JSON as null-terminated string */
    sm->header_json = (char*)malloc(sm->header_size + 1);
    if (!sm->header_json) {
        safetensors_mmap_free(sm);
        return NULL;
    }
    memcpy(sm->header_json, (const char*)sm->mapped_data + 8, sm->header_size);
    sm->header_json[sm->header_size] = '\0';

    /* Count and parse tensors */
    int num_tensors = 0;
    const char* p = sm->header_json;
    while ((p = strstr(p, "\"dtype\"")) != NULL) {
        num_tensors++;
        p++;
    }

    sm->num_tensors = num_tensors;
    sm->tensors = (SafetensorInfo*)calloc(num_tensors, sizeof(SafetensorInfo));
    if (!sm->tensors) {
        safetensors_mmap_free(sm);
        return NULL;
    }

    /* Parse each tensor's metadata */
    int idx = 0;
    p = sm->header_json;
    while (idx < num_tensors && (p = strstr(p, "\"dtype\"")) != NULL) {
        const char* obj_start = p;
        while (obj_start > sm->header_json && *obj_start != '{') obj_start--;

        const char* name_search = obj_start;
        while (name_search > sm->header_json && (*name_search == '{' || *name_search == ' ' || *name_search == ',' || *name_search == '\n' || *name_search == '\r')) name_search--;
        while (name_search > sm->header_json && (*name_search == ' ' || *name_search == '\n' || *name_search == '\r')) name_search--;

        if (*name_search == '"') {
            const char* name_end = name_search;
            while (name_search > sm->header_json && *name_search != '"') name_search--;
            const char* name_start = name_search + 1;
            size_t name_len = (size_t)(name_end - name_start);
            if (name_len > 0 && name_len < 256) {
                char name_buf[256];
                memcpy(name_buf, name_start, name_len);
                name_buf[name_len] = '\0';
                sm->tensors[idx].name = strdup(name_buf);
            }
        }

        /* Parse shape */
        int shape[8];
        int ndim = json_find_array_int(obj_start, "shape", shape, 8);
        sm->tensors[idx].ndim = ndim;
        if (ndim > 0) {
            sm->tensors[idx].shape = (int*)malloc(ndim * sizeof(int));
            memcpy(sm->tensors[idx].shape, shape, ndim * sizeof(int));
        }

        /* Calculate size */
        uint64_t size = 1;
        for (int i = 0; i < ndim; i++) size *= shape[i];
        sm->tensors[idx].size = size;

        /* Parse data_offsets */
        int offsets[2];
        int n_off = json_find_array_int(obj_start, "data_offsets", offsets, 2);
        if (n_off == 2) {
            sm->tensors[idx].offset = (uint64_t)offsets[0];
        }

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
        if (sm->file_handle && sm->file_handle != INVALID_HANDLE_VALUE) {
            CloseHandle((HANDLE)sm->file_handle);
        }
#else
        munmap(sm->mapped_data, sm->file_size);
        if (sm->file_handle) {
            close((int)(intptr_t)sm->file_handle);
        }
#endif
    }

    free(sm);
}

const SafetensorInfo* safetensors_mmap_find(const SafetensorsMmap* sm, const char* name) {
    if (!sm || !name) return NULL;
    for (int i = 0; i < sm->num_tensors; i++) {
        if (sm->tensors[i].name && strcmp(sm->tensors[i].name, name) == 0) {
            return &sm->tensors[i];
        }
    }
    return NULL;
}

const bf16* safetensors_mmap_get_data(const SafetensorsMmap* sm, const char* name, uint64_t* out_size) {
    const SafetensorInfo* info = safetensors_mmap_find(sm, name);
    if (!info) return NULL;
    if (out_size) *out_size = info->size;

    /* Data section starts after 8-byte header length + header JSON */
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
