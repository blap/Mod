#ifndef SAFETENSORS_H
#define SAFETENSORS_H

#include <stdint.h>
#include <stddef.h>
#include "../core/bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Safetensors file loader.
 *
 * Safetensors format:
 *   - 8 bytes: header length (uint64, little-endian)
 *   - N bytes: JSON header (UTF-8)
 *   - Remaining: raw tensor data
 *
 * Header JSON example:
 *   {"vision_model.patch_embed.conv.weight":{"dtype":"BF16","shape":[1024,3,2,14,14],"data_offsets":[0,1769472]},...}
 */

typedef struct {
    char* name;        /* Tensor name (copied) */
    int* shape;        /* Tensor shape */
    int ndim;          /* Number of dimensions */
    uint64_t offset;   /* Byte offset in data section */
    uint64_t size;     /* Number of elements */
} SafetensorInfo;

typedef struct {
    SafetensorInfo* tensors;  /* Array of tensor metadata */
    int num_tensors;
    uint8_t* data;            /* Raw data buffer (loaded into memory) */
    uint64_t data_size;       /* Size of data buffer in bytes */
} SafetensorsFile;

/**
 * Safetensors with memory-mapped file (zero-copy).
 *
 * Uses OS mmap to map the file directly into virtual memory.
 * Data access is done via direct pointer — no copy needed.
 * The header JSON is parsed and kept as a string for lookup.
 */
typedef struct {
    void* file_handle;        /* HANDLE (Windows) or fd (POSIX) */
    void* mapped_data;        /* Pointer to mmap'd region */
    size_t file_size;         /* Total file size */
    size_t header_size;       /* JSON header length in bytes */
    char* header_json;        /* Parsed header JSON string (null-terminated) */
    SafetensorInfo* tensors;  /* Parsed tensor metadata */
    int num_tensors;
    int owns_mapping;         /* If 1, safetensors_mmap_free will unmap */
} SafetensorsMmap;

/**
 * Load a safetensors file from disk (full copy into memory).
 *
 * @param path Path to .safetensors file
 * @return SafetensorsFile struct, or NULL on failure
 */
SafetensorsFile* safetensors_load(const char* path);

/**
 * Free SafetensorsFile.
 */
void safetensors_free(SafetensorsFile* sf);

/**
 * Find tensor by name.
 *
 * @return Pointer to SafetensorInfo, or NULL if not found
 */
const SafetensorInfo* safetensors_find(const SafetensorsFile* sf, const char* name);

/**
 * Get pointer to raw data for a tensor (bf16 array).
 *
 * @return Pointer to bf16 data, or NULL if tensor not found
 */
const void* safetensors_get_data(const SafetensorsFile* sf, const char* name, uint64_t* out_size);

/* ========================================================================
 * Memory-mapped (zero-copy) API
 * ======================================================================== */

/**
 * Load a safetensors file using memory-mapped I/O (zero-copy).
 *
 * This maps the file directly into virtual memory without copying.
 * Tensor data is accessed via direct pointers into the mapped region.
 * Much faster for large models (e.g., 2.5 GB GLM-OCR).
 *
 * @param path Path to .safetensors file
 * @return SafetensorsMmap struct, or NULL on failure
 */
SafetensorsMmap* safetensors_load_mmap(const char* path);

/**
 * Free SafetensorsMmap and unmap file.
 */
void safetensors_mmap_free(SafetensorsMmap* sm);

/**
 * Find tensor by name in mmap'd safetensors.
 *
 * @return Pointer to SafetensorInfo, or NULL if not found
 */
const SafetensorInfo* safetensors_mmap_find(const SafetensorsMmap* sm, const char* name);

/**
 * Get pointer to raw bf16 data for a tensor (zero-copy).
 *
 * The returned pointer points directly into the mmap'd region.
 * Do NOT free it — it's owned by the SafetensorsMmap.
 *
 * @return Pointer to bf16 data, or NULL if tensor not found
 */
const bf16* safetensors_mmap_get_data(const SafetensorsMmap* sm, const char* name, uint64_t* out_size);

/**
 * Get the number of tensors in the mmap'd safetensors.
 */
int safetensors_mmap_num_tensors(const SafetensorsMmap* sm);

/**
 * Get tensor info by index.
 *
 * @param sm SafetensorsMmap
 * @param index Tensor index (0 to num_tensors-1)
 * @return Pointer to SafetensorInfo, or NULL if index out of range
 */
const SafetensorInfo* safetensors_mmap_get_info(const SafetensorsMmap* sm, int index);

#ifdef __cplusplus
}
#endif

#endif // SAFETENSORS_H
