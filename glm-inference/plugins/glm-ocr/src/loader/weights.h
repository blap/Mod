#ifndef WEIGHTS_H
#define WEIGHTS_H

#include "safetensors.h"
#include "../core/bfloat16.h"
#include "../core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * High-level weight loader.
 *
 * Provides convenient functions to load weights from SafetensorsFile
 * or SafetensorsMmap into model structures (Tensor*, LinearLayer*, etc.).
 */

/* ========================================================================
 * Legacy API (SafetensorsFile — full copy)
 * ======================================================================== */

/**
 * Load weights from safetensors into a Tensor (copy data).
 *
 * @param tensor Destination tensor (must be pre-allocated with correct shape)
 * @param sf Safetensors file
 * @param name Tensor name in the file
 * @return 0 on success, -1 on failure
 */
int weights_load_into_tensor(Tensor* tensor, const SafetensorsFile* sf, const char* name);

/**
 * Copy bf16 data from safetensors into a flat array.
 *
 * @param dst Destination array (must have enough space)
 * @param sf Safetensors file
 * @param name Tensor name
 * @param max_elements Maximum elements to copy
 * @return Number of elements copied, or -1 on failure
 */
int weights_load_bf16_array(bf16* dst, const SafetensorsFile* sf, const char* name, int max_elements);

/**
 * List all tensor names in the safetensors file.
 *
 * @param sf Safetensors file
 * @param out Array to receive names (caller-allocated, out_names elements)
 * @param max_names Maximum names to list
 * @return Number of names listed
 */
int weights_list_tensors(const SafetensorsFile* sf, const char** out, int max_names);

/* ========================================================================
 * Mmap API (SafetensorsMmap — zero-copy)
 * ======================================================================== */

/**
 * Copy bf16 data from mmap'd safetensors into a Tensor.
 *
 * @param tensor Destination tensor (must be pre-allocated with correct shape)
 * @param sm SafetensorsMmap
 * @param name Tensor name in the file
 * @return 0 on success, -1 on failure
 */
int weights_mmap_load_into_tensor(Tensor* tensor, const SafetensorsMmap* sm, const char* name);

/**
 * Copy bf16 data from mmap'd safetensors into a flat array.
 *
 * @param dst Destination array (must have enough space)
 * @param sm SafetensorsMmap
 * @param name Tensor name
 * @param max_elements Maximum elements to copy
 * @return Number of elements copied, or -1 on failure
 */
int weights_mmap_load_bf16_array(bf16* dst, const SafetensorsMmap* sm, const char* name, int max_elements);

/**
 * Get zero-copy pointer to bf16 data from mmap'd safetensors.
 *
 * WARNING: The returned pointer points into the mmap'd region.
 * Do NOT free it. Do NOT write to it.
 *
 * @return Pointer to bf16 data, or NULL if tensor not found
 */
const bf16* weights_mmap_get_bf16(const SafetensorsMmap* sm, const char* name, uint64_t* out_size);

/**
 * Validate that a tensor name exists and has the expected shape.
 *
 * @param sm SafetensorsMmap
 * @param name Tensor name
 * @param expected_ndim Expected number of dimensions
 * @param expected_shape Expected shape array
 * @return 0 if valid, -1 if not found or shape mismatch
 */
int weights_mmap_validate_shape(const SafetensorsMmap* sm, const char* name,
                                 int expected_ndim, const int* expected_shape);

/**
 * Print a summary of all tensors in the safetensors file.
 *
 * @param sm SafetensorsMmap
 */
void weights_mmap_print_summary(const SafetensorsMmap* sm);

#ifdef __cplusplus
}
#endif

#endif // WEIGHTS_H
