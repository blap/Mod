#ifndef IMAGE_LOADER_H
#define IMAGE_LOADER_H

#include "core/bfloat16.h"
#include "core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Image loader for inferencepio.
 *
 * Loads images and converts to model input format.
 * Uses stb_image.h for image decoding.
 */

/**
 * Load an image file and convert to model input tensor.
 *
 * @param path Path to image file (PNG, JPG, etc.)
 * @param target_size Target image size (e.g., 336 for GLM-OCR)
 * @param out Output tensor [1, 3, 2, target_size, target_size] (caller-allocated)
 * @return 0 on success, -1 on failure
 */
int image_load(const char* path, int target_size, Tensor* out);

/**
 * Get supported image formats.
 */
const char** image_supported_formats(int* count);

#ifdef __cplusplus
}
#endif

#endif // IMAGE_LOADER_H
