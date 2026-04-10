#ifndef BATCH_H
#define BATCH_H

#include "../core/tensor.h"
#include "../glm_ocr_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Batch inference arguments.
 *
 * Used to run inference on multiple images in parallel using OpenMP.
 * Each image+prompt pair is processed independently.
 */
typedef struct {
    GlmOcrModel* model;           /* Shared model (read-only during inference) */
    const Tensor** images;        /* Array of image tensors */
    const char** prompts;         /* Array of prompt strings (may be NULL) */
    int* prompt_token_ids;        /* Array of prompt token ID arrays (may be NULL) */
    int* prompt_lengths;          /* Array of prompt lengths (may be NULL) */
    int num_images;               /* Number of images in batch */
    int max_tokens;               /* Maximum tokens to generate per image */
    float temperature;            /* Sampling temperature */
    char** output_texts;          /* Output: generated texts (caller-allocated array of pointers) */
    int* output_lengths;          /* Output: number of tokens per image */
    int** output_tokens;          /* Output: token arrays (caller-allocated) */
    float* confidences;           /* Output: average confidence per image (optional, may be NULL) */
} BatchInferenceArgs;

/**
 * Run batch inference on multiple images.
 *
 * If OpenMP is available, images are processed in parallel.
 * The caller must pre-allocate output arrays:
 *   - output_texts: array of char* (each will be malloc'd)
 *   - output_lengths: array of int
 *   - output_tokens: array of int* (each will be malloc'd)
 *   - confidences: array of float (optional)
 *
 * @param args Batch inference arguments
 * @return 0 on success, -1 on failure
 */
int glm_ocr_batch_infer(BatchInferenceArgs* args);

/**
 * Free output arrays from batch inference.
 *
 * @param args Batch inference args (outputs will be freed)
 */
void glm_ocr_batch_free_outputs(BatchInferenceArgs* args);

#ifdef __cplusplus
}
#endif

#endif // BATCH_H
