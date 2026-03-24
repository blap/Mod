/**
 * =============================================================================
 * TENSOR.H - Inference PIO Tensor Operations API
 * =============================================================================
 *
 * Header para operações com tensores no Inference PIO.
 * Fornece uma API unificada em C para criação, manipulação e operações
 * matemáticas com tensores em CPU e CUDA.
 *
 * Author: Inference PIO Team
 * Date: 2026-02-27
 * =============================================================================
 */

#ifndef INFERENCE_PIO_TENSOR_H
#define INFERENCE_PIO_TENSOR_H

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT __attribute__((visibility("default")))
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * STRUCTURES
 * ============================================================================ */

/**
 * Shared Tensor Structure.
 */
typedef struct {
    float* data;      /**< Ponteiro para dados do tensor */
    int* shape;       /**< Array com dimensões do tensor */
    int ndim;         /**< Número de dimensões */
    int size;         /**< Número total de elementos */
    int device_id;    /**< ID do device: -1=CPU, >=0=CUDA GPU ID */
    bool owns_data;   /**< true se tensor é dono dos dados */
} Tensor;

/* ============================================================================
 * CORE MEMORY MANAGEMENT
 * ============================================================================ */

EXPORT Tensor* create_tensor(int* shape, int ndim, int device_id);
EXPORT void free_tensor(Tensor* tensor);
EXPORT void tensor_load_data(Tensor* t, float* buffer, int size);
EXPORT int tensor_get_size(Tensor* tensor);
EXPORT float* tensor_get_data(Tensor* tensor);
EXPORT void tensor_fill(Tensor* t, float value);

/* ============================================================================
 * MATH OPERATIONS
 * ============================================================================ */

EXPORT void tensor_matmul(Tensor* A, Tensor* B, Tensor* C);
EXPORT void tensor_add(Tensor* A, Tensor* B, Tensor* C);
EXPORT void tensor_mul(Tensor* A, Tensor* B, Tensor* C);

/* ============================================================================
 * ACTIVATION FUNCTIONS
 * ============================================================================ */

EXPORT void tensor_softmax(Tensor* input, Tensor* out);
EXPORT void tensor_silu(Tensor* input, Tensor* out);
EXPORT void tensor_gelu(Tensor* input, Tensor* out);

/* ============================================================================
 * NORMALIZATION
 * ============================================================================ */

EXPORT void tensor_rms_norm(Tensor* input, Tensor* weight, Tensor* out, float eps);

/* ============================================================================
 * POSITIONAL EMBEDDINGS
 * ============================================================================ */

EXPORT void tensor_rope(Tensor* q, Tensor* k, Tensor* cos, Tensor* sin, Tensor* out_q, Tensor* out_k);
EXPORT void tensor_rope_single(Tensor* tensor, int position);

/* ============================================================================
 * SPECIALIZED OPERATIONS
 * ============================================================================ */

EXPORT void tensor_slice(Tensor* input, Tensor* out, int* start_indices, int* slice_shapes);
EXPORT Tensor* tensor_resize_bilinear(Tensor* input, int new_height, int new_width);
EXPORT Tensor* tensor_load_safetensors(const char* filename, const char* tensor_name, int device_id);
EXPORT void tensor_precompute_freqs_cis(int dim, int end, float theta, Tensor* out_cos, Tensor* out_sin);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_PIO_TENSOR_H */
