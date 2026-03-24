/**
 * Lazy Model Loader Header.
 */
#ifndef LAZY_MODEL_LOADER_H
#define LAZY_MODEL_LOADER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// Definir BUILDING_DLL automaticamente ao compilar este arquivo
#ifdef _WIN32
    #ifndef BUILDING_DLL
        #define BUILDING_DLL
    #endif
#endif

// Definir macro EXPORT
#ifdef _WIN32
    #ifdef BUILDING_DLL
        #define EXPORT __declspec(dllexport)
    #else
        #define EXPORT __declspec(dllimport)
    #endif
#else
    #define EXPORT __attribute__((visibility("default")))
#endif

#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

// Forward declaration
typedef struct LazyModelLoader LazyModelLoader;

// Statistics
typedef struct {
    int embedding_loaded;
    int layers_loaded;
    int layers_unloaded;
    int layers_executed;  // CUDA: numero de layers executadas na GPU
    double peak_ram_mb;
} LazyModelStats;

// API
EXPORT LazyModelLoader* lazy_model_loader_create(const char* model_path);
EXPORT bool lazy_model_loader_open(LazyModelLoader* loader);
EXPORT bool lazy_model_loader_load_embedding(LazyModelLoader* loader);
EXPORT Tensor* lazy_model_loader_forward_embedding(LazyModelLoader* loader, Tensor* input_ids);
EXPORT Tensor* lazy_model_loader_forward_layer(LazyModelLoader* loader, int layer_idx, Tensor* input);
EXPORT Tensor* lazy_model_loader_forward_lm_head(LazyModelLoader* loader, Tensor* hidden);
EXPORT LazyModelStats lazy_model_loader_get_stats(LazyModelLoader* loader);
EXPORT void lazy_model_loader_destroy(LazyModelLoader* loader);
EXPORT void lazy_model_loader_free_tensor(Tensor* t);

// Weight access functions for GPU interop
EXPORT int lazy_model_loader_get_weight_offset(
    LazyModelLoader* loader,
    int layer_idx,
    const char* weight_name,
    size_t* out_offset,
    size_t* out_size
);

EXPORT float* lazy_model_loader_get_weight_data(
    LazyModelLoader* loader,
    int layer_idx,
    const char* weight_name
);

// Heterogeneous pipeline weight access (no loader parameter - uses global config)
EXPORT float* heterogeneous_pipeline_get_weight_data(
    int layer_idx,
    const char* weight_name
);

EXPORT int heterogeneous_pipeline_get_weight_offset(
    int layer_idx,
    const char* weight_name,
    size_t* out_offset,
    size_t* out_size
);

EXPORT void heterogeneous_pipeline_set_loader(void* loader);

// Forward declaration for BufferPool (defined in buffer_pool.h)
typedef struct BufferPool BufferPool;

#ifdef __cplusplus
}
#endif

#endif // LAZY_MODEL_LOADER_H
