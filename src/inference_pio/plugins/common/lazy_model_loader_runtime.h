/**
 * ============================================================================
 * LAZY MODEL LOADER - Runtime Dynamic Loading Wrapper
 * ============================================================================
 *
 * Wrapper para carregar funções das DLLs dependentes em runtime.
 * Elimina necessidade de .lib files no link-time.
 *
 * Autor: AI Assistant
 * Data: 2026-03-10
 * ============================================================================
 */

#ifndef LAZY_MODEL_LOADER_RUNTIME_H
#define LAZY_MODEL_LOADER_RUNTIME_H

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "tensor.h"

// ============================================================================
// Function pointer types
// ============================================================================

typedef Tensor* (*tensor_rms_norm_fn)(Tensor* input, Tensor* weight, Tensor* output, double eps);
typedef Tensor* (*gqa_attention_scores_fn)(Tensor* q, Tensor* k, Tensor* v, Tensor* output, int batch, int seq_len, int num_heads, int kv_heads, int head_dim);
typedef Tensor* (*gqa_attention_output_fn)(Tensor* attn_out, Tensor* w, Tensor* residual, Tensor* output, int batch, int seq_len, int hidden_size, int head_dim, int num_heads);
typedef Tensor* (*qwen3_swiglu_mlp_forward_tensor_fn)(Tensor* hidden, Tensor* gate_proj, Tensor* up_proj, Tensor* down_proj, Tensor* output, int batch, int seq_len, int hidden_size, int intermediate_size);
typedef Tensor* (*lm_head_matmul_tensor_fn)(Tensor* hidden, Tensor* weight, Tensor* output, int batch, int seq_len, int hidden_size, int vocab_size);

// ============================================================================
// Runtime loader struct
// ============================================================================

typedef struct {
#ifdef _WIN32
    HMODULE gqa_lib;
    HMODULE swiglu_lib;
    HMODULE lm_head_lib;
    HMODULE rms_norm_lib;
#else
    void* gqa_lib;
    void* swiglu_lib;
    void* lm_head_lib;
    void* rms_norm_lib;
#endif
    
    tensor_rms_norm_fn rms_norm;
    gqa_attention_scores_fn gqa_scores;
    gqa_attention_output_fn gqa_output;
    qwen3_swiglu_mlp_forward_tensor_fn swiglu_mlp;
    lm_head_matmul_tensor_fn lm_head;
} LazyLoaderRuntime;

// ============================================================================
// Functions
// ============================================================================

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Initialize runtime loader.
 * 
 * @param rt Pointer to LazyLoaderRuntime struct
 * @return 0 se sucesso, -1 se erro
 */
static inline int lazy_loader_runtime_init(LazyLoaderRuntime* rt) {
    if (!rt) return -1;
    
    // Initialize
#ifdef _WIN32
    rt->gqa_lib = NULL;
    rt->swiglu_lib = NULL;
    rt->lm_head_lib = NULL;
    rt->rms_norm_lib = NULL;
#else
    rt->gqa_lib = rt->swiglu_lib = rt->lm_head_lib = rt->rms_norm_lib = NULL;
#endif
    rt->rms_norm = NULL;
    rt->gqa_scores = NULL;
    rt->gqa_output = NULL;
    rt->swiglu_mlp = NULL;
    rt->lm_head = NULL;
    
    // Load DLLs
#ifdef _WIN32
    rt->gqa_lib = LoadLibraryA("libgqa.dll");
    rt->swiglu_lib = LoadLibraryA("libswiglu_mlp.dll");
    rt->lm_head_lib = LoadLibraryA("liblm_head_matmul_tensor.dll");
    rt->rms_norm_lib = LoadLibraryA("rms_norm.dll");
    
    if (!rt->gqa_lib || !rt->swiglu_lib || !rt->lm_head_lib || !rt->rms_norm_lib) {
        fprintf(stderr, "[ERRO] lazy_loader_runtime_init: falha ao carregar DLLs\n");
        return -1;
    }
    
    // Get function pointers
    rt->rms_norm = (tensor_rms_norm_fn)GetProcAddress(rt->rms_norm_lib, "tensor_rms_norm");
    rt->gqa_scores = (gqa_attention_scores_fn)GetProcAddress(rt->gqa_lib, "gqa_attention_scores");
    rt->gqa_output = (gqa_attention_output_fn)GetProcAddress(rt->gqa_lib, "gqa_attention_output");
    rt->swiglu_mlp = (qwen3_swiglu_mlp_forward_tensor_fn)GetProcAddress(rt->swiglu_lib, "qwen3_swiglu_mlp_forward_tensor");
    rt->lm_head = (lm_head_matmul_tensor_fn)GetProcAddress(rt->lm_head_lib, "lm_head_matmul_tensor");
#else
    // Linux/POSIX
    rt->gqa_lib = dlopen("libgqa.so", RTLD_NOW);
    rt->swiglu_lib = dlopen("libswiglu_mlp.so", RTLD_NOW);
    rt->lm_head_lib = dlopen("liblm_head_matmul_tensor.so", RTLD_NOW);
    rt->rms_norm_lib = dlopen("rms_norm.so", RTLD_NOW);
    
    if (!rt->gqa_lib || !rt->swiglu_lib || !rt->lm_head_lib || !rt->rms_norm_lib) {
        fprintf(stderr, "[ERRO] lazy_loader_runtime_init: falha ao carregar DLLs: %s\n", dlerror());
        return -1;
    }
    
    // Get function pointers
    rt->rms_norm = (tensor_rms_norm_fn)dlsym(rt->rms_norm_lib, "tensor_rms_norm");
    rt->gqa_scores = (gqa_attention_scores_fn)dlsym(rt->gqa_lib, "gqa_attention_scores");
    rt->gqa_output = (gqa_attention_output_fn)dlsym(rt->gqa_lib, "gqa_attention_output");
    rt->swiglu_mlp = (qwen3_swiglu_mlp_forward_tensor_fn)dlsym(rt->swiglu_lib, "qwen3_swiglu_mlp_forward_tensor");
    rt->lm_head = (lm_head_matmul_tensor_fn)dlsym(rt->lm_head_lib, "lm_head_matmul_tensor");
#endif
    
    // Validate
    if (!rt->rms_norm || !rt->gqa_scores || !rt->gqa_output || !rt->swiglu_mlp || !rt->lm_head) {
        fprintf(stderr, "[ERRO] lazy_loader_runtime_init: falha ao carregar funções\n");
        return -1;
    }
    
    return 0;
}

/**
 * Cleanup runtime loader.
 * 
 * @param rt Pointer to LazyLoaderRuntime struct
 */
static inline void lazy_loader_runtime_cleanup(LazyLoaderRuntime* rt) {
    if (!rt) return;
    
#ifdef _WIN32
    if (rt->gqa_lib) FreeLibrary(rt->gqa_lib);
    if (rt->swiglu_lib) FreeLibrary(rt->swiglu_lib);
    if (rt->lm_head_lib) FreeLibrary(rt->lm_head_lib);
    if (rt->rms_norm_lib) FreeLibrary(rt->rms_norm_lib);
#else
    if (rt->gqa_lib) dlclose(rt->gqa_lib);
    if (rt->swiglu_lib) dlclose(rt->swiglu_lib);
    if (rt->lm_head_lib) dlclose(rt->lm_head_lib);
    if (rt->rms_norm_lib) dlclose(rt->rms_norm_lib);
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* LAZY_MODEL_LOADER_RUNTIME_H */
