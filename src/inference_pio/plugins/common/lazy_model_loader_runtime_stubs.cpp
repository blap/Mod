/**
 * ============================================================================
 * LAZY MODEL LOADER - Runtime Stubs
 * ============================================================================
 *
 * Stub functions que carregam DLLs dependentes em runtime.
 * Substitui link-time linking por runtime dynamic loading.
 *
 * Autor: AI Assistant
 * Data: 2026-03-10
 * ============================================================================
 */

#include "tensor.h"
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// ============================================================================
// Function pointer types (RAW POINTER VERSIONS for compatibility)
// ============================================================================

// RMSNorm com float* (assinatura simples exportada pela DLL)
typedef void (*rms_norm_fn)(float* input, float* weight, float* out, int size, float eps);

// GQA Attention scores with raw float* (for lazy_model_loader compatibility)
typedef void (*gqa_attention_scores_raw_fn)(
    const float* Q, const float* K,
    float* scores,
    int B, int Q_H, int KV_H, int S_q, int S_k, int D,
    int n_rep, float scale
);

// GQA Attention output with raw float* (for lazy_model_loader compatibility)
typedef void (*gqa_attention_output_raw_fn)(
    const float* scores, const float* V,
    float* output,
    int B, int Q_H, int KV_H, int S_q, int S_k, int D,
    int n_rep
);

// SwiGLU MLP with raw float* (for lazy_model_loader compatibility)
typedef void (*qwen3_swiglu_mlp_forward_raw_fn)(
    const float* hidden_ptr,
    const float* gate_w_ptr,
    const float* gate_b_ptr,
    const float* up_w_ptr,
    const float* up_b_ptr,
    const float* down_w_ptr,
    const float* down_b_ptr,
    float* output_ptr,
    int B, int S, int D,
    int intermediate_size
);

// LM Head with raw float* (for lazy_model_loader compatibility)
typedef void (*lm_head_matmul_tensor_raw_fn)(
    const float* hidden_ptr,
    const float* weight_ptr,
    float* logits_ptr,
    int B, int S, int H, int V
);

// ============================================================================
// Global function pointers (loaded at runtime)
// ============================================================================

static rms_norm_fn g_rms_norm = NULL;
static gqa_attention_scores_raw_fn g_gqa_scores_raw = NULL;
static gqa_attention_output_raw_fn g_gqa_output_raw = NULL;
static qwen3_swiglu_mlp_forward_raw_fn g_swiglu_mlp_raw = NULL;
static lm_head_matmul_tensor_raw_fn g_lm_head_raw = NULL;

// ============================================================================
// Initialization (called once)
// ============================================================================

static int init_runtime(void) {
    if (g_rms_norm) return 0;  // Already initialized

#ifdef _WIN32
    // Obter diretório do módulo atual para carregar DLLs com caminho completo
    char module_path[MAX_PATH];
    HMODULE hModule = NULL;
    
    // Obter handle do módulo atual
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | 
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCSTR)&init_runtime, &hModule)) {
        fprintf(stderr, "[ERRO] init_runtime: falha ao obter modulo atual\n");
        // Fallback: tentar carregar sem caminho
    } else {
        // Obter caminho completo do módulo
        GetModuleFileNameA(hModule, module_path, MAX_PATH);
        
        // Extrair diretório
        char* last_backslash = strrchr(module_path, '\\');
        if (last_backslash) {
            *last_backslash = '\0';
        }
        
        fprintf(stderr, "[RUNTIME] Diretorio das DLLs: %s\n", module_path);
    }
    
    // Construir caminhos completos para as DLLs
    char dll_path[MAX_PATH];
    
    // Load dependent DLLs with full path
    sprintf(dll_path, "%s\\rms_norm.dll", module_path);
    HMODULE rms_lib = LoadLibraryA(dll_path);
    
    sprintf(dll_path, "%s\\libgqa.dll", module_path);
    HMODULE gqa_lib = LoadLibraryA(dll_path);
    
    sprintf(dll_path, "%s\\libswiglu_mlp.dll", module_path);
    HMODULE swiglu_lib = LoadLibraryA(dll_path);
    
    sprintf(dll_path, "%s\\liblm_head_matmul_tensor.dll", module_path);
    HMODULE lm_head_lib = LoadLibraryA(dll_path);

    if (!rms_lib || !gqa_lib || !swiglu_lib || !lm_head_lib) {
        fprintf(stderr, "[ERRO] init_runtime: falha ao carregar DLLs\n");
        fprintf(stderr, "  rms_norm.dll: %s\n", rms_lib ? "OK" : "FAIL");
        fprintf(stderr, "  libgqa.dll: %s\n", gqa_lib ? "OK" : "FAIL");
        fprintf(stderr, "  libswiglu_mlp.dll: %s\n", swiglu_lib ? "OK" : "FAIL");
        fprintf(stderr, "  liblm_head_matmul_tensor.dll: %s\n", lm_head_lib ? "OK" : "FAIL");
        return -1;
    }

    // Load function pointers com logging detalhado
    fprintf(stderr, "[RUNTIME] Carregando ponteiros de funcao...\n");
    
    // Carregar rms_norm (assinatura simples: float*)
    g_rms_norm = (rms_norm_fn)GetProcAddress(rms_lib, "rms_norm");
    fprintf(stderr, "  [RUNTIME] g_rms_norm (rms_norm): %p\n", (void*)g_rms_norm);
    
    g_gqa_scores_raw = (gqa_attention_scores_raw_fn)GetProcAddress(gqa_lib, "gqa_attention_scores");
    fprintf(stderr, "  [RUNTIME] g_gqa_scores_raw: %p\n", (void*)g_gqa_scores_raw);
    
    g_gqa_output_raw = (gqa_attention_output_raw_fn)GetProcAddress(gqa_lib, "gqa_attention_output");
    fprintf(stderr, "  [RUNTIME] g_gqa_output_raw: %p\n", (void*)g_gqa_output_raw);
    
    // Carregar qwen3_swiglu_mlp_forward (sem _tensor no nome)
    g_swiglu_mlp_raw = (qwen3_swiglu_mlp_forward_raw_fn)GetProcAddress(swiglu_lib, "qwen3_swiglu_mlp_forward");
    fprintf(stderr, "  [RUNTIME] g_swiglu_mlp_raw (qwen3_swiglu_mlp_forward): %p\n", (void*)g_swiglu_mlp_raw);
    
    g_lm_head_raw = (lm_head_matmul_tensor_raw_fn)GetProcAddress(lm_head_lib, "lm_head_matmul_tensor");
    fprintf(stderr, "  [RUNTIME] g_lm_head_raw: %p\n", (void*)g_lm_head_raw);
#else
    // Linux/Unix implementation
    void* rms_lib = dlopen("rms_norm.so", RTLD_NOW);
    void* gqa_lib = dlopen("libgqa.so", RTLD_NOW);
    void* swiglu_lib = dlopen("libswiglu_mlp.so", RTLD_NOW);
    void* lm_head_lib = dlopen("liblm_head_matmul_tensor.so", RTLD_NOW);

    if (!rms_lib || !gqa_lib || !swiglu_lib || !lm_head_lib) {
        fprintf(stderr, "[ERRO] init_runtime: falha ao carregar DLLs: %s\n", dlerror());
        return -1;
    }

    g_rms_norm = (tensor_rms_norm_fn)dlsym(rms_lib, "tensor_rms_norm");
    g_gqa_scores_raw = (gqa_attention_scores_raw_fn)dlsym(gqa_lib, "gqa_attention_scores");
    g_gqa_output_raw = (gqa_attention_output_raw_fn)dlsym(gqa_lib, "gqa_attention_output");
    g_swiglu_mlp_raw = (qwen3_swiglu_mlp_forward_tensor_raw_fn)dlsym(swiglu_lib, "qwen3_swiglu_mlp_forward_tensor");
    g_lm_head_raw = (lm_head_matmul_tensor_raw_fn)dlsym(lm_head_lib, "lm_head_matmul_tensor");
#endif

    if (!g_rms_norm || !g_gqa_scores_raw || !g_gqa_output_raw || !g_swiglu_mlp_raw || !g_lm_head_raw) {
        fprintf(stderr, "[ERRO] init_runtime: falha ao carregar funcoes\n");
        fprintf(stderr, "  g_rms_norm: %p (required)\n", (void*)g_rms_norm);
        fprintf(stderr, "  g_gqa_scores_raw: %p (required)\n", (void*)g_gqa_scores_raw);
        fprintf(stderr, "  g_gqa_output_raw: %p (required)\n", (void*)g_gqa_output_raw);
        fprintf(stderr, "  g_swiglu_mlp_raw: %p (required)\n", (void*)g_swiglu_mlp_raw);
        fprintf(stderr, "  g_lm_head_raw: %p (required)\n", (void*)g_lm_head_raw);
        return -1;
    }

    fprintf(stderr, "[RUNTIME] TODAS as funcoes carregadas com sucesso!\n");
    return 0;
}

// ============================================================================
// Stub functions (exported for lazy_model_loader)
// ============================================================================

#ifdef __cplusplus
extern "C" {
#endif

// RMSNorm wrapper - converte Tensor* para float* e chama a função da DLL
void tensor_rms_norm(Tensor* input, Tensor* weight, Tensor* out, float eps) {
    if (!g_rms_norm) {
        init_runtime();
        if (!g_rms_norm) {
            fprintf(stderr, "[ERRO] tensor_rms_norm: não inicializado\n");
            return;
        }
    }
    // Extrair ponteiros e tamanho dos tensores
    float* input_data = input->data;
    float* weight_data = weight->data;
    float* out_data = out->data;
    int size = input->size;
    
    g_rms_norm(input_data, weight_data, out_data, size, eps);
}

// GQA Attention scores - RAW float* version for lazy_model_loader compatibility
void gqa_attention_scores(
    const float* Q, const float* K,
    float* scores,
    int B, int Q_H, int KV_H, int S_q, int S_k, int D,
    int n_rep, float scale
) {
    if (!g_gqa_scores_raw) {
        init_runtime();
        if (!g_gqa_scores_raw) {
            fprintf(stderr, "[ERRO] gqa_attention_scores: não inicializado\n");
            return;
        }
    }
    g_gqa_scores_raw(Q, K, scores, B, Q_H, KV_H, S_q, S_k, D, n_rep, scale);
}

// GQA Attention output - RAW float* version for lazy_model_loader compatibility
void gqa_attention_output(
    const float* scores, const float* V,
    float* output,
    int B, int Q_H, int KV_H, int S_q, int S_k, int D,
    int n_rep
) {
    if (!g_gqa_output_raw) {
        init_runtime();
        if (!g_gqa_output_raw) {
            fprintf(stderr, "[ERRO] gqa_attention_output: não inicializado\n");
            return;
        }
    }
    g_gqa_output_raw(scores, V, output, B, Q_H, KV_H, S_q, S_k, D, n_rep);
}

// SwiGLU MLP wrapper - remove bias parameters e chama função da DLL
void qwen3_swiglu_mlp_forward_tensor(
    const float* hidden_ptr,
    const float* gate_w_ptr,
    const float* gate_b_ptr,
    const float* up_w_ptr,
    const float* up_b_ptr,
    const float* down_w_ptr,
    const float* down_b_ptr,
    float* output_ptr,
    int B, int S, int D,
    int intermediate_size
) {
    if (!g_swiglu_mlp_raw) {
        init_runtime();
        if (!g_swiglu_mlp_raw) {
            fprintf(stderr, "[ERRO] qwen3_swiglu_mlp_forward_tensor: não inicializado\n");
            return;
        }
    }
    // Chamar função da DLL com bias (gate_b_ptr, up_b_ptr, down_b_ptr podem ser nullptr)
    g_swiglu_mlp_raw(hidden_ptr, gate_w_ptr, gate_b_ptr, up_w_ptr, up_b_ptr, down_w_ptr, down_b_ptr,
                     output_ptr, B, S, D, intermediate_size);
}

// LM Head - RAW float* version for lazy_model_loader compatibility
void lm_head_matmul_tensor(
    const float* hidden_ptr,
    const float* weight_ptr,
    float* logits_ptr,
    int B, int S, int H, int V
) {
    if (!g_lm_head_raw) {
        init_runtime();
        if (!g_lm_head_raw) {
            fprintf(stderr, "[ERRO] lm_head_matmul_tensor: não inicializado\n");
            return;
        }
    }
    g_lm_head_raw(hidden_ptr, weight_ptr, logits_ptr, B, S, H, V);
}

#ifdef __cplusplus
}
#endif
