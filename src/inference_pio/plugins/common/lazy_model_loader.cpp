/**
 * ============================================================================
 * LAZY MODEL LOADER - Carregamento Lazy de Modelo Qwen3-VL-2B
 * ============================================================================
 *
 * EstratÃ©gia para hardware limitado (11GB RAM, GPU 2GB):
 * 1. NÃƒO carrega pesos no construtor
 * 2. Carrega APENAS embedding inicialmente (via mmap)
 * 3. Para cada camada: carrega -> executa -> descarrega
 * 4. MantÃ©m apenas 1 camada em RAM por vez
 *
 * Forward Pass Implementado:
 * - Embedding lookup real
 * - RMSNorm
 * - GQA Self-Attention (Q, K, V, O projections)
 * - SwiGLU MLP (gate, up, down projections)
 * - Residual connections
 * - LM Head
 *
 * Autor: AI Assistant
 * Data: 2026-03-06
 * ============================================================================
 */

#define NOMINMAX

#include "lazy_model_loader.h"
#include "tensor.h"  // Usar fun
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <algorithm>  // Para std::min
#include <stdint.h>   // Para uint64_t
#include <stdexcept>  // Para std::runtime_error

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/**
 * Raise runtime error - helper para lançar erros padronizados
 * Não retorna - sempre lança exceção ou termina o programa
 */
static void raise_runtime_error(const char* message) {
    fprintf(stderr, "[FATAL ERROR] %s\n", message);
    fflush(stderr);
    
    // Em C++, lançar exceção
    #ifdef __cplusplus
    throw std::runtime_error(message);
    #else
    // Fallback para C: abort
    abort();
    #endif
}

// ============================================================================
// CUDA KERNELS INTEGRATION
// ============================================================================

#ifdef _WIN32
#include <cuda_runtime.h>
#include <windows.h>

// CUDA DLL function pointers
typedef void (*rms_norm_fn)(float*, float*, float*, int, float);
typedef void (*gqa_attention_fn)(float*, float*, float*, float*, float*, int, int, int, int, int, int);
typedef void (*swiglu_mlp_fn)(float*, float*, float*, float*, int, int, int, int);

static HMODULE g_cuda_norm_dll = NULL;
static HMODULE g_cuda_attention_dll = NULL;
static HMODULE g_cuda_kernels_dll = NULL;

static rms_norm_fn g_rms_norm_cuda = NULL;
static gqa_attention_fn g_gqa_attention_cuda = NULL;
static swiglu_mlp_fn g_swiglu_mlp_cuda = NULL;

static void load_cuda_dlls() {
    if (g_cuda_norm_dll) return;  // Already loaded

    fprintf(stderr, "[CUDA DEBUG] Loading CUDA DLLs...\n");

    // ========================================================================
    // STRATEGY: Load from module directory first, then fallback to PATH
    // ========================================================================
    
    // Get module directory (where lazy_model_loader.dll is located)
    HMODULE hModule = GetModuleHandleA("lazy_model_loader.dll");
    char module_path[MAX_PATH];
    DWORD module_path_len = GetModuleFileNameA(hModule, module_path, MAX_PATH);
    
    if (module_path_len == 0 || module_path_len >= MAX_PATH) {
        fprintf(stderr, "[CUDA] WARNING: Failed to get module path (error=%lu)\n", GetLastError());
        // Fallback: use current directory
        strcpy(module_path, ".\\");
    } else {
        // Extract directory (remove filename)
        char* last_backslash = strrchr(module_path, '\\');
        if (last_backslash) {
            *(last_backslash + 1) = '\0';
        } else {
            strcpy(module_path, ".\\");
        }
    }
    
    fprintf(stderr, "[CUDA DEBUG] Module directory: %s\n", module_path);

    // ========================================================================
    // LOAD CUDA DLLs - Module directory first, then PATH fallback
    // ========================================================================
    
    char dll_path[MAX_PATH];
    
    // --- cuda_norm.dll ---
    snprintf(dll_path, sizeof(dll_path), "%scuda_norm.dll", module_path);
    g_cuda_norm_dll = LoadLibraryA(dll_path);
    fprintf(stderr, "[CUDA DEBUG] cuda_norm.dll (module): %p\n", (void*)g_cuda_norm_dll);
    
    if (!g_cuda_norm_dll) {
        fprintf(stderr, "[CUDA] Trying PATH fallback for cuda_norm.dll...\n");
        g_cuda_norm_dll = LoadLibraryA("cuda_norm.dll");
        fprintf(stderr, "[CUDA DEBUG] cuda_norm.dll (PATH): %p\n", (void*)g_cuda_norm_dll);
    }

    // --- cuda_attention.dll ---
    snprintf(dll_path, sizeof(dll_path), "%scuda_attention.dll", module_path);
    g_cuda_attention_dll = LoadLibraryA(dll_path);
    fprintf(stderr, "[CUDA DEBUG] cuda_attention.dll (module): %p\n", (void*)g_cuda_attention_dll);
    
    if (!g_cuda_attention_dll) {
        fprintf(stderr, "[CUDA] Trying PATH fallback for cuda_attention.dll...\n");
        g_cuda_attention_dll = LoadLibraryA("cuda_attention.dll");
        fprintf(stderr, "[CUDA DEBUG] cuda_attention.dll (PATH): %p\n", (void*)g_cuda_attention_dll);
    }

    // --- cuda_kernels.dll ---
    snprintf(dll_path, sizeof(dll_path), "%scuda_kernels.dll", module_path);
    g_cuda_kernels_dll = LoadLibraryA(dll_path);
    fprintf(stderr, "[CUDA DEBUG] cuda_kernels.dll (module): %p\n", (void*)g_cuda_kernels_dll);
    
    if (!g_cuda_kernels_dll) {
        fprintf(stderr, "[CUDA] Trying PATH fallback for cuda_kernels.dll...\n");
        g_cuda_kernels_dll = LoadLibraryA("cuda_kernels.dll");
        fprintf(stderr, "[CUDA DEBUG] cuda_kernels.dll (PATH): %p\n", (void*)g_cuda_kernels_dll);
    }

    // ========================================================================
    // VALIDATION: Strict check - all DLLs must be loaded
    // ========================================================================
    
    if (!g_cuda_norm_dll || !g_cuda_attention_dll || !g_cuda_kernels_dll) {
        fprintf(stderr, "[CUDA] ERROR: Failed to load CUDA DLLs!\n");
        fprintf(stderr, "  cuda_norm.dll: %p\n", (void*)g_cuda_norm_dll);
        fprintf(stderr, "  cuda_attention.dll: %p\n", (void*)g_cuda_attention_dll);
        fprintf(stderr, "  cuda_kernels.dll: %p\n", (void*)g_cuda_kernels_dll);
        raise_runtime_error("CUDA DLLs not loaded - cannot proceed");
    }

    // ========================================================================
    // LOAD FUNCTION POINTERS
    // ========================================================================
    
    // Get function pointers
    if (g_cuda_norm_dll) {
        g_rms_norm_cuda = (rms_norm_fn)GetProcAddress(g_cuda_norm_dll, "rms_norm");
        fprintf(stderr, "[CUDA DEBUG] rms_norm: %p\n", (void*)g_rms_norm_cuda);
    }
    if (g_cuda_attention_dll) {
        g_gqa_attention_cuda = (gqa_attention_fn)GetProcAddress(g_cuda_attention_dll, "gqa_attention");
        fprintf(stderr, "[CUDA DEBUG] gqa_attention: %p\n", (void*)g_gqa_attention_cuda);
    }
    if (g_cuda_kernels_dll) {
        g_swiglu_mlp_cuda = (swiglu_mlp_fn)GetProcAddress(g_cuda_kernels_dll, "swiglu_mlp");
        fprintf(stderr, "[CUDA DEBUG] swiglu_mlp: %p\n", (void*)g_swiglu_mlp_cuda);
    }

    // ========================================================================
    // VALIDATION: All function pointers must be valid
    // ========================================================================
    
    if (!g_rms_norm_cuda || !g_gqa_attention_cuda || !g_swiglu_mlp_cuda) {
        fprintf(stderr, "[CUDA] ERROR: Failed to load CUDA function pointers!\n");
        fprintf(stderr, "  rms_norm: %p\n", (void*)g_rms_norm_cuda);
        fprintf(stderr, "  gqa_attention: %p\n", (void*)g_gqa_attention_cuda);
        fprintf(stderr, "  swiglu_mlp: %p\n", (void*)g_swiglu_mlp_cuda);
        raise_runtime_error("CUDA function pointers not loaded - cannot proceed");
    }

    fprintf(stderr, "[CUDA] DLLs loaded: norm=%p, attention=%p, mlp=%p\n",
            (void*)g_rms_norm_cuda, (void*)g_gqa_attention_cuda, (void*)g_swiglu_mlp_cuda);
    fprintf(stderr, "[CUDA] All CUDA DLLs and functions validated successfully!\n");
}
#endif

// ============================================================================
// UNIFIED GPU-CPU BUFFER (OTIMIZACAO DE PERFORMANCE)
// ============================================================================

#ifdef _WIN32
#include <cuda_runtime.h>
#endif

static float* g_unified_buffer = NULL;
static size_t g_unified_buffer_size = 0;
static cudaStream_t g_transfer_stream;
static cudaStream_t g_compute_stream;
static bool g_streams_initialized = false;

static void init_cuda_streams() {
    if (g_streams_initialized) return;
    
#ifdef _WIN32
    cudaError_t err;
    err = cudaStreamCreate(&g_transfer_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[UnifiedBuffer] Warning: Failed to create transfer stream: %s\n", 
                cudaGetErrorString(err));
    }
    err = cudaStreamCreate(&g_compute_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[UnifiedBuffer] Warning: Failed to create compute stream: %s\n", 
                cudaGetErrorString(err));
    }
    g_streams_initialized = true;
    fprintf(stderr, "[UnifiedBuffer] CUDA streams initialized\n");
#endif
}

static float* get_unified_buffer(size_t required_size) {
#ifdef _WIN32
    if (!g_streams_initialized) init_cuda_streams();
    
    if (g_unified_buffer_size < required_size) {
        if (g_unified_buffer != NULL) {
            cudaFree(g_unified_buffer);
            fprintf(stderr, "[UnifiedBuffer] Freed old buffer (%.1f MB)\n", 
                    g_unified_buffer_size / (1024.0 * 1024.0));
        }
        
        size_t new_size = required_size * 2;
        cudaError_t err = cudaMalloc(&g_unified_buffer, new_size);
        
        if (err != cudaSuccess) {
            fprintf(stderr, "[UnifiedBuffer] Warning: Failed to allocate: %s\n", 
                    cudaGetErrorString(err));
            g_unified_buffer = NULL;
            g_unified_buffer_size = 0;
            return NULL;
        }
        
        g_unified_buffer_size = new_size;
        fprintf(stderr, "[UnifiedBuffer] Allocated %.1f MB unified buffer\n", 
                new_size / (1024.0 * 1024.0));
    }
    
    return g_unified_buffer;
#else
    return NULL;
#endif
}

static void cleanup_unified_buffer() {
#ifdef _WIN32
    if (g_unified_buffer != NULL) {
        cudaFree(g_unified_buffer);
        g_unified_buffer = NULL;
        g_unified_buffer_size = 0;
    }
    
    if (g_streams_initialized) {
        cudaStreamDestroy(g_transfer_stream);
        cudaStreamDestroy(g_compute_stream);
        g_streams_initialized = false;
    }
#endif
}

// ============================================================================
// RUNTIME LOADING STUBS - Forward declarations
// ============================================================================
// These functions are implemented in lazy_model_loader_runtime_stubs.cpp
// They dynamically load dependent DLLs at runtime

#ifdef __cplusplus
extern "C" {
#endif

// RMSNorm with Tensor* - IMPLEMENTAÇÃO
EXPORT void tensor_rmsnorm(Tensor* input, Tensor* weight, Tensor* out, float eps) {
    if (!input || !weight || !out || input->size <= 0) {
        fprintf(stderr, "[tensor_rmsnorm] Invalid input\n");
        return;
    }
    
    // Calcular RMS: sqrt(mean(x^2) + eps)
    double sum_sq = 0.0;
    for (int i = 0; i < input->size; i++) {
        double x = (double)input->data[i];
        sum_sq += x * x;
    }
    double rms = std::sqrt(sum_sq / (double)input->size + (double)eps);
    double inv_rms = 1.0 / rms;
    
    // Normalizar e aplicar peso
    for (int i = 0; i < input->size; i++) {
        float w = (weight && i < weight->size) ? weight->data[i] : 1.0f;
        out->data[i] = (float)((double)input->data[i] * inv_rms * (double)w);
    }
}

// GQA Attention with raw float*
EXPORT void gqa_attention_scores(
    const float* Q, const float* K,
    float* scores,
    int B, int Q_H, int KV_H, int S_q, int S_k, int D,
    int n_rep, float scale
);

EXPORT void gqa_attention_output(
    const float* scores, const float* V,
    float* output,
    int B, int Q_H, int KV_H, int S_q, int S_k, int D,
    int n_rep
);

// SwiGLU MLP with raw float*
EXPORT void qwen3_swiglu_mlp_forward_tensor(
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

// LM Head with raw float*
EXPORT void lm_head_matmul_tensor(
    const float* hidden_ptr,
    const float* weight_ptr,
    float* logits_ptr,
    int B, int S, int H, int V
);

#ifdef __cplusplus
}
#endif

#ifdef _WIN32
#include <windows.h>
#include <fileapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// ============================================================================
// MEMORY GUARDIAN INTEGRATION
// ============================================================================

// Memory Guardian include (conditional - only if available)
#ifdef _WIN32
typedef HMODULE MemoryGuardianHandle;
#else
#include <dlfcn.h>
typedef void* MemoryGuardianHandle;
#endif

static MemoryGuardianHandle g_memory_guardian_lib = NULL;
static int (*g_is_allocation_safe)(uint64_t) = NULL;
static void* (*g_safe_malloc)(uint64_t) = NULL;
static void (*g_safe_free)(void*) = NULL;
static void (*g_print_memory_status)(void) = NULL;

/**
 * Initialize memory guardian (lazy loading).
 * Returns 1 if successful, 0 if library not available.
 */
static int init_memory_guardian() {
    if (g_memory_guardian_lib != NULL) {
        return (g_is_allocation_safe != NULL) ? 1 : 0;
    }

#ifdef _WIN32
    g_memory_guardian_lib = LoadLibraryA("memory_guardian.dll");
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "safe_malloc");
        g_safe_free = (void (*)(void*))GetProcAddress(g_memory_guardian_lib, "safe_free");
        g_print_memory_status = (void (*)(void))GetProcAddress(g_memory_guardian_lib, "print_memory_status");
        fprintf(stderr, "[MEM_DEBUG] memory_guardian loaded: safe_malloc=%p safe_free=%p\n", (void*)g_safe_malloc, (void*)g_safe_free);
    }
#else
    g_memory_guardian_lib = dlopen("./memory_guardian.so", RTLD_NOW);
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))dlsym(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))dlsym(g_memory_guardian_lib, "safe_malloc");
        g_print_memory_status = (void (*)(void))dlsym(g_memory_guardian_lib, "print_memory_status");
    }
#endif

    return (g_is_allocation_safe != NULL) ? 1 : 0;
}

/**
 * Check if allocation is safe using memory guardian.
 * Falls back to allowing allocation if library not available.
 */
static int is_mem_safe(uint64_t bytes) {
    if (init_memory_guardian() && g_is_allocation_safe) {
        return g_is_allocation_safe(bytes);
    }
    return 1;  // Allow if library not available
}

/**
 * Safe malloc wrapper.
 * Returns NULL if allocation would exceed limits.
 * 
 * FIX 2026-03-13: Disabled memory_guardian due to heap corruption (0xC0000374)
 * The memory_guardian.dll causes heap corruption when called from lazy_model_loader.
 * Using standard malloc directly until memory_guardian is fixed.
 */
static void* mem_malloc(uint64_t size) {
    // RE-ENABLED with safe_free pairing
    if (init_memory_guardian() && g_safe_malloc) {
        return g_safe_malloc(size);
    }
    return malloc(size);  // Use standard malloc directly
}

/**
 * Print memory status if available.
 */
static void mem_status() {
    if (init_memory_guardian() && g_print_memory_status) {
        g_print_memory_status();
    }
}

// ============================================================================
// FORWARD DECLARATIONS PARA FUNÇÕES EXISTENTES
// ============================================================================

// RMSNorm (rms_norm.cpp) - DECLARACAO REMOVIDA - agora via runtime stub
// GQA Attention (gqa.cpp) - DECLARACAO REMOVIDA - agora via runtime stub
// SwiGLU MLP (swiglu_mlp.cpp) - DECLARACAO REMOVIDA - agora via runtime stub
// LM Head (lm_head_matmul_tensor.cpp) - DECLARACAO REMOVIDA - agora via runtime stub

// Funções tensor_* existentes (tensor.cpp) - STILL NEEDED
extern "C" EXPORT void tensor_linear(Tensor* input, Tensor* weight, Tensor* bias, Tensor* out);
extern "C" EXPORT void tensor_silu(Tensor* input, Tensor* out);
extern "C" EXPORT void tensor_add(Tensor* a, Tensor* b, Tensor* out);

// ============================================================================
// CONFIGURA??ES DO MODELO QWEN3-VL-2B
// ============================================================================

#define QWEN3_HIDDEN_SIZE 2048
#define QWEN3_INTERMEDIATE_SIZE 5632
#define QWEN3_NUM_HEADS 16
#define QWEN3_KV_HEADS 8
#define QWEN3_HEAD_DIM 128
#define QWEN3_VOCAB_SIZE 151936
#define QWEN3_NUM_LAYERS 24
#define RMS_NORM_EPS 1e-6f

// ============================================================================
// FORWARD DECLARATIONS INTERNAS
// ============================================================================

static bool find_tensor_offset(LazyModelLoader* loader,
                                const std::string& name,
                                size_t& offset,
                                size_t& size);

// Simple tensor_embed implementation (CPU fallback)
static void tensor_embed_cpu(Tensor* weight, Tensor* indices, Tensor* out);

// ============================================================================
// INTERNAL STRUCTURES
// ============================================================================

/**
 * Layer weights structure - holds all weights for a single transformer layer.
 * Weights are loaded from mmap on-demand and freed after layer execution.
 */
struct LayerWeights {
    // Attention weights
    Tensor* q_proj_weight;      // [hidden_size, hidden_size]
    Tensor* k_proj_weight;      // [hidden_size, hidden_size]
    Tensor* v_proj_weight;      // [hidden_size, hidden_size]
    Tensor* o_proj_weight;      // [hidden_size, hidden_size]

    // MLP weights (SwiGLU)
    Tensor* gate_proj_weight;   // [intermediate_size, hidden_size]
    Tensor* up_proj_weight;     // [intermediate_size, hidden_size]
    Tensor* down_proj_weight;   // [hidden_size, intermediate_size]

    // RMSNorm weights
    Tensor* rmsnorm1_weight;    // [hidden_size] - before attention
    Tensor* rmsnorm2_weight;    // [hidden_size] - before MLP

    // Temporary buffers (alocados dinamicamente durante forward)
    float* q_buf;               // Buffer para Q projection
    float* k_buf;               // Buffer para K projection
    float* v_buf;               // Buffer para V projection
    float* attn_scores;         // Buffer para attention scores
    float* attn_out;            // Buffer para attention output
    float* mlp_gate;            // Buffer para gate projection
    float* mlp_up;              // Buffer para up projection
    float* mlp_down;            // Buffer para down projection
};

struct TensorInfo {
    std::string name;
    std::vector<int> shape;
    size_t offset;
    size_t size;
};

struct LazyModelLoader {
    std::string model_path;
    std::string safetensors_path;

    // Memory-mapped file
    void* mapped_data;
    size_t file_size;

#ifdef _WIN32
    HANDLE hFile;
    HANDLE hMapping;
#else
    int fd;
#endif

    // Apenas embedding + 1 camada em RAM
    Tensor* embedding;
    Tensor* current_layer;
    int current_layer_idx;

    // LM Head weight
    Tensor* lm_head_weight;

    // Weights for current layer (loaded on-demand)
    LayerWeights* current_layer_weights;

    // Metadata (pequeno, sempre em RAM)
    std::vector<TensorInfo> tensors;

    // Estat?sticas
    LazyModelStats stats;
};

/* ============================================================================
 * FORWARD PASS HELPER FUNCTIONS
 * ============================================================================ */

/**
 * Load layer weights from mmap'd file.
 * Returns true if all weights loaded successfully.
 */
static bool load_layer_weights(LazyModelLoader* loader, int layer_idx, LayerWeights* weights) {
    if (!loader || !loader->mapped_data || !weights) {
        std::cerr << "[ERRO] Parametros invalidos em load_layer_weights" << std::endl;
        return false;
    }
    
    // Verificar se mapped_data e valido
    if (loader->file_size < 8) {
        std::cerr << "[ERRO] Arquivo muito pequeno: " << loader->file_size << " bytes" << std::endl;
        return false;
    }
    
    std::cout << "[DEBUG] Carregando camada " << layer_idx << "..." << std::endl;

    std::string base = "model.language_model.layers." + std::to_string(layer_idx) + ".";
    size_t offset, size;

    // Initialize all weights to nullptr
    std::memset(weights, 0, sizeof(LayerWeights));

    // Load attention weights
    // Q projection: [hidden_size, hidden_size] = [2048, 2048]
    if (find_tensor_offset(loader, base + "self_attn.q_proj.weight", offset, size)) {
        weights->q_proj_weight = new Tensor();
        weights->q_proj_weight->ndim = 2;
        weights->q_proj_weight->shape = (int*)malloc(2 * sizeof(int));
        weights->q_proj_weight->shape[0] = QWEN3_HIDDEN_SIZE;
        weights->q_proj_weight->shape[1] = QWEN3_HIDDEN_SIZE;
        weights->q_proj_weight->size = QWEN3_HIDDEN_SIZE * QWEN3_HIDDEN_SIZE;
        weights->q_proj_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->q_proj_weight->device_id = -1;
    }

    // K projection
    if (find_tensor_offset(loader, base + "self_attn.k_proj.weight", offset, size)) {
        weights->k_proj_weight = new Tensor();
        weights->k_proj_weight->ndim = 2;
        weights->k_proj_weight->shape = (int*)malloc(2 * sizeof(int));
        weights->k_proj_weight->shape[0] = QWEN3_HIDDEN_SIZE;
        weights->k_proj_weight->shape[1] = QWEN3_HIDDEN_SIZE;
        weights->k_proj_weight->size = QWEN3_HIDDEN_SIZE * QWEN3_HIDDEN_SIZE;
        weights->k_proj_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->k_proj_weight->device_id = -1;
    }

    // V projection
    if (find_tensor_offset(loader, base + "self_attn.v_proj.weight", offset, size)) {
        weights->v_proj_weight = new Tensor();
        weights->v_proj_weight->ndim = 2;
        weights->v_proj_weight->shape = (int*)malloc(2 * sizeof(int));
        weights->v_proj_weight->shape[0] = QWEN3_HIDDEN_SIZE;
        weights->v_proj_weight->shape[1] = QWEN3_HIDDEN_SIZE;
        weights->v_proj_weight->size = QWEN3_HIDDEN_SIZE * QWEN3_HIDDEN_SIZE;
        weights->v_proj_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->v_proj_weight->device_id = -1;
    }

    // O projection
    if (find_tensor_offset(loader, base + "self_attn.o_proj.weight", offset, size)) {
        weights->o_proj_weight = new Tensor();
        weights->o_proj_weight->ndim = 2;
        weights->o_proj_weight->shape = (int*)malloc(2 * sizeof(int));
        weights->o_proj_weight->shape[0] = QWEN3_HIDDEN_SIZE;
        weights->o_proj_weight->shape[1] = QWEN3_HIDDEN_SIZE;
        weights->o_proj_weight->size = QWEN3_HIDDEN_SIZE * QWEN3_HIDDEN_SIZE;
        weights->o_proj_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->o_proj_weight->device_id = -1;
        
        // [LAYER DEBUG] Log o_proj address
        fprintf(stderr, "[LAYER %d DEBUG] o_proj.weight: offset=%I64u, size=%zu, data=%p\n", 
                layer_idx, offset, size, weights->o_proj_weight->data);
        
        // [LAYER DEBUG] Check if inside mmap
        char* data_ptr = (char*)weights->o_proj_weight->data;
        char* mmap_start = (char*)loader->mapped_data;
        char* mmap_end = mmap_start + loader->file_size;
        if (data_ptr >= mmap_start && data_ptr < mmap_end) {
            fprintf(stderr, "[LAYER %d DEBUG] o_proj.weight: DENTRO DO MMAP ✅\n", layer_idx);
        } else {
            fprintf(stderr, "[LAYER %d DEBUG] o_proj.weight: FORA DO MMAP ❌ (start=%p, end=%p)\n", 
                    layer_idx, (void*)mmap_start, (void*)mmap_end);
        }
        
        // [LAYER DEBUG] Check if address is valid (< 16TB)
        uint64_t addr = (uint64_t)weights->o_proj_weight->data;
        if (addr < 0x1000000000000LL) {
            fprintf(stderr, "[LAYER %d DEBUG] o_proj.weight: Endereço OK (< 16TB)\n", layer_idx);
        } else {
            fprintf(stderr, "[LAYER %d DEBUG] o_proj.weight: ENDERECO INVALIDO %p (>= 16TB)!\n", 
                    layer_idx, weights->o_proj_weight->data);
        }
    }

    // MLP weights (SwiGLU)
    // Gate projection: [intermediate_size, hidden_size] = [5632, 2048] for Qwen3-VL-2B
    if (find_tensor_offset(loader, base + "mlp.gate_proj.weight", offset, size)) {
        weights->gate_proj_weight = new Tensor();
        weights->gate_proj_weight->ndim = 2;
        weights->gate_proj_weight->shape = (int*)malloc(2 * sizeof(int));
        weights->gate_proj_weight->shape[0] = QWEN3_INTERMEDIATE_SIZE;
        weights->gate_proj_weight->shape[1] = QWEN3_HIDDEN_SIZE;
        weights->gate_proj_weight->size = QWEN3_INTERMEDIATE_SIZE * QWEN3_HIDDEN_SIZE;
        weights->gate_proj_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->gate_proj_weight->device_id = -1;
    }

    // Up projection
    if (find_tensor_offset(loader, base + "mlp.up_proj.weight", offset, size)) {
        weights->up_proj_weight = new Tensor();
        weights->up_proj_weight->ndim = 2;
        weights->up_proj_weight->shape = (int*)malloc(2 * sizeof(int));
        weights->up_proj_weight->shape[0] = QWEN3_INTERMEDIATE_SIZE;
        weights->up_proj_weight->shape[1] = QWEN3_HIDDEN_SIZE;
        weights->up_proj_weight->size = QWEN3_INTERMEDIATE_SIZE * QWEN3_HIDDEN_SIZE;
        weights->up_proj_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->up_proj_weight->device_id = -1;
    }

    // Down projection
    if (find_tensor_offset(loader, base + "mlp.down_proj.weight", offset, size)) {
        weights->down_proj_weight = new Tensor();
        weights->down_proj_weight->ndim = 2;
        weights->down_proj_weight->shape = (int*)malloc(2 * sizeof(int));
        weights->down_proj_weight->shape[0] = QWEN3_HIDDEN_SIZE;
        weights->down_proj_weight->shape[1] = QWEN3_INTERMEDIATE_SIZE;
        weights->down_proj_weight->size = QWEN3_HIDDEN_SIZE * QWEN3_INTERMEDIATE_SIZE;
        weights->down_proj_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->down_proj_weight->device_id = -1;
    }

    // RMSNorm weights
    // Input RMSNorm (before attention)
    if (find_tensor_offset(loader, base + "input_layernorm.weight", offset, size)) {
        weights->rmsnorm1_weight = new Tensor();
        weights->rmsnorm1_weight->ndim = 1;
        weights->rmsnorm1_weight->shape = (int*)malloc(1 * sizeof(int));
        weights->rmsnorm1_weight->shape[0] = QWEN3_HIDDEN_SIZE;
        weights->rmsnorm1_weight->size = QWEN3_HIDDEN_SIZE;
        weights->rmsnorm1_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->rmsnorm1_weight->device_id = -1;
    }

    // Post-attention RMSNorm
    if (find_tensor_offset(loader, base + "post_attention_layernorm.weight", offset, size)) {
        weights->rmsnorm2_weight = new Tensor();
        weights->rmsnorm2_weight->ndim = 1;
        weights->rmsnorm2_weight->shape = (int*)malloc(1 * sizeof(int));
        weights->rmsnorm2_weight->shape[0] = QWEN3_HIDDEN_SIZE;
        weights->rmsnorm2_weight->size = QWEN3_HIDDEN_SIZE;
        weights->rmsnorm2_weight->data = (float*)((char*)loader->mapped_data + offset);
        weights->rmsnorm2_weight->device_id = -1;
    }

    // Verify essential weights are loaded
    bool success = weights->q_proj_weight && weights->k_proj_weight &&
                   weights->v_proj_weight && weights->o_proj_weight &&
                   weights->gate_proj_weight && weights->up_proj_weight &&
                   weights->down_proj_weight &&
                   weights->rmsnorm1_weight && weights->rmsnorm2_weight;

    if (!success) {
        std::cerr << "[LazyModelLoader] Warning: Some weights for layer "
                  << layer_idx << " not found" << std::endl;
    }

    return success;
}

/**
 * Load LM head weight from mmap'd file.
 */
static bool load_lm_head_weights(LazyModelLoader* loader) {
    if (!loader || !loader->mapped_data) {
        return false;
    }

    size_t offset, size;
    if (find_tensor_offset(loader, "lm_head.weight", offset, size) ||
        find_tensor_offset(loader, "model.language_model.embed_tokens.weight", offset, size)) {
        
        loader->lm_head_weight = new Tensor();
        loader->lm_head_weight->ndim = 2;
        loader->lm_head_weight->shape = (int*)malloc(2 * sizeof(int));
        loader->lm_head_weight->shape[0] = QWEN3_VOCAB_SIZE;
        loader->lm_head_weight->shape[1] = QWEN3_HIDDEN_SIZE;
        loader->lm_head_weight->size = QWEN3_VOCAB_SIZE * QWEN3_HIDDEN_SIZE;
        loader->lm_head_weight->data = (float*)((char*)loader->mapped_data + offset);
        loader->lm_head_weight->device_id = -1;
        
        return true;
    }

    return false;
}

/**
 * Free layer weights after execution.
 */
static void free_layer_weights(LayerWeights* weights) {
    if (!weights) return;

    // Free attention weights (just the Tensor structs, not data - it's mmap'd)
    if (weights->q_proj_weight) { free(weights->q_proj_weight->shape); delete weights->q_proj_weight; }
    if (weights->k_proj_weight) { free(weights->k_proj_weight->shape); delete weights->k_proj_weight; }
    if (weights->v_proj_weight) { free(weights->v_proj_weight->shape); delete weights->v_proj_weight; }
    if (weights->o_proj_weight) { free(weights->o_proj_weight->shape); delete weights->o_proj_weight; }

    // Free MLP weights
    if (weights->gate_proj_weight) { free(weights->gate_proj_weight->shape); delete weights->gate_proj_weight; }
    if (weights->up_proj_weight) { free(weights->up_proj_weight->shape); delete weights->up_proj_weight; }
    if (weights->down_proj_weight) { free(weights->down_proj_weight->shape); delete weights->down_proj_weight; }

    // Free RMSNorm weights
    if (weights->rmsnorm1_weight) { free(weights->rmsnorm1_weight->shape); delete weights->rmsnorm1_weight; }
    if (weights->rmsnorm2_weight) { free(weights->rmsnorm2_weight->shape); delete weights->rmsnorm2_weight; }

    std::memset(weights, 0, sizeof(LayerWeights));
}

/**
 * Create a new tensor with specified shape (CPU allocation).
 * Helper for forward pass intermediate tensors.
 */
static Tensor* create_intermediate_tensor(int* shape, int ndim) {
    Tensor* tensor = new Tensor();
    tensor->ndim = ndim;
    tensor->device_id = -1;  // CPU

    // Allocate and copy shape
    tensor->shape = (int*)malloc(ndim * sizeof(int));
    tensor->size = 1;
    for (int i = 0; i < ndim; i++) {
        tensor->shape[i] = shape[i];
        tensor->size *= shape[i];
    }

    // Allocate data (zero-initialized)
    tensor->data = (float*)malloc(tensor->size * sizeof(float));
    std::memset(tensor->data, 0, tensor->size * sizeof(float));

    return tensor;
}

/**
 * Free intermediate tensor (allocated during forward pass).
 */
static void free_intermediate_tensor(Tensor* t) {
    if (!t) return;

    // Liberar data (alocado com malloc em create_intermediate_tensor)
    if (t->data) {
        free(t->data);
        t->data = nullptr;
    }
    // Liberar shape (alocado com malloc)
    if (t->shape) {
        free(t->shape);
        t->shape = nullptr;
    }

    delete t;
}

/**
 * Tensor addition for residual connections: out = a + b
 */
static void tensor_add_inplace(Tensor* a, Tensor* b, Tensor* out) {
    std::cout << "[tensor_add_inplace] Called" << std::endl;
    
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        std::cerr << "[ERRO] NULL pointer detected!" << std::endl;
        std::cerr << "  a=" << (void*)a << ", b=" << (void*)b << ", out=" << (void*)out << std::endl;
        std::cerr << "  a->data=" << (void*)a->data << ", b->data=" << (void*)b->data << ", out->data=" << (void*)out->data << std::endl;
        return;
    }

    std::cout << "  Input a: size=" << a->size << ", ndim=" << a->ndim << ", data=" << (void*)a->data << std::endl;
    std::cout << "  Input b: size=" << b->size << ", ndim=" << b->ndim << ", data=" << (void*)b->data << std::endl;
    std::cout << "  Output out: size=" << out->size << ", ndim=" << out->ndim << ", data=" << (void*)out->data << std::endl;

    // Verificar compatibilidade
    if (a->ndim != b->ndim || a->ndim != out->ndim) {
        std::cerr << "[ERRO] ndim mismatch! a->ndim=" << a->ndim << ", b->ndim=" << b->ndim << ", out->ndim=" << out->ndim << std::endl;
        return;
    }

    int size = std::min({a->size, b->size, out->size});
    std::cout << "  Min size: " << size << std::endl;

    // Verificar NaN/Inf nos inputs
    bool a_has_nan = false, b_has_nan = false;
    for (int i = 0; i < std::min(10, size); i++) {
        if (std::isnan(a->data[i])) a_has_nan = true;
        if (std::isnan(b->data[i])) b_has_nan = true;
    }
    std::cout << "  NaN check: a=" << (a_has_nan ? "YES" : "NO") << ", b=" << (b_has_nan ? "YES" : "NO") << std::endl;

    std::cout << "  Starting add loop..." << std::endl;
    for (int i = 0; i < size; i++) {
        if (i % 1000 == 0 && i > 0) {
            std::cout << "    Element " << i << "/" << size << std::endl;
        }
        
        float a_val = a->data[i];
        float b_val = b->data[i];
        
        // Verificar valores extremos
        if (std::isnan(a_val) || std::isnan(b_val)) {
            std::cerr << "[ERRO] NaN detected at index " << i << std::endl;
            return;
        }
        if (std::isinf(a_val) || std::isinf(b_val)) {
            std::cerr << "[ERRO] Inf detected at index " << i << std::endl;
            return;
        }
        
        out->data[i] = a_val + b_val;
        
        // Verificar resultado
        if (std::isnan(out->data[i]) || std::isinf(out->data[i])) {
            std::cerr << "[ERRO] NaN/Inf in result at index " << i 
                      << ": " << a_val << " + " << b_val << " = " << out->data[i] << std::endl;
            return;
        }
    }

    std::cout << "  Add loop COMPLETE" << std::endl;
    std::cout << "[tensor_add_inplace] Function complete" << std::endl;
}

/* ============================================================================
 * HELPER FUNCTIONS
 * ============================================================================ */

/**
 * Parse safetensors header (JSON metadata).
 */
static bool parse_safetensors_header(LazyModelLoader* loader) {
    if (!loader->mapped_data || loader->file_size < 8) {
        return false;
    }

    // Ler tamanho do header (primeiros 8 bytes)
    uint64_t header_size;
    std::memcpy(&header_size, loader->mapped_data, sizeof(uint64_t));

    if (header_size > loader->file_size - 8) {
        return false;
    }

    // Header ? JSON com metadata dos tensores
    // Para simplicidade, vamos carregar sob demanda
    // Em produ??o, parse JSON completo aqui

    std::cout << "[LazyModelLoader] Safetensors header size: "
              << header_size << " bytes" << std::endl;

    return true;
}

/**
 * Find tensor offset by name using JSON header parsing.
 * Header format: {"tensor_name": {"data_offsets": [start, end]}, ...}
 */
static bool find_tensor_offset(LazyModelLoader* loader,
                                const std::string& name,
                                size_t& offset,
                                size_t& size) {
    if (!loader || !loader->mapped_data || loader->file_size < 8) {
        std::cerr << "[ERRO] loader invalido" << std::endl;
        return false;
    }
    
    // Ler tamanho do header (primeiros 8 bytes)
    uint64_t header_size;
    std::memcpy(&header_size, loader->mapped_data, sizeof(uint64_t));
    
    if (header_size > loader->file_size - 8) {
        std::cerr << "[ERRO] header_size invalido: " << header_size << std::endl;
        return false;
    }
    
    // Header eh JSON: {"tensor_name": {"data_offsets": [start, end]}, ...}
    const char* header_start = (const char*)loader->mapped_data + 8;
    std::string header(header_start, header_size);
    
    // Buscar nome do tensor no JSON
    std::string pattern = "\"" + name + "\":{";
    size_t pos = header.find(pattern);
    
    if (pos == std::string::npos) {
        // Tentar com espaco apos :
        pattern = "\"" + name + "\": {";
        pos = header.find(pattern);
    }
    
    if (pos == std::string::npos) {
        std::cerr << "[ERRO] Tensor nao encontrado: " << name << std::endl;
        return false;
    }
    
    // Buscar data_offsets dentro deste tensor
    std::string offsets_pattern = "\"data_offsets\":[";
    size_t offsets_pos = header.find(offsets_pattern, pos);
    
    if (offsets_pos == std::string::npos) {
        std::cerr << "[ERRO] data_offsets nao encontrado: " << name << std::endl;
        return false;
    }
    
    // Parse offsets [start, end]
    size_t start_pos = offsets_pos + offsets_pattern.length();
    size_t comma_pos = header.find(',', start_pos);
    size_t end_pos = header.find(']', comma_pos);
    
    if (comma_pos == std::string::npos || end_pos == std::string::npos) {
        std::cerr << "[ERRO] Formato data_offsets invalido: " << name << std::endl;
        return false;
    }
    
    // Extrair numeros
    std::string start_str = header.substr(start_pos, comma_pos - start_pos);
    std::string end_str = header.substr(comma_pos + 1, end_pos - comma_pos - 1);
    
    // Converter para numeros
    try {
        uint64_t start_offset = std::stoull(start_str);
        uint64_t end_offset = std::stoull(end_str);
        
        // Offset real = 8 (header size) + header_size + start_offset
        offset = 8 + header_size + start_offset;
        size = end_offset - start_offset;
        
        std::cout << "[DEBUG] " << name << ": [" << offset << ", " << (offset + size) << "] (" << size << " bytes)" << std::endl;
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[ERRO] Erro ao parsear offsets: " << e.what() << std::endl;
        return false;
    }
}

/* ============================================================================
 * PUBLIC API
 * ============================================================================ */

EXPORT LazyModelLoader* lazy_model_loader_create(const char* model_path) {
    if (!model_path) {
        return nullptr;
    }

    LazyModelLoader* loader = new LazyModelLoader();
    loader->model_path = std::string(model_path);

    // Verificar se j? ? arquivo ou diret?rio
    std::string path_str(model_path);
    if (path_str.find(".safetensors") != std::string::npos) {
        // J? ? arquivo safetensors
        loader->safetensors_path = path_str;
    } else {
        // ? diret?rio, adicionar model.safetensors
        loader->safetensors_path = path_str + "/model.safetensors";
    }
    loader->mapped_data = nullptr;
    loader->file_size = 0;
    loader->embedding = nullptr;
    loader->current_layer = nullptr;
    loader->current_layer_idx = -1;
    loader->lm_head_weight = nullptr;
    loader->current_layer_weights = new LayerWeights();

    // Inicializar estrutura de pesos com zeros
    std::memset(loader->current_layer_weights, 0, sizeof(LayerWeights));

#ifdef _WIN32
    loader->hFile = INVALID_HANDLE_VALUE;
    loader->hMapping = NULL;
#else
    loader->fd = -1;
#endif

    std::cout << "[LazyModelLoader] Created for: " << loader->safetensors_path << std::endl;

    return loader;
}

EXPORT bool lazy_model_loader_open(LazyModelLoader* loader) {
    if (!loader) {
        return false;
    }

    std::cout << "[LazyModelLoader] Opening file..." << std::endl;

#ifdef _WIN32
    // Abrir arquivo
    loader->hFile = CreateFileA(
        loader->safetensors_path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );

    if (loader->hFile == INVALID_HANDLE_VALUE) {
        std::cerr << "[LazyModelLoader] Failed to open file: "
                  << GetLastError() << std::endl;
        return false;
    }

    // Obter tamanho
    LARGE_INTEGER size;
    if (!GetFileSizeEx(loader->hFile, &size)) {
        CloseHandle(loader->hFile);
        return false;
    }
    loader->file_size = size.QuadPart;

    // Criar mapping
    loader->hMapping = CreateFileMappingA(loader->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!loader->hMapping) {
        CloseHandle(loader->hFile);
        return false;
    }

    // Mapear na mem?ria (zero-copy!)
    loader->mapped_data = MapViewOfFile(loader->hMapping, FILE_MAP_READ, 0, 0, 0);
    if (!loader->mapped_data) {
        CloseHandle(loader->hMapping);
        CloseHandle(loader->hFile);
        return false;
    }

#else
    // Linux/Unix implementation
    loader->fd = open(loader->safetensors_path.c_str(), O_RDONLY);
    if (loader->fd < 0) {
        return false;
    }

    // Obter tamanho
    struct stat st;
    fstat(loader->fd, &st);
    loader->file_size = st.st_size;

    // Mapear
    loader->mapped_data = mmap(NULL, loader->file_size, PROT_READ, MAP_PRIVATE, loader->fd, 0);
    if (loader->mapped_data == MAP_FAILED) {
        close(loader->fd);
        return false;
    }
#endif

    std::cout << "[LazyModelLoader] File mapped: " << (loader->file_size / 1e9)
              << "GB (zero-copy)" << std::endl;

    // Parse header
    return parse_safetensors_header(loader);
}

EXPORT bool lazy_model_loader_load_embedding(LazyModelLoader* loader) {
    fprintf(stderr, "[DEBUG] load_embedding called: handle=%p\n", loader);
    
    if (!loader || !loader->mapped_data) {
        fprintf(stderr, "[ERROR] loader or mapped_data is NULL!\n");
        if (!loader) fprintf(stderr, "[ERROR]   loader is NULL\n");
        if (loader && !loader->mapped_data) fprintf(stderr, "[ERROR]   loader->mapped_data is NULL\n");
        return false;
    }

    std::cout << "[LazyModelLoader] Loading embedding only..." << std::endl;

    // Encontrar offset do embedding
    size_t offset, size;
    if (!find_tensor_offset(loader, "model.language_model.embed_tokens.weight", offset, size)) {
        fprintf(stderr, "[ERROR] Failed to find embedding tensor offset!\n");
        return false;
    }

    // Criar tensor wrapper (zero-copy - aponta para mmap)
    loader->embedding = new Tensor();
    // Alocar e inicializar shape array
    loader->embedding->ndim = 2;
    loader->embedding->shape = (int*)malloc(2 * sizeof(int));
    loader->embedding->shape[0] = QWEN3_VOCAB_SIZE;
    loader->embedding->shape[1] = QWEN3_HIDDEN_SIZE;
    loader->embedding->size = QWEN3_VOCAB_SIZE * QWEN3_HIDDEN_SIZE;
    loader->embedding->data = (float*)((char*)loader->mapped_data + offset);
    loader->embedding->device_id = -1;  // CPU (dados s?o do mmap)

    std::cout << "[LazyModelLoader] Embedding loaded: " << QWEN3_VOCAB_SIZE
              << " x " << QWEN3_HIDDEN_SIZE << " (zero-copy)" << std::endl;

    // DEBUG: Log ap?s carregar embedding
    fprintf(stderr, "[DEBUG] After load: embedding=%p, data=%p\n", 
            loader->embedding, loader->embedding->data);
    fprintf(stderr, "[DEBUG]   offset=0x%zx, size=%zu\n", offset, size);
    fprintf(stderr, "[DEBUG]   mapped_data=%p, mapped_data+offset=%p\n",
            loader->mapped_data, (char*)loader->mapped_data + offset);

    loader->stats.embedding_loaded = true;
    loader->stats.peak_ram_mb += (QWEN3_VOCAB_SIZE * QWEN3_HIDDEN_SIZE * 4) / 1e6;

    return true;
}

EXPORT Tensor* lazy_model_loader_forward_embedding(LazyModelLoader* loader, Tensor* input_ids) {
    // DEBUG LOGGING
    fprintf(stderr, "[DEBUG] forward_embedding called\n");
    fprintf(stderr, "[DEBUG]   handle (loader) = %p\n", loader);
    
    if (!loader) {
        fprintf(stderr, "[ERROR] loader is NULL!\n");
        return nullptr;
    }
    
    fprintf(stderr, "[DEBUG]   loader->embedding = %p\n", loader->embedding);
    fprintf(stderr, "[DEBUG]   loader->embedding->data = %p\n", 
            loader->embedding ? loader->embedding->data : nullptr);
    
    if (!loader->embedding) {
        fprintf(stderr, "[ERROR] loader->embedding is NULL!\n");
        return nullptr;
    }
    
    if (!loader->embedding->data) {
        fprintf(stderr, "[ERROR] loader->embedding->data is NULL!\n");
        return nullptr;
    }

    // Additional validation
    if (!input_ids) {
        fprintf(stderr, "[ERROR] input_ids is NULL!\n");
        return nullptr;
    }
    
    fprintf(stderr, "[DEBUG]   input_ids = %p, input_ids->data = %p\n", 
            input_ids, input_ids->data);

    std::cout << "[LazyModelLoader] Forward embedding: "
              << input_ids->shape[0] << " x " << input_ids->shape[1]
              << " -> " << input_ids->shape[0] << " x " << input_ids->shape[1]
              << " x " << QWEN3_HIDDEN_SIZE << std::endl;

    // Criar output tensor
    Tensor* output = new Tensor();
    output->ndim = 3;
    output->shape = (int*)malloc(3 * sizeof(int));
    output->shape[0] = input_ids->shape[0];  // batch
    output->shape[1] = input_ids->shape[1];  // seq_len
    output->shape[2] = QWEN3_HIDDEN_SIZE;
    output->size = input_ids->shape[0] * input_ids->shape[1] * QWEN3_HIDDEN_SIZE;
    output->data = (float*)malloc(output->size * sizeof(float));
    output->device_id = -1;  // CPU

    // Fazer embedding lookup REAL usando tensor_embed_cpu
    tensor_embed_cpu(loader->embedding, input_ids, output);

    return output;
}

/**
 * Simple tensor_embed implementation (CPU fallback)
 */
static void tensor_embed_cpu(Tensor* weight, Tensor* indices, Tensor* out) {
    // DEBUG LOGGING
    fprintf(stderr, "[DEBUG] tensor_embed_cpu called\n");
    fprintf(stderr, "[DEBUG]   weight = %p, weight->data = %p\n", weight, weight ? weight->data : nullptr);
    fprintf(stderr, "[DEBUG]   indices = %p, indices->data = %p\n", indices, indices ? indices->data : nullptr);
    fprintf(stderr, "[DEBUG]   out = %p, out->data = %p\n", out, out ? out->data : nullptr);
    
    if (!weight || !weight->data) {
        fprintf(stderr, "[ERROR] weight or weight->data is NULL!\n");
        return;
    }
    if (!indices || !indices->data) {
        fprintf(stderr, "[ERROR] indices or indices->data is NULL!\n");
        return;
    }
    if (!out || !out->data) {
        fprintf(stderr, "[ERROR] out or out->data is NULL!\n");
        return;
    }

    // weight: [vocab_size, hidden_size]
    // indices: [batch, seq_len]
    // out: [batch, seq_len, hidden_size]

    int vocab_size = weight->shape[0];
    int hidden_size = weight->shape[1];
    int batch = indices->shape[0];
    int seq_len = indices->shape[1];
    
    fprintf(stderr, "[DEBUG]   vocab_size=%d, hidden_size=%d, batch=%d, seq_len=%d\n",
            vocab_size, hidden_size, batch, seq_len);

    fprintf(stderr, "[DEBUG]   Starting embedding lookup loop...\n");
    for (int b = 0; b < batch; b++) {
        for (int s = 0; s < seq_len; s++) {
            int token_id = (int)indices->data[b * seq_len + s];
            if (token_id < 0 || token_id >= vocab_size) {
                fprintf(stderr, "[WARN] Invalid token_id %d at [%d,%d], clamping to 0\n", token_id, b, s);
                token_id = 0;  // Clamp to valid range
            }

            float* token_embedding = weight->data + token_id * hidden_size;
            float* out_embedding = out->data + (b * seq_len + s) * hidden_size;
            
            if (b == 0 && s == 0) {
                fprintf(stderr, "[DEBUG]   First token: token_id=%d, token_embedding=%p, out_embedding=%p\n",
                        token_id, token_embedding, out_embedding);
            }

            memcpy(out_embedding, token_embedding, hidden_size * sizeof(float));
        }
    }
    fprintf(stderr, "[DEBUG]   tensor_embed_cpu COMPLETE\n");
}

EXPORT Tensor* lazy_model_loader_forward_layer(LazyModelLoader* loader,
                                                int layer_idx,
                                                Tensor* input) {
    // LAYER DEBUG - Logging detalhado para debug de crash
    fprintf(stderr, "\n[==================================================]\n");
    fprintf(stderr, "[LAYER %d] INICIANDO FORWARD\n", layer_idx);

    // ✅ VALIDAÇÃO COMPLETA ANTES DE ACESSAR QUALQUER CAMPO
    if (!input) {
        fprintf(stderr, "[LAYER %d] ERROR: input is NULL!\n", layer_idx);
        return nullptr;
    }

    if (!input->shape) {
        fprintf(stderr, "[LAYER %d] ERROR: input->shape is NULL!\n", layer_idx);
        return nullptr;
    }

    if (!input->data) {
        fprintf(stderr, "[LAYER %d] ERROR: input->data is NULL!\n", layer_idx);
        return nullptr;
    }

    // ✅ AGORA SEGURO: acessar campos do input
    fprintf(stderr, "[LAYER %d] Input: batch=%d, seq_len=%d, hidden=%d\n",
            layer_idx, input->shape[0], input->shape[1], QWEN3_HIDDEN_SIZE);
    fprintf(stderr, "[LAYER %d] Input data ptr: %p\n", layer_idx, input->data);
    fprintf(stderr, "[LAYER %d] Input tensor ptr: %p\n", layer_idx, (void*)input);
    fprintf(stderr, "[LAYER %d] Input owns_data: %s\n", layer_idx, input->owns_data ? "true" : "false");

    // ========================================================================
    // CUDA GPU DETECTION AND EXECUTION
    // ========================================================================

    bool use_cuda = false;

#ifdef _WIN32
    // Load CUDA DLLs if not already loaded
    load_cuda_dlls();

    // Check if CUDA is available and we should use GPU
    int device_count = 0;
    cudaError_t cuda_err = cudaGetDeviceCount(&device_count);

    if (cuda_err == cudaSuccess && device_count > 0 && 
        g_rms_norm_cuda && g_gqa_attention_cuda && g_swiglu_mlp_cuda) {
        
        // Check VRAM
        size_t free_mem = 0, total_mem = 0;
        cuda_err = cudaMemGetInfo(&free_mem, &total_mem);
        
        if (cuda_err == cudaSuccess && free_mem > 512 * 1024 * 1024) {
            use_cuda = true;
            fprintf(stderr, "[LAYER %d] Using CUDA GPU: %.0f MB VRAM free\n",
                    layer_idx, free_mem / 1024.0 / 1024.0);
        } else {
            fprintf(stderr, "[LAYER %d] GPU VRAM insufficient: %.0f MB\n",
                    layer_idx, free_mem / 1024.0 / 1024.0);
        }
    } else {
        fprintf(stderr, "[LAYER %d] CUDA not available: err=%d, dlls=%p/%p/%p\n",
                layer_idx, cuda_err,
                (void*)g_rms_norm_cuda, (void*)g_gqa_attention_cuda, (void*)g_swiglu_mlp_cuda);
    }
#endif

    // ====================================================================
    // CUDA EXECUTION - FORCED (NO FALLBACK)
    // ====================================================================
    // CUDA para TODAS as camadas (0-27) se disponivel
    if (use_cuda) {
        fprintf(stderr, "[LAYER %d] Executing on CUDA GPU\n", layer_idx);
        
        // Descarregar camada anterior
        if (loader->current_layer && loader->current_layer_idx >= 0) {
            std::cout << "[LazyModelLoader] Unloading layer " << loader->current_layer_idx << std::endl;
            delete loader->current_layer;
            loader->current_layer = nullptr;
            loader->stats.layers_unloaded++;
        }

        // Carregar pesos da camada atual PARA CUDA
        if (!load_layer_weights(loader, layer_idx, loader->current_layer_weights)) {
            std::cerr << "[LazyModelLoader] Failed to load weights for layer " << layer_idx << std::endl;
            raise_runtime_error("Failed to load layer weights - CUDA execution required");
        }

        LayerWeights* weights = loader->current_layer_weights;

        // VALIDACAO: Verificar ndim >= 3 antes de acessar shape[2]
        if (!input || input->ndim < 3) {
            fprintf(stderr, "[LAYER %d] ERROR: Invalid input ndim=%d (expected >= 3)!\n",
                    layer_idx, input ? input->ndim : -1);
            raise_runtime_error("Invalid input ndim - CUDA execution required");
        }

        // Get input tensor data pointer
        float* hidden_data = input->data;
        int batch = input->shape[0];
        int seq_len = input->shape[1];
        int hidden_size = input->shape[2];  // Seguro apos validacao
        int num_heads = 16;
        int kv_heads = 8;
        int head_dim = hidden_size / num_heads;
        int intermediate_size = 5632;  // Qwen3-VL-2B

        // Allocate temporary buffers on CUDA
        float *d_hidden = nullptr, *d_weight = nullptr;
        size_t hidden_bytes = batch * seq_len * hidden_size * sizeof(float);
        cudaError_t err = cudaMalloc(&d_hidden, hidden_bytes);

        if (err != cudaSuccess) {
            fprintf(stderr, "[LAYER %d] CUDA malloc failed: %s\n",
                    layer_idx, cudaGetErrorString(err));
            raise_runtime_error("CUDA malloc failed - GPU execution required");
        }
        
        // Copy input to GPU
        // NOTE: hidden_data pode já estar em GPU se veio de iteração anterior
        // Vamos verificar e copiar apenas se necessário
        float* d_hidden_actual = d_hidden;
        
        // Verificar se hidden_data é ponteiro de GPU (simplificado: sempre copiar para GPU)
        cudaError_t h2dErr = cudaMemcpy(d_hidden, hidden_data, hidden_bytes, cudaMemcpyDefault);
        if (h2dErr != cudaSuccess) {
            // Tentar HostToDevice como fallback
            h2dErr = cudaMemcpy(d_hidden, hidden_data, hidden_bytes, cudaMemcpyHostToDevice);
        }
        if (h2dErr != cudaSuccess) {
            fprintf(stderr, "[LAYER %d] H2D error: %s\n", layer_idx, cudaGetErrorString(h2dErr));
            cudaFree(d_hidden);
            raise_runtime_error("CUDA H2D transfer failed");
        }
        
        // ====================================================================
        // RMSNorm1 on GPU
        // ====================================================================
        if (g_rms_norm_cuda && weights && weights->rmsnorm1_weight) {
            float* weight1 = weights->rmsnorm1_weight->data;
            fprintf(stderr, "[LAYER %d] RMSNorm1: weight1=%p, d_hidden=%p, hidden_size=%d\n",
                    layer_idx, (void*)weight1, (void*)d_hidden, hidden_size);
            
            err = cudaMalloc(&d_weight, hidden_size * sizeof(float));
            if (err == cudaSuccess) {
                fprintf(stderr, "[LAYER %d] RMSNorm1: d_weight=%p\n", layer_idx, (void*)d_weight);
                
                cudaError_t copyErr = cudaMemcpy(d_weight, weight1, hidden_size * sizeof(float), cudaMemcpyHostToDevice);
                if (copyErr != cudaSuccess) {
                    fprintf(stderr, "[LAYER %d] RMSNorm1 weight H2D error: %s\n", layer_idx, cudaGetErrorString(copyErr));
                    cudaFree(d_weight);
                    d_weight = nullptr;
                } else {
                    // Verificar estado CUDA antes de chamar
                    cudaError_t preErr = cudaGetLastError();
                    fprintf(stderr, "[LAYER %d] RMSNorm1: CUDA pre-call error state: %s\n", layer_idx, 
                            preErr == cudaSuccess ? "OK" : cudaGetErrorString(preErr));
                    
                    // Limpar erro state se houver
                    if (preErr != cudaSuccess) {
                        cudaGetLastError();  // Clear error
                    }
                    
                    fprintf(stderr, "[LAYER %d] RMSNorm1: Calling rms_norm DLL (g_rms_norm_cuda=%p)...\n", layer_idx, (void*)g_rms_norm_cuda);
                    fprintf(stderr, "[LAYER %d] RMSNorm1: Args: output=%p, weight=%p, input=%p, size=%d\n",
                            layer_idx, (void*)d_hidden, (void*)d_weight, (void*)d_hidden, hidden_size);
                    
                    // rms_norm(output, weight, input, size, eps) - in-place: output = input
                    g_rms_norm_cuda(d_hidden, d_weight, d_hidden, hidden_size, 1e-6f);
                    
                    fprintf(stderr, "[LAYER %d] RMSNorm1: Function returned\n", layer_idx);
                }
                
                cudaError_t rmsErr = cudaDeviceSynchronize();
                if (rmsErr != cudaSuccess) {
                    fprintf(stderr, "[LAYER %d] RMSNorm1 kernel error: %s\n", layer_idx, cudaGetErrorString(rmsErr));
                } else {
                    fprintf(stderr, "[LAYER %d] RMSNorm1 kernel OK\n", layer_idx);
                }
                
                // Liberar buffer imediatamente após uso
                cudaError_t freeErr1 = cudaFree(d_weight);
                if (freeErr1 != cudaSuccess) {
                    fprintf(stderr, "[LAYER %d] cudaFree(d_weight) RMSNorm1 error: %s\n", layer_idx, cudaGetErrorString(freeErr1));
                }
                d_weight = nullptr;
                fprintf(stderr, "[LAYER %d] CUDA RMSNorm1 complete (buffer freed)\n", layer_idx);
            }
        }
        
        // ====================================================================
        // GQA Attention on GPU
        // ====================================================================
        if (g_gqa_attention_cuda && weights) {
            float *q_w = weights->q_proj_weight ? weights->q_proj_weight->data : NULL;
            float *k_w = weights->k_proj_weight ? weights->k_proj_weight->data : NULL;
            float *v_w = weights->v_proj_weight ? weights->v_proj_weight->data : NULL;
            float *o_w = weights->o_proj_weight ? weights->o_proj_weight->data : NULL;

            if (q_w && k_w && v_w && o_w) {
                g_gqa_attention_cuda(d_hidden, q_w, k_w, v_w, o_w,
                                    batch, seq_len, hidden_size, num_heads, kv_heads, head_dim);
                cudaError_t gqaErr = cudaDeviceSynchronize();
                if (gqaErr != cudaSuccess) {
                    fprintf(stderr, "[LAYER %d] GQA Attention kernel error: %s\n", layer_idx, cudaGetErrorString(gqaErr));
                }
                fprintf(stderr, "[LAYER %d] CUDA GQA Attention complete\n", layer_idx);
            }
        }
        
        // ====================================================================
        // RMSNorm2 on GPU
        // ====================================================================
        if (g_rms_norm_cuda && weights && weights->rmsnorm2_weight) {
            float* weight2 = weights->rmsnorm2_weight->data;
            err = cudaMalloc(&d_weight, hidden_size * sizeof(float));
            if (err == cudaSuccess) {
                cudaMemcpy(d_weight, weight2, hidden_size * sizeof(float), cudaMemcpyHostToDevice);
                // rms_norm(output, weight, input, size, eps) - in-place: output = input
                g_rms_norm_cuda(d_hidden, d_weight, d_hidden, hidden_size, 1e-6f);
                cudaError_t rmsErr = cudaDeviceSynchronize();
                if (rmsErr != cudaSuccess) {
                    fprintf(stderr, "[LAYER %d] RMSNorm2 kernel error: %s\n", layer_idx, cudaGetErrorString(rmsErr));
                }
                // Liberar buffer imediatamente após uso
                cudaError_t freeErr2 = cudaFree(d_weight);
                if (freeErr2 != cudaSuccess) {
                    fprintf(stderr, "[LAYER %d] cudaFree(d_weight) RMSNorm2 error: %s\n", layer_idx, cudaGetErrorString(freeErr2));
                }
                d_weight = nullptr;
                fprintf(stderr, "[LAYER %d] CUDA RMSNorm2 complete (buffer freed)\n", layer_idx);
            }
        }
        
        // ====================================================================
        // SwiGLU MLP on GPU
        // ====================================================================
        if (g_swiglu_mlp_cuda && weights) {
            float *gate_w = weights->gate_proj_weight ? weights->gate_proj_weight->data : NULL;
            float *up_w = weights->up_proj_weight ? weights->up_proj_weight->data : NULL;
            float *down_w = weights->down_proj_weight ? weights->down_proj_weight->data : NULL;

            if (gate_w && up_w && down_w) {
                g_swiglu_mlp_cuda(d_hidden, gate_w, up_w, down_w,
                                 batch, seq_len, hidden_size, intermediate_size);
                cudaError_t mlpErr = cudaDeviceSynchronize();
                if (mlpErr != cudaSuccess) {
                    fprintf(stderr, "[LAYER %d] SwiGLU MLP kernel error: %s\n", layer_idx, cudaGetErrorString(mlpErr));
                }
                fprintf(stderr, "[LAYER %d] CUDA SwiGLU MLP complete\n", layer_idx);
            }
        }

        // Copy result back to CPU
        cudaError_t d2hErr = cudaMemcpy(hidden_data, d_hidden, hidden_bytes, cudaMemcpyDeviceToHost);
        if (d2hErr != cudaSuccess) {
            fprintf(stderr, "[LAYER %d] D2H transfer error: %s\n", layer_idx, cudaGetErrorString(d2hErr));
        }
        cudaDeviceSynchronize();

        // === FREE CUDA MEMORY - CRITICAL CLEANUP ===
        cudaError_t freeHiddenErr = cudaFree(d_hidden);
        if (freeHiddenErr != cudaSuccess) {
            fprintf(stderr, "[LAYER %d] cudaFree(d_hidden) error: %s\n", layer_idx, cudaGetErrorString(freeHiddenErr));
        }
        d_hidden = nullptr;
        if (d_weight != nullptr) {
            cudaError_t freeWeightErr = cudaFree(d_weight);
            if (freeWeightErr != cudaSuccess) {
                fprintf(stderr, "[LAYER %d] cudaFree(d_weight) cleanup error: %s\n", layer_idx, cudaGetErrorString(freeWeightErr));
            }
            d_weight = nullptr;
        }
        cudaDeviceSynchronize();
        
        // Report VRAM status
        fprintf(stderr, "[LAYER %d] VRAM cleanup complete\n", layer_idx);
        size_t free_mem, total_mem;
        cudaError_t memErr = cudaMemGetInfo(&free_mem, &total_mem);
        if (memErr == cudaSuccess) {
            fprintf(stderr, "[LAYER %d] VRAM free after cleanup: %zu MB (total: %zu MB)\n",
                    layer_idx, free_mem / 1024 / 1024, total_mem / 1024 / 1024);
        } else {
            fprintf(stderr, "[LAYER %d] Failed to get VRAM info: %s\n", layer_idx, cudaGetErrorString(memErr));
        }

        // Descarregar pesos da camada
        free_layer_weights(weights);
        
        fprintf(stderr, "[LAYER %d] CUDA execution complete\n", layer_idx);
        
        // Update stats
        if (loader) loader->stats.layers_executed++;
        
        // LAYER DEBUG - Logging de conclusao
        fprintf(stderr, "[LAYER %d] COMPLETA - Output: %p\n", layer_idx, (void*)input);
        if (input && input->data) {
            // Verificar NaN/Inf no output
            bool out_nan = false, out_inf = false;
            for (int i = 0; i < std::min(100, input->size); i++) {
                if (std::isnan(input->data[i])) out_nan = true;
                if (std::isinf(input->data[i])) out_inf = true;
            }
            fprintf(stderr, "[LAYER %d] Output NaN check: nan=%s, inf=%s\n",
                    layer_idx, out_nan ? "YES" : "NO", out_inf ? "YES" : "NO");
        }
        fprintf(stderr, "[==================================================]\n\n");

        // FIX 2026-03-13: Alocar NOVO tensor para retornar (nao retornar input)
        // O Python espera tensor alocado pelo C++ para liberar corretamente
        fprintf(stderr, "[LAYER %d] CUDA execution complete, allocating output tensor\n", layer_idx);

        // Alocar tensor de saida (mesmo formato que CPU path)
        Tensor* output = new Tensor();
        output->ndim = input->ndim;
        output->shape = (int*)malloc(input->ndim * sizeof(int));
        output->size = input->size;
        output->device_id = -1;
        output->owns_data = true;  // C++ e dono dos dados

        // Copiar shape
        for (int i = 0; i < input->ndim; i++) {
            output->shape[i] = input->shape[i];
        }

        // Alocar dados e copiar (input foi modificado in-place na GPU)
        output->data = (float*)malloc(input->size * sizeof(float));
        memcpy(output->data, input->data, input->size * sizeof(float));

        fprintf(stderr, "[LAYER %d] Returning NEW tensor: %p, data=%p\n", layer_idx, output, output->data);
        return output;
    }

    // CUDA NÃO DISPONÍVEL - ERRO OBRIGATÓRIO (SEM FALLBACK)
    fprintf(stderr, "[LAYER %d] ERROR: CUDA not available - cannot execute layer on CPU\n", layer_idx);
    fprintf(stderr, "[LAYER %d] ERROR: CUDA is REQUIRED for inference - CPU fallback disabled\n", layer_idx);
    raise_runtime_error("CUDA not available - layer execution requires GPU");
    return nullptr;  // Never reached
}

EXPORT Tensor* lazy_model_loader_forward_lm_head(LazyModelLoader* loader, Tensor* hidden) {
    if (!loader || !hidden) {
        return nullptr;
    }

    std::cout << "[LazyModelLoader] Forward LM Head..." << std::endl;

    // Carregar pesos do LM head se ainda n?o carregado
    if (!loader->lm_head_weight) {
        if (!load_lm_head_weights(loader)) {
            std::cerr << "[LazyModelLoader] Failed to load LM head weights" << std::endl;
            return nullptr;
        }
    }

    int batch = hidden->shape[0];
    int seq_len = hidden->shape[1];

    // Criar tensor de logits [batch, seq_len, vocab_size]
    Tensor* logits = new Tensor();
    logits->ndim = 3;
    logits->shape = (int*)malloc(3 * sizeof(int));
    logits->shape[0] = batch;
    logits->shape[1] = seq_len;
    logits->shape[2] = QWEN3_VOCAB_SIZE;
    logits->size = batch * seq_len * QWEN3_VOCAB_SIZE;
    logits->data = (float*)malloc(logits->size * sizeof(float));
    logits->device_id = -1;

    // LM Head: hidden @ lm_head_weight.T usando fun??o existente lm_head_matmul_tensor
    lm_head_matmul_tensor(
        hidden->data,
        loader->lm_head_weight->data,
        logits->data,
        batch, seq_len, QWEN3_HIDDEN_SIZE, QWEN3_VOCAB_SIZE
    );

    std::cout << "[LazyModelLoader] LM Head complete: "
              << batch << " x " << seq_len << " x " << QWEN3_VOCAB_SIZE << std::endl;

    return logits;
}

EXPORT LazyModelStats lazy_model_loader_get_stats(LazyModelLoader* loader) {
    if (!loader) {
        LazyModelStats empty = {0};
        return empty;
    }
    return loader->stats;
}

EXPORT void lazy_model_loader_destroy(LazyModelLoader* loader) {
    if (!loader) {
        return;
    }

    std::cout << "[LazyModelLoader] Destroying..." << std::endl;

    // Unmap
#ifdef _WIN32
    if (loader->mapped_data) {
        UnmapViewOfFile(loader->mapped_data);
    }
    if (loader->hMapping) {
        CloseHandle(loader->hMapping);
    }
    if (loader->hFile != INVALID_HANDLE_VALUE) {
        CloseHandle(loader->hFile);
    }
#else
    if (loader->mapped_data && loader->mapped_data != MAP_FAILED) {
        munmap(loader->mapped_data, loader->file_size);
    }
    if (loader->fd >= 0) {
        close(loader->fd);
    }
#endif

    // Liberar tensores
    if (loader->embedding) {
        delete loader->embedding;
    }
    if (loader->current_layer) {
        delete loader->current_layer;
    }
    if (loader->lm_head_weight) {
        delete loader->lm_head_weight;
    }
    if (loader->current_layer_weights) {
        free_layer_weights(loader->current_layer_weights);
        delete loader->current_layer_weights;
    }

    delete loader;

    std::cout << "[LazyModelLoader] Destroyed" << std::endl;
}

/**
 * Free a Tensor allocated by lazy_model_loader forward functions.
 * Exported for Python interop - usa free_intermediate_tensor interno.
 */
EXPORT void lazy_model_loader_free_tensor(Tensor* t) {
    free_intermediate_tensor(t);
}

// ============================================================================
// WEIGHT ACCESS FUNCTIONS FOR GPU INTEROP
// ============================================================================

/**
 * Obter offset e tamanho de um tensor específico no arquivo mmap
 * 
 * @param loader LazyModelLoader pointer
 * @param layer_idx Índice da layer (0-27)
 * @param weight_name Nome do peso ("q_proj", "k_proj", etc.)
 * @param out_offset Output: offset no arquivo
 * @param out_size Output: tamanho em elementos float
 * @return 0 se sucesso, -1 se erro
 */
EXPORT int lazy_model_loader_get_weight_offset(
    LazyModelLoader* loader,
    int layer_idx,
    const char* weight_name,
    size_t* out_offset,
    size_t* out_size
) {
    if (!loader || !loader->mapped_data || !loader->current_layer_weights) {
        fprintf(stderr, "[ERRO] lazy_model_loader_get_weight_offset: loader inválido\n");
        return -1;
    }
    
    if (layer_idx < 0 || layer_idx >= 28) {
        fprintf(stderr, "[ERRO] lazy_model_loader_get_weight_offset: layer_idx %d inválido\n", layer_idx);
        return -1;
    }
    
    // Carregar pesos da camada se ainda não carregado
    if (!loader->current_layer_weights->q_proj_weight) {
        fprintf(stderr, "[DEBUG] lazy_model_loader_get_weight_offset: Carregando camada %d...\n", layer_idx);
        if (!load_layer_weights(loader, layer_idx, loader->current_layer_weights)) {
            fprintf(stderr, "[ERRO] lazy_model_loader_get_weight_offset: Falha ao carregar camada %d\n", layer_idx);
            return -1;
        }
    }
    
    LayerWeights* layer = loader->current_layer_weights;
    Tensor* weight_tensor = NULL;
    
    // Mapear nome do peso para tensor
    if (strcmp(weight_name, "q_proj") == 0) {
        weight_tensor = layer->q_proj_weight;
    } else if (strcmp(weight_name, "k_proj") == 0) {
        weight_tensor = layer->k_proj_weight;
    } else if (strcmp(weight_name, "v_proj") == 0) {
        weight_tensor = layer->v_proj_weight;
    } else if (strcmp(weight_name, "o_proj") == 0) {
        weight_tensor = layer->o_proj_weight;
    } else if (strcmp(weight_name, "gate_proj") == 0) {
        weight_tensor = layer->gate_proj_weight;
    } else if (strcmp(weight_name, "up_proj") == 0) {
        weight_tensor = layer->up_proj_weight;
    } else if (strcmp(weight_name, "down_proj") == 0) {
        weight_tensor = layer->down_proj_weight;
    } else if (strcmp(weight_name, "input_layernorm") == 0) {
        weight_tensor = layer->rmsnorm1_weight;
    } else if (strcmp(weight_name, "post_attention_layernorm") == 0) {
        weight_tensor = layer->rmsnorm2_weight;
    } else {
        fprintf(stderr, "[ERRO] lazy_model_loader_get_weight_offset: peso '%s' desconhecido\n", weight_name);
        return -1;
    }
    
    if (!weight_tensor || !weight_tensor->data) {
        fprintf(stderr, "[ERRO] lazy_model_loader_get_weight_offset: tensor NULL para '%s'\n", weight_name);
        return -1;
    }
    
    // Calcular offset: data_ptr - mapped_data_base
    ptrdiff_t offset = (char*)weight_tensor->data - (char*)loader->mapped_data;
    
    if (offset < 0 || offset >= (ptrdiff_t)loader->file_size) {
        fprintf(stderr, "[ERRO] lazy_model_loader_get_weight_offset: offset %td fora do arquivo (size=%zu)\n", 
                offset, loader->file_size);
        return -1;
    }
    
    *out_offset = (size_t)offset;
    *out_size = weight_tensor->size;
    
    fprintf(stderr, "[DEBUG] lazy_model_loader_get_weight_offset: layer=%d, weight=%s, offset=%zu, size=%zu\n",
            layer_idx, weight_name, *out_offset, *out_size);
    
    return 0;
}

/**
 * Obter ponteiro direto para dados do peso no mmap
 * 
 * @param loader LazyModelLoader pointer
 * @param layer_idx Índice da layer
 * @param weight_name Nome do peso
 * @return Ponteiro para float* no mmap, ou NULL se erro
 */
EXPORT float* lazy_model_loader_get_weight_data(
    LazyModelLoader* loader,
    int layer_idx,
    const char* weight_name
) {
    size_t offset, size;
    
    if (lazy_model_loader_get_weight_offset(loader, layer_idx, weight_name, &offset, &size) == 0) {
        // Retornar ponteiro direto para o mmap
        float* weight_data = (float*)((char*)loader->mapped_data + offset);
        fprintf(stderr, "[DEBUG] lazy_model_loader_get_weight_data: layer=%d, weight=%s, data_ptr=%p\n",
                layer_idx, weight_name, (void*)weight_data);
        return weight_data;
    }
    
    fprintf(stderr, "[WARN] lazy_model_loader_get_weight_data: NULL para layer=%d, weight=%s\n",
            layer_idx, weight_name);
    return NULL;
}

// ============================================================================
// HETEROGENEOUS PIPELINE WEIGHT ACCESS FUNCTIONS
// ============================================================================

// Variável global para armazenar o loader configurado para o pipeline heterogêneo
static LazyModelLoader* g_heterogeneous_loader = NULL;

/**
 * Obter ponteiro para peso da layer no pipeline heterogêneo
 *
 * @param layer_idx Índice da layer (0-27)
 * @param weight_name Nome do peso ("q_proj", "k_proj", etc.)
 * @return Ponteiro para float* no mmap, ou NULL se erro
 */
EXPORT float* heterogeneous_pipeline_get_weight_data(
    int layer_idx,
    const char* weight_name
) {
    // Verificar se loader foi configurado via heterogeneous_pipeline_set_loader()
    if (!g_heterogeneous_loader) {
        fprintf(stderr, "[ERRO] heterogeneous_pipeline_get_weight_data: loader não inicializado\n");
        fprintf(stderr, "[INFO] Chame heterogeneous_pipeline_set_loader() primeiro\n");
        return NULL;
    }

    // Chamar função do lazy_model_loader
    float* result = lazy_model_loader_get_weight_data(g_heterogeneous_loader, layer_idx, weight_name);

    if (result) {
        fprintf(stderr, "[DEBUG] heterogeneous_pipeline_get_weight_data: layer=%d, weight=%s, data=%p\n",
                layer_idx, weight_name, (void*)result);
    } else {
        fprintf(stderr, "[WARN] heterogeneous_pipeline_get_weight_data: NULL para layer=%d, weight=%s\n",
                layer_idx, weight_name);
    }

    return result;
}

/**
 * Obter offset e tamanho de peso no pipeline heterogêneo
 * 
 * @param layer_idx Índice da layer (0-27)
 * @param weight_name Nome do peso ("q_proj", "k_proj", etc.)
 * @param out_offset Output: offset no arquivo mmap
 * @param out_size Output: tamanho em elementos float
 * @return 0 se sucesso, -1 se erro
 */
EXPORT int heterogeneous_pipeline_get_weight_offset(
    int layer_idx,
    const char* weight_name,
    size_t* out_offset,
    size_t* out_size
) {
    // Usar variável global g_heterogeneous_loader configurada por heterogeneous_pipeline_set_loader()
    if (!g_heterogeneous_loader) {
        fprintf(stderr, "[ERRO] heterogeneous_pipeline_get_weight_offset: loader não inicializado\n");
        return -1;
    }

    int result = lazy_model_loader_get_weight_offset(
        g_heterogeneous_loader, layer_idx, weight_name, out_offset, out_size
    );

    if (result == 0) {
        fprintf(stderr, "[DEBUG] heterogeneous_pipeline_get_weight_offset: layer=%d, weight=%s, offset=%zu, size=%zu\n",
                layer_idx, weight_name, *out_offset, *out_size);
    } else {
        fprintf(stderr, "[WARN] heterogeneous_pipeline_get_weight_offset: FAILED para layer=%d, weight=%s\n",
                layer_idx, weight_name);
    }

    return result;
}

/**
 * Registrar loader no pipeline heterogêneo
 *
 * @param loader Ponteiro para LazyModelLoader
 */
EXPORT void heterogeneous_pipeline_set_loader(void* loader) {
    // Armazenar o loader para uso pelas funções de acesso a pesos
    g_heterogeneous_loader = (LazyModelLoader*)loader;
    fprintf(stderr, "[INFO] heterogeneous_pipeline_set_loader: loader=%p\n", loader);
    fprintf(stderr, "[DEBUG] g_heterogeneous_loader=%p\n", (void*)g_heterogeneous_loader);
}

// Cleanup hook para unified buffer
#ifdef __cplusplus
extern "C" {
#endif

EXPORT void cleanup_lazy_model_loader_resources() {
    cleanup_unified_buffer();
}

#ifdef __cplusplus
}
#endif

