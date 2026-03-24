/* ============================================================================
 * HARDWARE CONFIG - Auto-Detection de Hardware
 * ============================================================================
 *
 * Plugin autocontido para detecção de hardware:
 * - CPU: Cores, threads, nome
 * - CUDA: GPUs NVIDIA, VRAM, compute capability
 * - OpenCL: GPUs Intel/AMD
 * - DirectX: GPUs integradas
 *
 * SEM dependências externas - usa apenas APIs nativas do sistema
 *
 * Autor: Inference PIO Team
 * Data: 2026-02-28
 * ============================================================================
 */

#include "exports.h"

// Prevent C++ name mangling for Python ctypes compatibility
extern "C" {

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#endif

// ============================================================================
// CPU DETECTION
// ============================================================================

#ifdef _WIN32
#include <sysinfoapi.h>
#endif

typedef struct {
    int physical_cores;
    int logical_threads;
    char name[256];
    double base_frequency_ghz;
} CPUInfo;

static CPUInfo g_cpu_info = {0};

/**
 * Detectar CPU informações
 */
EXPORT void detect_cpu() {
#ifdef _WIN32
    SYSTEM_INFO sys_info;
    GetSystemInfo(&sys_info);
    
    g_cpu_info.physical_cores = sys_info.dwNumberOfProcessors;
    g_cpu_info.logical_threads = sys_info.dwNumberOfProcessors;  // Windows não diferencia sem Hyper-Threading
    
    // Nome da CPU via registry (simplificado)
    strcpy_s(g_cpu_info.name, sizeof(g_cpu_info.name), "Intel/AMD CPU");
    
    // Frequência base (estimativa)
    g_cpu_info.base_frequency_ghz = 2.0;  // Valor padrão
#else
    // Linux
    g_cpu_info.physical_cores = sysconf(_SC_NPROCESSORS_ONLN);
    g_cpu_info.logical_threads = sysconf(_SC_NPROCESSORS_ONLN);
    strcpy(g_cpu_info.name, "Linux CPU");
    g_cpu_info.base_frequency_ghz = 2.0;
#endif
    
    printf("[INFO] CPU: %d cores / %d threads\n", 
           g_cpu_info.physical_cores, g_cpu_info.logical_threads);
}

/**
 * Obter número de threads CPU recomendados
 */
EXPORT int get_recommended_cpu_threads() {
    if (g_cpu_info.logical_threads == 0) {
        detect_cpu();
    }
    return g_cpu_info.logical_threads;
}

// ============================================================================
// CUDA DETECTION
// ============================================================================

typedef struct {
    int available;
    int device_count;
    char device_name[256];
    size_t total_memory_mb;
    size_t free_memory_mb;
    int compute_capability_major;
    int compute_capability_minor;
    int multiprocessor_count;
} CUDAInfo;

static CUDAInfo g_cuda_info = {0};

/**
 * Detectar CUDA GPUs
 */
EXPORT void detect_cuda() {
#ifdef _WIN32
    // Search for CUDA in common installation paths
    HMODULE cudart = NULL;
    const char* cuda_versions[] = {
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.9\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.7\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.5\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.3\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.2\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.1\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.0\\bin\\cudart64_12.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.8\\bin\\cudart64_110.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.7\\bin\\cudart64_110.dll",
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.6\\bin\\cudart64_110.dll",
        NULL
    };
    
    for (int i = 0; cuda_versions[i] != NULL; i++) {
        cudart = LoadLibraryA(cuda_versions[i]);
        if (cudart) {
            printf("[INFO] CUDA: Found at %s\n", cuda_versions[i]);
            break;
        }
    }
    
    // Fallback to PATH search
    if (!cudart) {
        cudart = LoadLibraryA("cudart64_12.dll");
    }
    if (!cudart) {
        cudart = LoadLibraryA("cudart64_110.dll");
    }

    if (!cudart) {
        g_cuda_info.available = 0;
        g_cuda_info.device_count = 0;
        printf("[INFO] CUDA: Not available (cudart64_*.dll not found)\n");
        return;
    }
    
    // Obter funções CUDA
    typedef int (*cudaGetDeviceCount_t)(int*);
    typedef int (*cudaGetDeviceProperties_t)(void*, int);
    typedef int (*cudaMemGetInfo_t)(size_t*, size_t*);
    typedef int (*cudaDeviceGetAttribute_t)(int*, int, int);
    
    cudaGetDeviceCount_t cudaGetDeviceCount =
        (cudaGetDeviceCount_t)GetProcAddress(cudart, "cudaGetDeviceCount");
    cudaMemGetInfo_t cudaMemGetInfo =
        (cudaMemGetInfo_t)GetProcAddress(cudart, "cudaMemGetInfo");
    cudaDeviceGetAttribute_t cudaDeviceGetAttribute =
        (cudaDeviceGetAttribute_t)GetProcAddress(cudart, "cudaDeviceGetAttribute");

    if (!cudaGetDeviceCount) {
        FreeLibrary(cudart);
        g_cuda_info.available = 0;
        return;
    }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) == 0 && device_count > 0) {
        g_cuda_info.available = 1;
        g_cuda_info.device_count = device_count;

        // Get device name using cudaDeviceGetAttribute with cudaDevAttrName
        // This avoids needing the full cudaDeviceProp struct
        typedef int (*cudaDeviceGetName_t)(char*, int, int);
        cudaDeviceGetName_t cudaDeviceGetName =
            (cudaDeviceGetName_t)GetProcAddress(cudart, "cudaDeviceGetName");
        
        if (cudaDeviceGetName) {
            char device_name[256] = {0};
            cudaDeviceGetName(device_name, sizeof(device_name), 0);
            strncpy_s(g_cuda_info.device_name, sizeof(g_cuda_info.device_name),
                      device_name, sizeof(g_cuda_info.device_name) - 1);
        } else {
            strncpy_s(g_cuda_info.device_name, sizeof(g_cuda_info.device_name),
                      "CUDA GPU", sizeof(g_cuda_info.device_name) - 1);
        }

        // Memória
        if (cudaMemGetInfo) {
            size_t free_mem, total_mem;
            if (cudaMemGetInfo(&free_mem, &total_mem) == 0) {
                g_cuda_info.total_memory_mb = total_mem / (1024 * 1024);
                g_cuda_info.free_memory_mb = free_mem / (1024 * 1024);
            }
        }

        // Compute capability
        if (cudaDeviceGetAttribute) {
            int major = 0, minor = 0;
            cudaDeviceGetAttribute(&major, 75, 0);  // cudaDevAttrComputeCapabilityMajor
            cudaDeviceGetAttribute(&minor, 76, 0);  // cudaDevAttrComputeCapabilityMinor
            g_cuda_info.compute_capability_major = major;
            g_cuda_info.compute_capability_minor = minor;

            // Multiprocessors
            cudaDeviceGetAttribute(&g_cuda_info.multiprocessor_count, 16, 0);
        }

        printf("[INFO] CUDA: %s (%d MB VRAM, sm_%d.%d)\n",
               g_cuda_info.device_name, g_cuda_info.total_memory_mb,
               g_cuda_info.compute_capability_major,
               g_cuda_info.compute_capability_minor);
    } else {
        g_cuda_info.available = 0;
        g_cuda_info.device_count = 0;
        printf("[INFO] CUDA: No devices found\n");
    }
    
    FreeLibrary(cudart);
#else
    g_cuda_info.available = 0;
    g_cuda_info.device_count = 0;
#endif
}

/**
 * Obter informações CUDA
 */
EXPORT int is_cuda_available() {
    if (g_cuda_info.available == 0 && g_cuda_info.device_count == 0) {
        detect_cuda();
    }
    return g_cuda_info.available;
}

EXPORT int get_cuda_device_count() {
    if (g_cuda_info.device_count == 0) {
        detect_cuda();
    }
    return g_cuda_info.device_count;
}

EXPORT size_t get_cuda_memory_mb() {
    if (g_cuda_info.total_memory_mb == 0) {
        detect_cuda();
    }
    return g_cuda_info.total_memory_mb;
}

EXPORT int get_cuda_compute_capability() {
    if (g_cuda_info.compute_capability_major == 0) {
        detect_cuda();
    }
    return g_cuda_info.compute_capability_major * 10 + g_cuda_info.compute_capability_minor;
}

// ============================================================================
// OPENCL DETECTION (Intel/AMD GPUs)
// ============================================================================

typedef struct {
    int available;
    int platform_count;
    int device_count;
    char device_name[256];
    size_t memory_mb;
} OpenCLInfo;

static OpenCLInfo g_opencl_info = {0};

/**
 * Detectar OpenCL (Intel/AMD GPUs)
 */
EXPORT void detect_opencl() {
#ifdef _WIN32
    // Tentar carregar OpenCL.dll
    HMODULE opencl = LoadLibraryA("OpenCL.dll");
    if (!opencl) {
        g_opencl_info.available = 0;
        printf("[INFO] OpenCL: Not available (OpenCL.dll not found)\n");
        return;
    }
    
    // Simplificado - apenas detecta presença
    g_opencl_info.available = 1;
    g_opencl_info.platform_count = 1;
    g_opencl_info.device_count = 1;
    strcpy_s(g_opencl_info.device_name, sizeof(g_opencl_info.device_name), "Intel/AMD GPU");
    g_opencl_info.memory_mb = 512;  // Memória compartilhada estimada
    
    printf("[INFO] OpenCL: %s (%d MB shared)\n", 
           g_opencl_info.device_name, g_opencl_info.memory_mb);
    
    FreeLibrary(opencl);
#else
    g_opencl_info.available = 0;
#endif
}

/**
 * Obter informações OpenCL
 */
EXPORT int is_opencl_available() {
    if (g_opencl_info.available == 0) {
        detect_opencl();
    }
    return g_opencl_info.available;
}

// ============================================================================
// HARDWARE RECOMMENDATION
// ============================================================================

typedef struct {
    int use_gpu;
    int gpu_layers;
    int cpu_layers;
    int cpu_threads;
    int estimated_tps;
    char config_name[64];
} HardwareRecommendation;

static HardwareRecommendation g_recommendation = {0};

/**
 * Calcular recomendação ótima baseada no hardware
 */
EXPORT void calculate_optimal_config(int total_layers) {
    if (total_layers <= 0) total_layers = 28;  // Default Qwen3-VL-2B
    
    int gpu_layers = 0;
    int cpu_threads = get_recommended_cpu_threads();
    
    // Detectar hardware se necessário
    if (g_cuda_info.available == 0) {
        detect_cuda();
    }
    
    // Calcular camadas GPU baseado na VRAM
    // Qwen3-VL-2B: ~140MB por camada em FP16
    if (g_cuda_info.available && g_cuda_info.total_memory_mb > 1500) {
        // GPU disponível com VRAM suficiente
        size_t usable_vram = g_cuda_info.total_memory_mb - 200;  // Reservar 200MB
        gpu_layers = (int)(usable_vram / 140);
        if (gpu_layers > total_layers) gpu_layers = total_layers;
        
        strcpy_s(g_recommendation.config_name, sizeof(g_recommendation.config_name), 
                 "GPU+CPU Heterogeneous");
        g_recommendation.use_gpu = 1;
        g_recommendation.estimated_tps = 25 + (g_cuda_info.multiprocessor_count * 2);
    } else {
        // Somente CPU
        strcpy_s(g_recommendation.config_name, sizeof(g_recommendation.config_name), 
                 "CPU Only");
        g_recommendation.use_gpu = 0;
        g_recommendation.estimated_tps = cpu_threads * 2;
    }
    
    g_recommendation.gpu_layers = gpu_layers;
    g_recommendation.cpu_layers = total_layers - gpu_layers;
    g_recommendation.cpu_threads = cpu_threads;
    
    printf("[INFO] Config: %s (GPU: %d layers, CPU: %d layers, Threads: %d)\n",
           g_recommendation.config_name,
           g_recommendation.gpu_layers,
           g_recommendation.cpu_layers,
           g_recommendation.cpu_threads);
}

EXPORT int get_recommended_gpu_layers() {
    if (g_recommendation.gpu_layers == 0 && g_recommendation.cpu_layers == 0) {
        calculate_optimal_config(28);
    }
    return g_recommendation.gpu_layers;
}

EXPORT int get_recommended_cpu_layers() {
    if (g_recommendation.cpu_layers == 0) {
        calculate_optimal_config(28);
    }
    return g_recommendation.cpu_layers;
}

EXPORT int get_estimated_tps() {
    if (g_recommendation.estimated_tps == 0) {
        calculate_optimal_config(28);
    }
    return g_recommendation.estimated_tps;
}

// ============================================================================
// INITIALIZATION
// ============================================================================

/**
 * Detectar todo o hardware
 */
EXPORT void detect_all_hardware() {
    printf("========================================\n");
    printf("HARDWARE DETECTION\n");
    printf("========================================\n");

    detect_cpu();
    detect_cuda();
    detect_opencl();
    calculate_optimal_config(28);

    printf("========================================\n");
}

} // extern "C"
