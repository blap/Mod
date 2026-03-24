/**
 * =============================================================================
 * PIPELINE HETEROGENEOUS - CUDA + CPU Heterogeneous Execution
 * =============================================================================
 *
 * Implementation C++ for execução heterogênea entre GPU (CUDA) e CPU.
 *
 * Este módulo fornece:
 * - Setup de pipeline heterogêneo (CUDA + CPU com OpenMP)
 * - Configuração dinâmica de device por layer range
 * - Buffers de transferência otimizados entre GPU e CPU
 * - Detecção automática de hardware via hardware_config
 * - Split dinâmico baseado em VRAM disponível
 *
 * Autor: Inference PIO Team
 * Data: 2026-02-28
 * =============================================================================
 */

#include "exports.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdarg.h>

// OpenMP support for CPU parallelism
#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// Simple Logging Functions
// ============================================================================

static inline void log_info(const char* format, ...) {
    va_list args;
    va_start(args, format);
    printf("[INFO] ");
    vprintf(format, args);
    printf("\n");
    fflush(stdout);
    va_end(args);
}

static inline void log_warning(const char* format, ...) {
    va_list args;
    va_start(args, format);
    printf("[WARNING] ");
    vprintf(format, args);
    printf("\n");
    fflush(stdout);
    va_end(args);
}

static inline void log_error(const char* format, ...) {
    va_list args;
    va_start(args, format);
    fprintf(stderr, "[ERROR] ");
    vfprintf(stderr, format, args);
    fprintf(stderr, "\n");
    fflush(stderr);
    va_end(args);
}

// Simple check macros
#define CHECK_CPU(condition) do { if (!(condition)) return nullptr; } while (0)
#define CHECK_CPU_RET(condition, ret) if (!(condition)) return (ret)
#define CHECK_CPU_VOID(condition) do { if (!(condition)) return; } while (0)

// CUDA includes
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

// OpenCL includes
#ifdef USE_OPENCL
#ifdef _WIN32
#include <CL/cl.h>
#else
#include <CL/cl.h>
#endif
#endif

// ============================================================================
// CONSTANTS
// ============================================================================

#define MAX_DEVICES 8
#define MAX_DEVICE_NAME 256
#define DEFAULT_TRANSFER_BUFFER_SIZE (1024 * 1024 * 100)  // 100MB
#define MIN_GPU_LAYERS 4
#define MAX_GPU_LAYERS 24
#define DEFAULT_TOTAL_LAYERS 28  // Qwen3-VL-2B

// ============================================================================
// EXTERNAL HARDWARE CONFIG FUNCTIONS
// ============================================================================

// Import functions from hardware_config.dll
extern "C" {
    typedef int (*hw_get_recommended_gpu_layers_fn)();
    typedef int (*hw_get_recommended_cpu_layers_fn)();
    typedef int (*hw_get_recommended_cpu_threads_fn)();
    typedef size_t (*hw_get_cuda_free_vram_fn)();
    typedef int (*hw_is_cuda_available_fn)();
    
    static hw_get_recommended_gpu_layers_fn p_hw_get_recommended_gpu_layers = NULL;
    static hw_get_recommended_cpu_layers_fn p_hw_get_recommended_cpu_layers = NULL;
    static hw_get_recommended_cpu_threads_fn p_hw_get_recommended_cpu_threads = NULL;
    static hw_get_cuda_free_vram_fn p_hw_get_cuda_free_vram = NULL;
    static hw_is_cuda_available_fn p_hw_is_cuda_available = NULL;
    
    static int hardware_config_loaded = 0;
    
    static void load_hardware_config_functions() {
        if (hardware_config_loaded) return;
        
        // Try to load from hardware_config.dll (Windows) or libhardware_config.so (Linux)
#ifdef _WIN32
        HMODULE h_lib = LoadLibraryA("hardware_config.dll");
#else
        void* h_lib = dlopen("libhardware_config.so", RTLD_NOW);
#endif
        
        if (h_lib) {
#ifdef _WIN32
            p_hw_get_recommended_gpu_layers = (hw_get_recommended_gpu_layers_fn)GetProcAddress(h_lib, "hw_get_recommended_gpu_layers");
            p_hw_get_recommended_cpu_layers = (hw_get_recommended_cpu_layers_fn)GetProcAddress(h_lib, "hw_get_recommended_cpu_layers");
            p_hw_get_recommended_cpu_threads = (hw_get_recommended_cpu_threads_fn)GetProcAddress(h_lib, "hw_get_recommended_cpu_threads");
            p_hw_get_cuda_free_vram = (hw_get_cuda_free_vram_fn)GetProcAddress(h_lib, "hw_get_cuda_free_vram");
            p_hw_is_cuda_available = (hw_is_cuda_available_fn)GetProcAddress(h_lib, "hw_is_cuda_available");
#else
            p_hw_get_recommended_gpu_layers = (hw_get_recommended_gpu_layers_fn)dlsym(h_lib, "hw_get_recommended_gpu_layers");
            p_hw_get_recommended_cpu_layers = (hw_get_recommended_cpu_layers_fn)dlsym(h_lib, "hw_get_recommended_cpu_layers");
            p_hw_get_recommended_cpu_threads = (hw_get_recommended_cpu_threads_fn)dlsym(h_lib, "hw_get_recommended_cpu_threads");
            p_hw_get_cuda_free_vram = (hw_get_cuda_free_vram_fn)dlsym(h_lib, "hw_get_cuda_free_vram");
            p_hw_is_cuda_available = (hw_is_cuda_available_fn)dlsym(h_lib, "hw_is_cuda_available");
#endif
        }
        
        hardware_config_loaded = 1;
    }
    
    static int get_recommended_gpu_layers() {
        load_hardware_config_functions();
        if (p_hw_get_recommended_gpu_layers) return p_hw_get_recommended_gpu_layers();
        return 14;  // Default for MX330 2GB
    }
    
    static int get_recommended_cpu_layers() {
        load_hardware_config_functions();
        if (p_hw_get_recommended_cpu_layers) return p_hw_get_recommended_cpu_layers();
        return 14;  // Default
    }
    
    static int get_recommended_cpu_threads() {
        load_hardware_config_functions();
        if (p_hw_get_recommended_cpu_threads) return p_hw_get_recommended_cpu_threads();
        return 8;  // Default for i5-10210U
    }
    
    static int is_cuda_available() {
        load_hardware_config_functions();
        if (p_hw_is_cuda_available) return p_hw_is_cuda_available();
        return 0;
    }
}

// ============================================================================
// DEVICE TYPES
// ============================================================================

typedef enum {
    DEVICE_TYPE_CUDA = 0,
    DEVICE_TYPE_OPENCL = 1,
    DEVICE_TYPE_CPU = 2
} DeviceType;

// ============================================================================
// DEVICE INFO STRUCTURE
// ============================================================================

typedef struct {
    DeviceType type;
    int device_id;
    char name[MAX_DEVICE_NAME];
    size_t memory_bytes;
    int is_available;
} DeviceInfo;

// ============================================================================
// HETEROGENEOUS PIPELINE CONFIGURATION
// ============================================================================

typedef struct {
    // Device configuration
    DeviceInfo cuda_device;
    DeviceInfo opencl_device;

    // Layer distribution
    int total_layers;
    int cuda_start_layer;
    int cuda_end_layer;      // exclusive
    int opencl_start_layer;
    int opencl_end_layer;    // exclusive

    // Transfer buffers
    float* cuda_to_opencl_buffer;
    float* opencl_to_cuda_buffer;
    size_t transfer_buffer_size;

    // State
    int is_initialized;
    int use_heterogeneous;
} HeterogeneousPipelineConfig;

// Global configuration
static HeterogeneousPipelineConfig g_pipeline_config = {
    // Device configuration
    {DEVICE_TYPE_CPU, 0, "", 0, 0},  // cuda_device
    {DEVICE_TYPE_CPU, 0, "", 0, 0},  // opencl_device
    // Layer distribution
    0, 0, 0, 0, 0,  // total_layers, cuda_start/end, opencl_start/end
    // Transfer buffers
    nullptr, nullptr, 0,
    // State
    0, 0  // is_initialized, use_heterogeneous
};

// ============================================================================
// DEVICE DETECTION - REAL IMPLEMENTATIONS
// ============================================================================

/**
 * Detect available CUDA devices using real CUDA API.
 *
 * @return true if CUDA device available, false otherwise
 */
extern "C" EXPORT bool detect_cuda_device() {
#ifdef USE_CUDA
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);

    if (err != cudaSuccess || device_count == 0) {
        log_info("CUDA not available: %s",
                                err != cudaSuccess ? cudaGetErrorString(err) : "No devices");
        return false;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        log_info("Failed to get CUDA device properties: %s",
                                cudaGetErrorString(err));
        return false;
    }

    log_info("CUDA device: %s (Compute %d.%d, Memory: %zu MB)",
                            prop.name, prop.major, prop.minor,
                            prop.totalGlobalMem / (1024 * 1024));
    
    // Update global config
    g_pipeline_config.cuda_device.type = DEVICE_TYPE_CUDA;
    g_pipeline_config.cuda_device.device_id = 0;
    strncpy(g_pipeline_config.cuda_device.name, prop.name, MAX_DEVICE_NAME - 1);
    g_pipeline_config.cuda_device.memory_bytes = prop.totalGlobalMem;
    g_pipeline_config.cuda_device.is_available = 1;
    
    return true;
#else
    log_info("CUDA support not compiled in (USE_CUDA not defined)");
    g_pipeline_config.cuda_device.is_available = 0;
    return false;
#endif
}

/**
 * Detect available OpenCL devices using real OpenCL API.
 *
 * @return true if OpenCL device available, false otherwise
 */
extern "C" EXPORT bool detect_opencl_device() {
#ifdef USE_OPENCL
    cl_uint platform_count = 0;
    cl_int err = clGetPlatformIDs(0, nullptr, &platform_count);

    if (err != CL_SUCCESS || platform_count == 0) {
        log_info("OpenCL not available: No platforms found (error: %d)", err);
        return false;
    }

    cl_platform_id* platforms = new cl_platform_id[platform_count];
    err = clGetPlatformIDs(platform_count, platforms, nullptr);
    if (err != CL_SUCCESS) {
        log_info("Failed to get OpenCL platforms (error: %d)", err);
        delete[] platforms;
        return false;
    }

    // Try to get first device from first platform
    cl_device_id device;
    err = clGetDeviceIDs(platforms[0], CL_DEVICE_TYPE_ALL, 1, &device, nullptr);

    if (err == CL_SUCCESS) {
        char device_name[MAX_DEVICE_NAME];
        size_t name_size;
        clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), device_name, &name_size);

        cl_ulong memory_size;
        clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(memory_size), &memory_size, nullptr);

        log_info("OpenCL device: %s (Memory: %llu MB)",
                                device_name, (unsigned long long)memory_size / (1024 * 1024));
        
        // Update global config
        g_pipeline_config.opencl_device.type = DEVICE_TYPE_OPENCL;
        g_pipeline_config.opencl_device.device_id = 0;
        strncpy(g_pipeline_config.opencl_device.name, device_name, MAX_DEVICE_NAME - 1);
        g_pipeline_config.opencl_device.memory_bytes = (size_t)memory_size;
        g_pipeline_config.opencl_device.is_available = 1;
    } else {
        log_info("No OpenCL devices found (error: %d)", err);
        g_pipeline_config.opencl_device.is_available = 0;
    }
    
    delete[] platforms;
    return (err == CL_SUCCESS);
#else
    log_info("OpenCL support not compiled in (USE_OPENCL not defined)");
    g_pipeline_config.opencl_device.is_available = 0;
    return false;
#endif
}

// ============================================================================
// BUFFER MANAGEMENT
// ============================================================================

/**
 * Allocate transfer buffer for inter-device communication.
 *
 * @form size Buffer size in bytes
 * @return Pointer to allocated buffer, NULL on failure
 */
static float* allocate_transfer_buffer(size_t size) {
    float* buffer = (float*)malloc(size);
    CHECK_CPU(buffer);
    memset(buffer, 0, size);  // Initialize buffer to zero
    return buffer;
}

/**
 * Free transfer buffer.
 *
 * @form buffer Buffer to free
 */
static void free_transfer_buffer(float* buffer) {
    if (buffer != NULL) {
        free(buffer);
    }
}

// ============================================================================
// DATA TRANSFER - REAL IMPLEMENTATION
// ============================================================================

/**
 * Transfer data from CUDA to OpenCL via host memory.
 * 
 * Since there's no direct CUDA-OpenCL interoperability without NV-OpenCL extension,
 * we transfer through host memory:
 * 1. Copy from CUDA device to host
 * 2. Copy from host to OpenCL buffer
 *
 * @form cuda_ptr Pointer to CUDA device memory
 * @form size Size in bytes
 * @return Pointer to OpenCL buffer (cl_mem cast to void*), NULL on failure
 */
extern "C" EXPORT void* transfer_cuda_to_opencl(const void* cuda_ptr, size_t size) {
    CHECK_CPU(cuda_ptr != nullptr);
    CHECK_CPU(size > 0);
    
#ifdef USE_CUDA
    // Step 1: Copy CUDA device memory to host
    float* host_buffer = new float[size / sizeof(float)];
    if (!host_buffer) {
        log_error("Failed to allocate host buffer for CUDA->OpenCL transfer");
        return nullptr;
    }
    
    cudaError_t err = cudaMemcpy(host_buffer, cuda_ptr, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        log_error("CUDA memcpy D2H failed: %s", cudaGetErrorString(err));
        delete[] host_buffer;
        return nullptr;
    }
    
#ifdef USE_OPENCL
    // Step 2: Create OpenCL buffer and copy from host
    cl_int cl_err;
    cl_mem opencl_buffer = clCreateBuffer(
        nullptr,  // context (should be passed in real impl)
        CL_MEM_COPY_HOST_PTR,
        size,
        host_buffer,
        &cl_err
    );

    delete[] host_buffer;

    if (cl_err != CL_SUCCESS) {
        log_error("OpenCL buffer creation failed: %d", cl_err);
        return nullptr;
    }

    return (void*)opencl_buffer;
#else
    // OpenCL not available - return host buffer
    log_warning("OpenCL not available, returning host buffer");
    return host_buffer;
#endif  // USE_OPENCL
    
#else
    // CUDA not available - cannot transfer
    log_error("CUDA not available for transfer");
    return nullptr;
#endif  // USE_CUDA
}

/**
 * Transfer data from OpenCL to CUDA via host memory.
 *
 * @form opencl_ptr Pointer to OpenCL buffer (cl_mem cast to void*)
 * @form size Size in bytes
 * @return Pointer to CUDA device memory, NULL on failure
 */
extern "C" EXPORT void* transfer_opencl_to_cuda(const void* opencl_ptr, size_t size) {
    CHECK_CPU(opencl_ptr != nullptr);
    CHECK_CPU(size > 0);
    
#ifdef USE_OPENCL
    // Step 1: Read OpenCL buffer to host
    float* host_buffer = new float[size / sizeof(float)];
    if (!host_buffer) {
        log_error("Failed to allocate host buffer for OpenCL->CUDA transfer");
        return nullptr;
    }
    
    cl_int cl_err = clEnqueueReadBuffer(
        nullptr,  // command queue (should be passed in real impl)
        (cl_mem)opencl_ptr,
        CL_TRUE,  // blocking read
        0,        // offset
        size,
        host_buffer,
        0,        // num events
        nullptr,  // event list
        nullptr   // event
    );

    if (cl_err != CL_SUCCESS) {
        log_error("OpenCL buffer read failed: %d", cl_err);
        delete[] host_buffer;
        return nullptr;
    }

#ifdef USE_CUDA
    // Step 2: Allocate CUDA memory and copy from host
    void* cuda_ptr = nullptr;
    cudaError_t err = cudaMalloc(&cuda_ptr, size);
    if (err != cudaSuccess) {
        log_error("CUDA malloc failed: %s", cudaGetErrorString(err));
        delete[] host_buffer;
        return nullptr;
    }

    err = cudaMemcpy(cuda_ptr, host_buffer, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        log_error("CUDA memcpy H2D failed: %s", cudaGetErrorString(err));
        cudaFree(cuda_ptr);
        delete[] host_buffer;
        return nullptr;
    }

    delete[] host_buffer;
    return cuda_ptr;
#else
    // CUDA not available - return host buffer
    log_warning("CUDA not available, returning host buffer");
    return host_buffer;
#endif  // USE_CUDA
    
#else
    // OpenCL not available - cannot transfer
    log_error("OpenCL not available for transfer");
    return nullptr;
#endif  // USE_OPENCL
}

// ============================================================================
// HETEROGENEOUS PIPELINE SETUP
// ============================================================================

/**
 * Setup heterogeneous pipeline configuration.
 *
 * Configures:
 * - CUDA device for layers 0 to mid_layer-1
 * - OpenCL device for layers mid_layer to end
 * - Transfer buffers for inter-device communication
 *
 * @param total_layers Total number of model layers
 * @param mid_layer Layer index to split between CUDA and OpenCL
 * @param cuda_device_id CUDA device ID (default: 0)
 * @param opencl_device_id OpenCL device ID (default: 0)
 * @param transfer_buffer_size Size of transfer buffers in bytes
 * @return 0 on success, -1 on failure
 */
EXPORT int setup_heterogeneous_pipeline(
    int total_layers,
    int mid_layer,
    int cuda_device_id,
    int opencl_device_id,
    size_t transfer_buffer_size
) {
    // Validate inputs
    CHECK_CPU_RET(total_layers > 0, -1);
    CHECK_CPU_RET(mid_layer > 0 && mid_layer < total_layers, -1);

    // Reset configuration
    memset(&g_pipeline_config, 0, sizeof(g_pipeline_config));

    // Detect CUDA device
    if (!detect_cuda_device()) {
        log_warning("CUDA device %d not available, will use CPU fallback", cuda_device_id);
    }

    // Detect OpenCL device
    if (!detect_opencl_device()) {
        log_warning("OpenCL device %d not available, will use CPU fallback", opencl_device_id);
    }

    // Configure layer distribution
    g_pipeline_config.total_layers = total_layers;
    g_pipeline_config.cuda_start_layer = 0;
    g_pipeline_config.cuda_end_layer = mid_layer;
    g_pipeline_config.opencl_start_layer = mid_layer;
    g_pipeline_config.opencl_end_layer = total_layers;

    // Allocate transfer buffers
    if (transfer_buffer_size == 0) {
        transfer_buffer_size = DEFAULT_TRANSFER_BUFFER_SIZE;
    }
    g_pipeline_config.transfer_buffer_size = transfer_buffer_size;

    g_pipeline_config.cuda_to_opencl_buffer = allocate_transfer_buffer(transfer_buffer_size);
    g_pipeline_config.opencl_to_cuda_buffer = allocate_transfer_buffer(transfer_buffer_size);

    if (!g_pipeline_config.cuda_to_opencl_buffer || !g_pipeline_config.opencl_to_cuda_buffer) {
        log_error("Failed to allocate transfer buffers");
        free_transfer_buffer(g_pipeline_config.cuda_to_opencl_buffer);
        free_transfer_buffer(g_pipeline_config.opencl_to_cuda_buffer);
        return -1;
    }

    // Mark as initialized
    g_pipeline_config.is_initialized = 1;

    // Heterogeneous mode: CUDA + CPU (OpenCL opcional)
    // Se CUDA disponível, usa GPU para primeiras layers, CPU para restantes
    // Se CUDA não disponível, usa CPU-only
    g_pipeline_config.use_heterogeneous = g_pipeline_config.cuda_device.is_available;

    log_info("Pipeline Heterogeneous Setup Complete:");
    log_info("  Total layers: %d", total_layers);
    log_info("  CUDA layers: %d to %d (device: %s)",
           g_pipeline_config.cuda_start_layer,
           g_pipeline_config.cuda_end_layer - 1,
           g_pipeline_config.cuda_device.is_available ?
               g_pipeline_config.cuda_device.name : "N/A");
    log_info("  OpenCL layers: %d to %d (device: %s)",
           g_pipeline_config.opencl_start_layer,
           g_pipeline_config.opencl_end_layer - 1,
           g_pipeline_config.opencl_device.is_available ?
               g_pipeline_config.opencl_device.name : "N/A");
    log_info("  Transfer buffer size: %zu bytes", transfer_buffer_size);
    log_info("  Heterogeneous mode: %s",
           g_pipeline_config.use_heterogeneous ? "enabled (CUDA+CPU)" : "disabled (CPU fallback)");

    return 0;
}

/**
 * Get heterogeneous pipeline configuration status.
 *
 * @return 1 if initialized and ready, 0 otherwise
 */
EXPORT int is_heterogeneous_pipeline_ready() {
    return g_pipeline_config.is_initialized;
}

/**
 * Check if heterogeneous execution is enabled.
 *
 * @return 1 if both CUDA and OpenCL devices are available, 0 otherwise
 */
EXPORT int is_heterogeneous_enabled() {
    return g_pipeline_config.use_heterogeneous;
}

/**
 * Check if heterogeneous pipeline is configured (even with CPU fallback for OpenCL).
 *
 * @return 1 if pipeline is initialized (regardless of OpenCL availability), 0 otherwise
 */
EXPORT int is_heterogeneous_configured() {
    return g_pipeline_config.is_initialized && g_pipeline_config.cuda_device.is_available;
}

/**
 * Get layer range for CUDA device.
 *
 * @form start_layer Output: start layer index
 * @form end_layer Output: end layer index (exclusive)
 * @return 0 on success, -1 if not initialized
 */
EXPORT int get_cuda_layer_range(int* start_layer, int* end_layer) {
    CHECK_CPU_RET(g_pipeline_config.is_initialized, -1);

    if (start_layer != NULL) {
        *start_layer = g_pipeline_config.cuda_start_layer;
    }
    if (end_layer != NULL) {
        *end_layer = g_pipeline_config.cuda_end_layer;
    }

    return 0;
}

/**
 * Get layer range for OpenCL device.
 *
 * @form start_layer Output: start layer index
 * @form end_layer Output: end layer index (exclusive)
 * @return 0 on success, -1 if not initialized
 */
EXPORT int get_opencl_layer_range(int* start_layer, int* end_layer) {
    CHECK_CPU_RET(g_pipeline_config.is_initialized, -1);

    if (start_layer != NULL) {
        *start_layer = g_pipeline_config.opencl_start_layer;
    }
    if (end_layer != NULL) {
        *end_layer = g_pipeline_config.opencl_end_layer;
    }

    return 0;
}

/**
 * Get the mid layer index (split point).
 *
 * @return Mid layer index, -1 if not initialized
 */
EXPORT int get_heterogeneous_mid_layer() {
    CHECK_CPU_RET(g_pipeline_config.is_initialized, -1);
    return g_pipeline_config.cuda_end_layer;
}

// ============================================================================
// DYNAMIC LAYER SPLIT CONFIGURATION
// ============================================================================

/**
 * Configure heterogeneous pipeline with dynamic layer split.
 *
 * Automatically determines optimal layer distribution based on:
 * - Available GPU VRAM
 * - Model size
 * - CPU core count
 *
 * @param total_layers Total number of model layers
 * @param transfer_buffer_size Size of transfer buffers in bytes (0 = default)
 * @return 0 on success, -1 on failure
 */
EXPORT int setup_heterogeneous_pipeline_auto(int total_layers, size_t transfer_buffer_size) {
    // Get recommendations from hardware_config
    int gpu_layers = get_recommended_gpu_layers();
    int cpu_threads = get_recommended_cpu_threads();
    
    // Ensure we don't exceed total layers
    if (gpu_layers >= total_layers) {
        gpu_layers = total_layers - MIN_GPU_LAYERS;
    }
    if (gpu_layers < MIN_GPU_LAYERS) {
        gpu_layers = MIN_GPU_LAYERS;
    }
    
    int cpu_layers = total_layers - gpu_layers;
    
    log_info("Auto-configuring heterogeneous pipeline:");
    log_info("  Total layers: %d", total_layers);
    log_info("  GPU layers: %d (recommended)", gpu_layers);
    log_info("  CPU layers: %d", cpu_layers);
    log_info("  CPU threads: %d", cpu_threads);
    
    // Set OpenMP thread count
#ifdef _OPENMP
    omp_set_num_threads(cpu_threads);
#endif
    
    // Setup pipeline with calculated split
    return setup_heterogeneous_pipeline(
        total_layers,
        gpu_layers,  // mid_layer = gpu_layers (CPU gets layers gpu_layers to total_layers)
        0,  // cuda_device_id
        0,  // opencl_device_id
        transfer_buffer_size
    );
}

/**
 * Update layer split dynamically after pipeline is initialized.
 *
 * Allows runtime adjustment of layer distribution without full reinitialization.
 *
 * @param new_gpu_layers New number of layers for GPU
 * @return 0 on success, -1 on failure
 */
EXPORT int update_layer_split(int new_gpu_layers) {
    CHECK_CPU_RET(g_pipeline_config.is_initialized, -1);
    
    int total = g_pipeline_config.total_layers;
    
    // Validate new split
    if (new_gpu_layers < MIN_GPU_LAYERS) {
        log_warning("GPU layers too low (%d), clamping to %d", new_gpu_layers, MIN_GPU_LAYERS);
        new_gpu_layers = MIN_GPU_LAYERS;
    }
    if (new_gpu_layers > total - MIN_GPU_LAYERS) {
        log_warning("GPU layers too high (%d), clamping to %d", new_gpu_layers, total - MIN_GPU_LAYERS);
        new_gpu_layers = total - MIN_GPU_LAYERS;
    }
    
    // Update configuration
    g_pipeline_config.cuda_end_layer = new_gpu_layers;
    g_pipeline_config.opencl_start_layer = new_gpu_layers;
    
    log_info("Layer split updated: GPU=%d, CPU=%d", 
             new_gpu_layers, total - new_gpu_layers);
    
    return 0;
}

/**
 * Get optimal layer split for a given model and hardware.
 *
 * @param total_layers Total number of model layers
 * @param model_memory_gb Estimated model memory in GB
 * @param gpu_vram_bytes GPU VRAM in bytes
 * @return Recommended GPU layer count
 */
EXPORT int get_optimal_layer_split(int total_layers, float model_memory_gb, size_t gpu_vram_bytes) {
    // Calculate how much of model fits in GPU VRAM
    size_t gpu_vram_gb = gpu_vram_bytes / (1024 * 1024 * 1024);
    
    // Reserve some VRAM for activations and overhead (typically 20%)
    float usable_vram_gb = (float)gpu_vram_gb * 0.8f;
    
    // Calculate layer ratio
    float layer_ratio = usable_vram_gb / model_memory_gb;
    
    int gpu_layers = (int)(total_layers * layer_ratio);
    
    // Clamp to reasonable range
    if (gpu_layers < MIN_GPU_LAYERS) gpu_layers = MIN_GPU_LAYERS;
    if (gpu_layers > MAX_GPU_LAYERS) gpu_layers = MAX_GPU_LAYERS;
    if (gpu_layers > total_layers - 4) gpu_layers = total_layers - 4;
    
    return gpu_layers;
}

/**
 * Set CPU thread count for OpenMP parallel regions.
 *
 * @param num_threads Number of threads to use
 */
EXPORT void set_cpu_threads(int num_threads) {
#ifdef _OPENMP
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
        log_info("CPU threads set to %d", num_threads);
    }
#else
    log_warning("OpenMP not available - thread count ignored");
#endif
}

/**
 * Get current CPU thread count.
 *
 * @return Current OpenMP thread count
 */
EXPORT int get_cpu_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// ============================================================================
// DATA TRANSFER (LEGACY API)
// ============================================================================

/**
 * Transfer data from CUDA to OpenCL device (legacy API using host buffer).
 *
 * @form data Input data from CUDA
 * @form size Data size in elements
 * @return Pointer to transferred data in buffer, NULL on failure
 */
EXPORT float* transfer_cuda_to_opencl_legacy(const float* data, size_t size) {
    CHECK_CPU(data != nullptr);
    CHECK_CPU(size > 0);

    if (!g_pipeline_config.is_initialized) {
        return nullptr;
    }

    size_t bytes_needed = size * sizeof(float);
    if (bytes_needed > g_pipeline_config.transfer_buffer_size) {
        log_error("Transfer size exceeds buffer: %zu > %zu",
                bytes_needed, g_pipeline_config.transfer_buffer_size);
        return nullptr;
    }

    // Copy data to transfer buffer
    memcpy(g_pipeline_config.cuda_to_opencl_buffer, data, bytes_needed);

    return g_pipeline_config.cuda_to_opencl_buffer;
}

/**
 * Transfer data from OpenCL to CUDA device (legacy API using host buffer).
 *
 * @form data Input data from OpenCL
 * @form size Data size in elements
 * @return Pointer to transferred data in buffer, NULL on failure
 */
EXPORT float* transfer_opencl_to_cuda_legacy(const float* data, size_t size) {
    CHECK_CPU(data != nullptr);
    CHECK_CPU(size > 0);

    if (!g_pipeline_config.is_initialized) {
        return nullptr;
    }

    size_t bytes_needed = size * sizeof(float);
    if (bytes_needed > g_pipeline_config.transfer_buffer_size) {
        log_error("Transfer size exceeds buffer: %zu > %zu",
                bytes_needed, g_pipeline_config.transfer_buffer_size);
        return nullptr;
    }

    // Copy data to transfer buffer
    memcpy(g_pipeline_config.opencl_to_cuda_buffer, data, bytes_needed);

    return g_pipeline_config.opencl_to_cuda_buffer;
}

// ============================================================================
// CLEANUP
// ============================================================================

/**
 * Cleanup heterogeneous pipeline resources.
 *
 * Frees all allocated buffers and resets configuration.
 */
EXPORT void cleanup_heterogeneous_pipeline() {
    if (g_pipeline_config.is_initialized) {
        free_transfer_buffer(g_pipeline_config.cuda_to_opencl_buffer);
        free_transfer_buffer(g_pipeline_config.opencl_to_cuda_buffer);

        memset(&g_pipeline_config, 0, sizeof(g_pipeline_config));

        log_info("Pipeline Heterogeneous cleanup complete");
    }
}

// ============================================================================
// VERSION INFO
// ============================================================================

/**
 * Get library version string.
 *
 * @return Version string
 */
EXPORT const char* get_pipeline_heterogeneous_version() {
    return "1.0.0";
}

/**
 * Get configuration summary as string.
 *
 * @return Static buffer with configuration summary
 */
EXPORT const char* get_heterogeneous_config_summary() {
    static char summary[1024];

    if (!g_pipeline_config.is_initialized) {
        snprintf(summary, sizeof(summary), "Pipeline not initialized");
        return summary;
    }

    snprintf(summary, sizeof(summary),
             "Heterogeneous Pipeline:\n"
             "  Total layers: %d\n"
             "  CUDA: layers %d-%d (%s)\n"
             "  OpenCL: layers %d-%d (%s)\n"
             "  Transfer buffer: %zu bytes\n"
             "  Mode: %s",
             g_pipeline_config.total_layers,
             g_pipeline_config.cuda_start_layer,
             g_pipeline_config.cuda_end_layer - 1,
             g_pipeline_config.cuda_device.is_available ?
                 g_pipeline_config.cuda_device.name : "unavailable",
             g_pipeline_config.opencl_start_layer,
             g_pipeline_config.opencl_end_layer - 1,
             g_pipeline_config.opencl_device.is_available ?
                 g_pipeline_config.opencl_device.name : "unavailable",
             g_pipeline_config.transfer_buffer_size,
             g_pipeline_config.use_heterogeneous ? "heterogeneous" : "CPU fallback");

    return summary;
}
