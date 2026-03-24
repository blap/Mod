/**
 * CPU Plugin - Plugin de Otimiza??es CPU para Qwen3-VL-2B
 * 
 * Este plugin gerencia as otimiza??es espec?ficas de CPU:
 * - #2 OpenMP Multi-threading
 * - #3 AVX2 Vectorization
 * 
 * Funcionalidades:
 * - Detectar features de CPU em runtime
 * - Selecionar kernel apropriado (AVX2, OpenMP, ou scalar)
 * - Inicializar e configurar otimiza??es
 * 
 * Uso:
 * - Chamar cpu_plugin_init() no inicio do programa
 * - Usar cpu_dispatch_* functions para selecionar kernel automaticamente
 */

#include "openmp_kernels.h"
#include "avx2_kernels.h"
#include <stdio.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Inicializar CPU plugin
 * 
 * Detecta features de CPU e imprime status das otimiza??es
 */
void cpu_plugin_init(void) {
    printf("[CPU Plugin] Initializing...\n");
    
    // Verificar OpenMP
    if (openmp_is_available()) {
        printf("[CPU Plugin] OpenMP available - using parallel kernels\n");
        
        #ifdef _OPENMP
        int max_threads = omp_get_max_threads();
        printf("[CPU Plugin] Maximum OpenMP threads: %d\n", max_threads);
        #endif
    } else {
        printf("[CPU Plugin] OpenMP NOT available - using scalar kernels\n");
    }
    
    // Verificar AVX2
    if (cpu_has_avx2()) {
        printf("[CPU Plugin] AVX2 detected - using vectorized kernels\n");
    } else {
        printf("[CPU Plugin] AVX2 NOT detected - using scalar kernels\n");
    }
    
    // Verificar FMA
    if (cpu_has_fma()) {
        printf("[CPU Plugin] FMA detected - enabled\n");
    } else {
        printf("[CPU Plugin] FMA NOT detected\n");
    }
    
    printf("[CPU Plugin] Initialization complete\n");
}

/**
 * Dispatcher para Matmul
 * 
 * Seleciona automaticamente o melhor kernel baseado em CPU features
 */
void cpu_dispatch_matmul(
    const float* a,
    const float* b,
    float* c,
    size_t M,
    size_t K,
    size_t N
) {
    if (cpu_has_avx2()) {
        avx2_matmul(a, b, c, M, K, N);
    } else if (openmp_is_available()) {
        openmp_matmul(a, b, c, M, K, N);
    } else {
        // Fallback scalar (implementa??o básica)
        for (size_t i = 0; i < M; i++) {
            for (size_t j = 0; j < N; j++) {
                float sum = 0.0f;
                for (size_t k = 0; k < K; k++) {
                    sum += a[i * K + k] * b[k * N + j];
                }
                c[i * N + j] = sum;
            }
        }
    }
}

/**
 * Dispatcher para RMSNorm
 */
void cpu_dispatch_rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    size_t batch,
    size_t seq_len,
    size_t hidden_size,
    float epsilon
) {
    if (cpu_has_avx2()) {
        avx2_rmsnorm(input, weight, output, batch, seq_len, hidden_size, epsilon);
    } else if (openmp_is_available()) {
        openmp_rmsnorm(input, weight, output, batch, seq_len, hidden_size, epsilon);
    } else {
        // Fallback scalar
        size_t total = batch * seq_len * hidden_size;
        for (size_t i = 0; i < total; i++) {
            float x = input[i];
            float rms = sqrtf(x * x + epsilon);
            output[i] = x / rms * weight[i % hidden_size];
        }
    }
}

/**
 * Dispatcher para SiLU
 */
void cpu_dispatch_silu(
    const float* input,
    float* output,
    size_t size
) {
    if (cpu_has_avx2()) {
        avx2_silu(input, output, size);
    } else if (openmp_is_available()) {
        openmp_silu(input, output, size);
    } else {
        // Fallback scalar
        for (size_t i = 0; i < size; i++) {
            float x = input[i];
            if (x < -20.0f) {
                output[i] = 0.0f;
            } else if (x > 20.0f) {
                output[i] = x;
            } else {
                output[i] = x / (1.0f + expf(-x));
            }
        }
    }
}

/**
 * Dispatcher para Tensor Add
 */
void cpu_dispatch_tensor_add(
    const float* a,
    const float* b,
    float* out,
    size_t size
) {
    if (cpu_has_avx2()) {
        // AVX2 n?o tem kernel espec?fico para add, usar OpenMP ou scalar
        if (openmp_is_available()) {
            openmp_tensor_add(a, b, out, size);
        } else {
            for (size_t i = 0; i < size; i++) {
                out[i] = a[i] + b[i];
            }
        }
    } else if (openmp_is_available()) {
        openmp_tensor_add(a, b, out, size);
    } else {
        // Fallback scalar
        for (size_t i = 0; i < size; i++) {
            out[i] = a[i] + b[i];
        }
    }
}

#ifdef __cplusplus
}
#endif
