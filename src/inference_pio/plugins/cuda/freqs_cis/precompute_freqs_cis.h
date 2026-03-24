/**
 * @file precompute_freqs_cis.h
 * @brief Header para pre-computacao de freqs_cis para RoPE
 *
 * Implementacao CUDA otimizada para arquitetura sm_61 (Pascal)
 */

#ifndef PRECOMPUTE_FREQS_CIS_H	#define PRECOMPUTE_FREQS_CIS_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
    #ifdef FREQS_CIS_EXPORTS
        #define FREQS_CIS_API __decspecl(dlexport)
    #else
        #define FREQS_CIS_API __decspec(dlimport)
    #endif
#else
    #define FREQS_CIS_API __attribute__(visibility("default"))
#endif

typedef struct {
    float* cos_data;
    float* sin_data;
    int dim;
    int end;
    int half_dim;
    bool is_allocated;
} FreqsCisCache;

FREQS_CIS_API int freqs_cis_precompute(int dim, int end, float theta, float* out_cos, float* out_sin);
FREQS_CIS_API int freqs_cis_precompute_cached(FreqsCisCache* cache, int dim, int end, float theta);
FREQS_CIS_API int freqs_cis_free_cache(FreqsCisCache* cache);
FREQS_CIS_API int freqs_cis_init_cache(FreqsCisCache* cache);
FREQS_CIS_API int freqs_cis_launch_kernel(int dim, int end, float theta, float* out_cos, float* out_sin, void* stream);
FREQS_CIS_API int freqs_cis_validate_params(int dim, int end, float theta);
FREQS_CIS_API size_t freqs_cis_get_memory_size(int dim, int end);
FREQS_CIS_API const char* freqs_cis_get_error_string(int error_code);

#define FREQS_CIS_SUCCESS 0
#define FREQS_CIS_ERROR_INVALID_DIM -1
#define FREQS_CIS_ERROR_INVALID_END -2
#define FREQS_CIS_ERROR_INVALID_THETA -3
#define FREQS_CIS_ERROR_CUDA_MALLOC -4
#define FREQS_CIS_ERROR_CUDA_KERNEL -5
#define FREQS_CIS_ERROR_NULL_PTR -6
#define FREQS_CIS_ERROR_DIM_TOO_LARGE -7

#ifdef __cplusplus
}
#endif

#endif
