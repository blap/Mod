#pragma once
#include <cuda_runtime.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { GPU_ARCH_PASCAL=61, GPU_ARCH_VOLTA=70, GPU_ARCH_TURING=75, GPU_ARCH_AMPERE=80, GPU_ARCH_HOPPER=90, GPU_ARCH_BLACKWELL=100 } GPUArchitectureCode;
typedef enum { PASCAL=0, VOLTA=1, AMPERE=2, HOPPER=3, BLACKWELL=4 } GPUArchitecture;

__host__ inline int get_compute_capability() {
    int device=0, major=0, minor=0;
    cudaError_t err = cudaGetDevice(&device);
    if(err!=cudaSuccess) return GPU_ARCH_PASCAL;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if(err!=cudaSuccess) return GPU_ARCH_PASCAL;
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if(err!=cudaSuccess) return GPU_ARCH_PASCAL;
    return major*10+minor;
}

__host__ inline GPUArchitecture detect_architecture() {
    int cc=get_compute_capability();
    if(cc>=GPU_ARCH_BLACKWELL) return BLACKWELL;
    else if(cc>=GPU_ARCH_HOPPER) return HOPPER;
    else if(cc>=GPU_ARCH_AMPERE) return AMPERE;
    else if(cc>=GPU_ARCH_VOLTA) return VOLTA;
    else return PASCAL;
}

__host__ inline const char* get_architecture_name(GPUArchitecture arch) {
    switch(arch) {
        case PASCAL: return "Pascal (sm_61)";
        case VOLTA: return "Volta (sm_70)";
        case AMPERE: return "Ampere (sm_80+)";
        case HOPPER: return "Hopper (sm_90)";
        case BLACKWELL: return "Blackwell (sm_100)";
        default: return "Unknown";
    }
}

__host__ inline bool is_hopper_or_later_host() { return detect_architecture() >= HOPPER; }
__host__ inline bool supports_fp8_tensor_cores() { return is_hopper_or_later_host(); }
__host__ inline bool supports_tma() { return is_hopper_or_later_host(); }
__host__ inline bool supports_wgmma() { return is_hopper_or_later_host(); }

#ifdef __CUDA_ARCH__
__device__ __forceinline__ bool is_hopper_or_later() { return __CUDA_ARCH__ >= 900; }
__device__ __forceinline__ bool is_blackwell_or_later() { return __CUDA_ARCH__ >= 1000; }
__device__ __forceinline__ bool is_ampere_or_later() { return __CUDA_ARCH__ >= 800; }
__device__ __forceinline__ bool device_supports_fp8() { return __CUDA_ARCH__ >= 900; }
#else
__host__ __forceinline__ bool is_hopper_or_later() { return is_hopper_or_later_host(); }
__host__ __forceinline__ bool is_blackwell_or_later() { return detect_architecture() >= BLACKWELL; }
__host__ __forceinline__ bool is_ampere_or_later() { return detect_architecture() >= AMPERE; }
__host__ __forceinline__ bool device_supports_fp8() { return supports_fp8_tensor_cores(); }
#endif

#ifdef __cplusplus
}
#endif
