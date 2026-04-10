#ifndef CPU_FEATURES_H
#define CPU_FEATURES_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * CPU feature detection using x86 CPUID intrinsic.
 *
 * Detects AVX2, AVX-512F, and FMA support at runtime
 * to enable optimal SIMD dispatch in GEMM operations.
 */

/**
 * Detect AVX2 support (256-bit vector ops).
 * @return 1 if AVX2 is supported, 0 otherwise.
 */
int cpu_has_avx2(void);

/**
 * Detect AVX-512 Foundation support (512-bit vector ops).
 * @return 1 if AVX-512F is supported, 0 otherwise.
 */
int cpu_has_avx512f(void);

/**
 * Detect FMA (Fused Multiply-Add) support.
 * @return 1 if FMA is supported, 0 otherwise.
 */
int cpu_has_fma(void);

/**
 * Detect AVX-512 BF16 native support (Cooper Lake+).
 * @return 1 if AVX-512_BF16 is supported, 0 otherwise.
 */
int cpu_has_avx512_bf16(void);

/**
 * Get a human-readable CPU features string.
 * @return Static string describing detected features.
 */
const char* cpu_features_string(void);

#ifdef __cplusplus
}
#endif

#endif // CPU_FEATURES_H
