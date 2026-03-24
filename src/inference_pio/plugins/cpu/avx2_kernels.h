/**
 * AVX2 Kernels Header - Vetoriza??o CPU para Qwen3-VL-2B
 * 
 * Otimiza??o #3: AVX2 Intrinsics
 * 
 * Objetivo: Vetorizar opera??es usando instru??es AVX2 (256-bit)
 * 
 * Kernels Implementados:
 * - avx2_matmul: Matrix multiplication vetorizada
 * - avx2_rmsnorm: RMSNorm vetorizado
 * - avx2_silu: SiLU activation vetorizada
 * 
 * Benef?cios:
 * - 8 floats por opera??o (256-bit / 32-bit)
 * - Speedup de 2-4x em matmul
 * - FMA (Fused Multiply-Add) para maior precis?o
 * 
 * Requisitos:
 * - CPU com suporte a AVX2 (Intel Haswell+, AMD Excavator+)
 * - Mem?ria alinhada a 32 bytes
 * - Compilador com flag -mavx2 -mfma (GCC) ou /arch:AVX2 (MSVC)
 */

#ifndef AVX2_KERNELS_H
#define AVX2_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Detectar AVX2 em runtime
 * 
 * @return 1 se AVX2 dispon?vel, 0 caso contr?rio
 */
int cpu_has_avx2(void);

/**
 * Detectar FMA em runtime
 * 
 * @return 1 se FMA dispon?vel, 0 caso contr?rio
 */
int cpu_has_fma(void);

/**
 * #3 AVX2: Matmul vetorizado
 * 
 * Opera??o: C = A @ B
 * 
 * Vetoriza??o:
 * - Processa 8 floats por vez (256-bit)
 * - Usa FMA para multiply-add em ?nica instru??o
 * 
 * @param a Matrix A [M, K]
 * @param b Matrix B [K, N]
 * @param c Matrix C output [M, N]
 * @param M Rows of A and C
 * @param K Columns of A, rows of B
 * @param N Columns of B and C
 */
void avx2_matmul(
    const float* a,
    const float* b,
    float* c,
    size_t M,
    size_t K,
    size_t N
);

/**
 * #3 AVX2: RMSNorm vetorizado
 * 
 * Opera??o: output = (input / RMS) * weight
 * 
 * @param input Input tensor [batch, seq_len, hidden_size]
 * @param weight RMSNorm weight [hidden_size]
 * @param output Output tensor [batch, seq_len, hidden_size]
 * @param batch Batch size
 * @param seq_len Sequence length
 * @param hidden_size Hidden dimension
 * @param epsilon Epsilon for numerical stability
 */
void avx2_rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    size_t batch,
    size_t seq_len,
    size_t hidden_size,
    float epsilon
);

/**
 * #3 AVX2: SiLU vetorizado
 * 
 * Opera??o: output = silu(input) = input / (1 + exp(-input))
 * 
 * @param input Input tensor
 * @param output Output tensor
 * @param size Total number of elements
 */
void avx2_silu(
    const float* input,
    float* output,
    size_t size
);

#ifdef __cplusplus
}
#endif

#endif // AVX2_KERNELS_H
