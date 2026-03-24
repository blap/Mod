/**
 * OpenMP Kernels Header - Paraleliza??o CPU para Qwen3-VL-2B
 * 
 * Otimiza??o #2: OpenMP Multi-threading
 * 
 * Objetivo: Paralelizar opera??es de tensor atrav?s de m?ltiplos cores
 * 
 * Kernels Implementados:
 * - openmp_matmul: Matrix multiplication paralela
 * - openmp_rmsnorm: RMSNorm paralelizado
 * - openmp_tensor_add: Tensor addition paralela
 * - openmp_silu: SiLU activation paralelizada
 * 
 * Benef?cios:
 * - Speedup de 2-3x em CPUs 4-core
 * - Speedup de 4-6x em CPUs 8-core
 * - Escalabilidade linear com n?mero de cores
 */

#ifndef OPENMP_KERNELS_H
#define OPENMP_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Verificar se OpenMP est? dispon?vel
 * 
 * @return 1 se OpenMP dispon?vel, 0 caso contr?rio
 */
int openmp_is_available(void);

/**
 * #2 OpenMP: Matmul paralelo
 * 
 * Opera??o: C = A @ B
 * onde A: [M, K], B: [K, N], C: [M, N]
 * 
 * @param a Matrix A [M, K]
 * @param b Matrix B [K, N]
 * @param c Matrix C output [M, N]
 * @param M Rows of A and C
 * @param K Columns of A, rows of B
 * @param N Columns of B and C
 */
void openmp_matmul(
    const float* a,
    const float* b,
    float* c,
    size_t M,
    size_t K,
    size_t N
);

/**
 * #2 OpenMP: RMSNorm paralelo
 * 
 * Opera??o: output = (input / RMS) * weight
 * onde RMS = sqrt(mean(input^2)) sobre hidden_size
 * 
 * @param input Input tensor [batch, seq_len, hidden_size]
 * @param weight RMSNorm weight [hidden_size]
 * @param output Output tensor [batch, seq_len, hidden_size]
 * @param batch Batch size
 * @param seq_len Sequence length
 * @param hidden_size Hidden dimension
 * @param epsilon Epsilon for numerical stability
 */
void openmp_rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    size_t batch,
    size_t seq_len,
    size_t hidden_size,
    float epsilon
);

/**
 * #2 OpenMP: Tensor add paralelo
 * 
 * Opera??o: out = a + b
 * 
 * @param a Input tensor A
 * @param b Input tensor B
 * @param out Output tensor
 * @param size Total number of elements
 */
void openmp_tensor_add(
    const float* a,
    const float* b,
    float* out,
    size_t size
);

/**
 * #2 OpenMP: SiLU paralelo
 * 
 * Opera??o: output = silu(input) = input / (1 + exp(-input))
 * 
 * @param input Input tensor
 * @param output Output tensor
 * @param size Total number of elements
 */
void openmp_silu(
    const float* input,
    float* output,
    size_t size
);

#ifdef __cplusplus
}
#endif

#endif // OPENMP_KERNELS_H
