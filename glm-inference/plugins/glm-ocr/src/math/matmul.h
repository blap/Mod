#ifndef MATMUL_H
#define MATMUL_H

#include <stddef.h>
#include "../core/bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Matrix multiplication: C = A @ B (no transpose)
 *
 * A: [M, K], B: [K, N], C: [M, N]
 *
 * This is the main entry point — dispatches to the best available
 * implementation (AVX-512, AVX2, OpenMP parallel, or naive) based on
 * runtime CPU feature detection.
 *
 * @param C Output matrix [M, N], row-major
 * @param A Left matrix [M, K], row-major
 * @param B Right matrix [K, N], row-major
 * @param M Rows of A and C
 * @param N Columns of B and C
 * @param K Columns of A, rows of B
 */
void matmul_nn(bf16* C, const bf16* A, const bf16* B, int M, int N, int K);

/**
 * Matrix multiplication: C = A @ B^T (B transposed)
 *
 * A: [M, K], B: [N, K], C: [M, N]
 *
 * @param C Output matrix [M, N], row-major
 * @param A Left matrix [M, K], row-major
 * @param B Right matrix [N, K], row-major (will be treated as transposed)
 * @param M Rows of A and C
 * @param N Columns of B^T and C
 * @param K Columns of A, columns of B
 */
void matmul_nt(bf16* C, const bf16* A, const bf16* B, int M, int N, int K);

/**
 * Add bias to each row of a matrix: out[i,j] = mat[i,j] + bias[j]
 *
 * @param out Output matrix [rows, cols]
 * @param mat Input matrix [rows, cols]
 * @param bias Bias vector [cols]
 * @param rows Number of rows
 * @param cols Number of columns
 */
void matmul_add_bias(bf16* out, const bf16* mat, const bf16* bias, int rows, int cols);

/* ========================================================================
 * Internal implementations (exposed for benchmarking)
 * ======================================================================== */

/** Naive GEMM (reference) */
void matmul_nn_naive(bf16* C, const bf16* A, const bf16* B, int M, int N, int K);

/** AVX2 optimized GEMM (16 bf16 per iteration via 256-bit registers) */
void matmul_nn_avx2(bf16* C, const bf16* A, const bf16* B, int M, int N, int K);

/** AVX-512 optimized GEMM (32 bf16 per iteration via 512-bit registers) */
void matmul_nn_avx512(bf16* C, const bf16* A, const bf16* B, int M, int N, int K);

/** OpenMP parallelized naive GEMM */
void matmul_nn_omp(bf16* C, const bf16* A, const bf16* B, int M, int N, int K);

#ifdef __cplusplus
}
#endif


/** AVX2 optimized GEMM with B transposed (C = A @ B^T) */
void matmul_nt_avx2(bf16* C, const bf16* A, const bf16* B, int M, int N, int K);

#ifdef __cplusplus
}
#endif

#endif // MATMUL_H
