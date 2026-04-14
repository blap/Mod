#include "matmul.h"
#include "matmul_workspace.h"
#include "cpu_features.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

/* ============================================================================
 * Naive GEMM (reference implementation)
 * ============================================================================ */

void matmul_nn_naive(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(bf16));

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += bf16_to_fp32(A[i * K + k]) * bf16_to_fp32(B[k * N + j]);
            }
            C[i * N + j] = bf16_from_fp32(sum);
        }
    }
}

/* ============================================================================
 * AVX2 Optimized GEMM: C = A @ B
 * ============================================================================ */

void matmul_nn_avx2(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(bf16));

    const int BM = 64, BN = 64, BK = 64;
    int m, m_end, bm, n, n_end, bn, k, k_end, bk;
    int i, j, p, je, len, v;

    for (m = 0; m < M; m += BM) {
        m_end = (m + BM < M) ? m + BM : M;
        bm = m_end - m;

        float* A_t = (float*)malloc((size_t)bm * BK * sizeof(float));
        float* B_t = (float*)malloc((size_t)BK * BN * sizeof(float));
        float* C_t = (float*)malloc((size_t)bm * BN * sizeof(float));
        if (!A_t || !B_t || !C_t) { free(A_t); free(B_t); free(C_t); continue; }

        for (n = 0; n < N; n += BN) {
            n_end = (n + BN < N) ? n + BN : N;
            bn = n_end - n;
            memset(C_t, 0, (size_t)bm * bn * sizeof(float));

            for (k = 0; k < K; k += BK) {
                k_end = (k + BK < K) ? k + BK : K;
                bk = k_end - k;

                for (i = 0; i < bm; i++)
                    for (j = 0; j < bk; j++)
                        A_t[i*bk + j] = bf16_to_fp32(A[(m+i)*K + (k+j)]);
                for (i = 0; i < bk; i++)
                    for (j = 0; j < bn; j++)
                        B_t[i*bn + j] = bf16_to_fp32(B[(k+i)*N + (n+j)]);

                for (i = 0; i < bm; i++) {
                    if (i + 2 < bm) _mm_prefetch((const char*)&A_t[(i+2)*bk], _MM_HINT_T0);
                    for (j = 0; j < bn; j += 8) {
                        je = (j + 8 < bn) ? j + 8 : bn;
                        len = je - j;
                        __m256 acc = _mm256_loadu_ps(&C_t[i*bn + j]);
                        for (p = 0; p < bk; p++) {
                            __m256 a = _mm256_set1_ps(A_t[i*bk + p]);
                            float bv[8] = {0};
                            for (v = 0; v < len; v++) bv[v] = B_t[p*bn + j + v];
                            acc = _mm256_fmadd_ps(a, _mm256_loadu_ps(bv), acc);
                        }
                        _mm256_storeu_ps(&C_t[i*bn + j], acc);
                    }
                }
            }

            for (i = 0; i < bm; i++)
                for (j = 0; j < bn; j++)
                    C[(m+i)*N + (n+j)] = bf16_from_fp32(C_t[i*bn + j]);
        }
        free(A_t); free(B_t); free(C_t);
    }
}

/* ============================================================================
 * AVX-512 Optimized GEMM: C = A @ B
 * ============================================================================ */

void matmul_nn_avx512(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(bf16));

    const int BM = 128, BN = 128, BK = 128;

    for (int m = 0; m < M; m += BM) {
        int me = (m + BM < M) ? m + BM : M;
        for (int n = 0; n < N; n += BN) {
            int ne = (n + BN < N) ? n + BN : N;
            int bm = me - m, bn = ne - n;

            float* block = (float*)malloc((size_t)bm * bn * sizeof(float));
            memset(block, 0, (size_t)bm * bn * sizeof(float));

            for (int k = 0; k < K; k += BK) {
                int ke = (k + BK < K) ? k + BK : K;
                for (int mi = 0; mi < bm; mi++) {
                    for (int ni = 0; ni < bn; ni += 16) {
                        int ne2 = (ni + 16 < bn) ? ni + 16 : bn;
                        int vl = ne2 - ni;
                        __m512 acc = _mm512_setzero_ps();
                        for (int ki = 0; ki < ke - k; ki++) {
                            float af = bf16_to_fp32(A[(m+mi)*K + (k+ki)]);
                            __m512 av = _mm512_set1_ps(af);
                            float bv[16] = {0};
                            for (int v = 0; v < vl; v++) bv[v] = bf16_to_fp32(B[(k+ki)*N + (n+ni+v)]);
                            acc = _mm512_fmadd_ps(av, _mm512_loadu_ps(bv), acc);
                        }
                        float rv[16]; _mm512_storeu_ps(rv, acc);
                        for (int v = 0; v < vl; v++) block[mi*bn + ni + v] += rv[v];
                    }
                }
            }

            for (int mi = 0; mi < bm; mi++)
                for (int ni = 0; ni < bn; ni++)
                    C[(m+mi)*N + (n+ni)] = bf16_from_fp32(block[mi*bn + ni]);

            free(block);
        }
    }
}

/* ============================================================================
 * OpenMP fallback: C = A @ B
 * ============================================================================ */

void matmul_nn_omp(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(bf16));

#ifdef _OPENMP
    int i, j, k;
    #pragma omp parallel for schedule(dynamic, 8) private(i, j, k)
#endif
    for (i = 0; i < M; i++)
        for (j = 0; j < N; j++) {
            float sum = 0.0f;
            for (k = 0; k < K; k++)
                sum += bf16_to_fp32(A[i*K+k]) * bf16_to_fp32(B[k*N+j]);
            C[i*N+j] = bf16_from_fp32(sum);
        }
}

/* ============================================================================
 * Dispatch: C = A @ B
 * ============================================================================ */

void matmul_nn(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    if (M*N*K < 64*64*64) { matmul_nn_naive(C, A, B, M, N, K); return; }
    if (cpu_has_avx512f() && cpu_has_fma()) { matmul_nn_avx512(C, A, B, M, N, K); return; }
    if (cpu_has_avx2() && cpu_has_fma()) { matmul_nn_avx2(C, A, B, M, N, K); return; }
    matmul_nn_omp(C, A, B, M, N, K);
}

/* ============================================================================
 * AVX2 + OpenMP: C = A @ B^T
 * ============================================================================ */

void matmul_nt_avx2(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(bf16));

    const int BM = 64, BN = 64, BK = 64;
    int ii, ie, bm, jj, je, bn, kk, ke, bk;
    int i, j, k, j8, len, v;

    for (ii = 0; ii < M; ii += BM) {
        ie = (ii + BM < M) ? ii + BM : M;
        bm = ie - ii;

        float* Ab = (float*)malloc((size_t)bm * BK * sizeof(float));
        float* Bb = (float*)malloc((size_t)BN * BK * sizeof(float));
        float* Cb = (float*)malloc((size_t)bm * BN * sizeof(float));
        if (!Ab || !Bb || !Cb) { free(Ab); free(Bb); free(Cb); continue; }

        for (jj = 0; jj < N; jj += BN) {
            je = (jj + BN < N) ? jj + BN : N;
            bn = je - jj;
            memset(Cb, 0, (size_t)bm * bn * sizeof(float));

            for (kk = 0; kk < K; kk += BK) {
                ke = (kk + BK < K) ? kk + BK : K;
                bk = ke - kk;

                for (i = 0; i < bm; i++)
                    for (k = 0; k < bk; k++)
                        Ab[i*bk + k] = bf16_to_fp32(A[(ii+i)*K + (kk+k)]);
                for (j = 0; j < bn; j++)
                    for (k = 0; k < bk; k++)
                        Bb[j*bk + k] = bf16_to_fp32(B[(jj+j)*K + (kk+k)]);

                for (i = 0; i < bm; i++) {
                    if (i + 2 < bm) _mm_prefetch((const char*)&Ab[(i+2)*bk], _MM_HINT_T0);
                    for (j = 0; j < bn; j += 8) {
                        j8 = (j + 8 < bn) ? j + 8 : bn;
                        len = j8 - j;
                        __m256 acc = _mm256_loadu_ps(&Cb[i*bn + j]);
                        for (k = 0; k < bk; k++) {
                            __m256 a = _mm256_set1_ps(Ab[i*bk + k]);
                            float bv[8] = {0};
                            for (v = 0; v < len; v++) bv[v] = Bb[(j+v)*bk + k];
                            acc = _mm256_fmadd_ps(a, _mm256_loadu_ps(bv), acc);
                        }
                        _mm256_storeu_ps(&Cb[i*bn + j], acc);
                    }
                }
            }

            for (i = 0; i < bm; i++)
                for (j = 0; j < bn; j++)
                    C[(ii+i)*N + (jj+j)] = bf16_from_fp32(Cb[i*bn + j]);
        }
        free(Ab); free(Bb); free(Cb);
    }
}

/* ============================================================================
 * AVX-512: C = A @ B^T (16-wide FMA)
 * ============================================================================ */

void matmul_nt_avx512(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(bf16));

    const int BM = 128, BN = 128, BK = 128;

    for (int ii = 0; ii < M; ii += BM) {
        int ie = (ii + BM < M) ? ii + BM : M;
        int bm = ie - ii;
        for (int jj = 0; jj < N; jj += BN) {
            int je = (jj + BN < N) ? jj + BN : N;
            int bn = je - jj;
            float* Cb = (float*)calloc((size_t)bm * bn, sizeof(float));

            for (int kk = 0; kk < K; kk += BK) {
                int ke = (kk + BK < K) ? kk + BK : K;
                int bk = ke - kk;
                for (int i = 0; i < bm; i++) {
                    for (int j = 0; j < bn; j += 16) {
                        int j16 = (j + 16 < bn) ? j + 16 : bn;
                        int vl = j16 - j;
                        __m512 acc = _mm512_loadu_ps(&Cb[i*bn + j]);
                        for (int k = 0; k < bk; k++) {
                            float af = bf16_to_fp32(A[(ii+i)*K + (kk+k)]);
                            __m512 av = _mm512_set1_ps(af);
                            float bv[16] = {0};
                            for (int v = 0; v < vl; v++) bv[v] = bf16_to_fp32(B[(jj+j+v)*K + (kk+k)]);
                            acc = _mm512_fmadd_ps(av, _mm512_loadu_ps(bv), acc);
                        }
                        _mm512_storeu_ps(&Cb[i*bn + j], acc);
                    }
                }
            }
            for (int i = 0; i < bm; i++)
                for (int j = 0; j < bn; j++)
                    C[(ii+i)*N + (jj+j)] = bf16_from_fp32(Cb[i*bn + j]);
            free(Cb);
        }
    }
}

/* ============================================================================
 * OpenMP fallback: C = A @ B^T
 * ============================================================================ */

void matmul_nt_omp(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    int i, j, k;
#ifdef _OPENMP
    #pragma omp parallel for private(i, j, k) schedule(dynamic, 8)
#endif
    for (i = 0; i < M; i++)
        for (j = 0; j < N; j++) {
            float sum = 0.0f;
            for (k = 0; k < K; k++)
                sum += bf16_to_fp32(A[i*K+k]) * bf16_to_fp32(B[j*K+k]);
            C[i*N+j] = bf16_from_fp32(sum);
        }
}

/* ============================================================================
 * Dispatch: C = A @ B^T (DRY: same pattern as matmul_nn dispatcher)
 * ============================================================================ */

void matmul_nt(bf16* C, const bf16* A, const bf16* B, int M, int N, int K) {
    /* For small matrices, naive is faster due to lower overhead */
    if (M*N*K < 64*64*64) {
        memset(C, 0, (size_t)M * N * sizeof(bf16));
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++)
                    sum += bf16_to_fp32(A[i*K+k]) * bf16_to_fp32(B[j*K+k]);
                C[i*N+j] = bf16_from_fp32(sum);
            }
        return;
    }

    /* Dispatch based on CPU capabilities (DRY: same pattern as matmul_nn) */
    if (cpu_has_avx512f() && cpu_has_fma()) { matmul_nt_avx512(C, A, B, M, N, K); return; }
    if (cpu_has_avx2() && cpu_has_fma()) { matmul_nt_avx2(C, A, B, M, N, K); return; }
    matmul_nt_omp(C, A, B, M, N, K);
}

/* ============================================================================
 * Add bias vector to each row
 * ============================================================================ */

void matmul_add_bias(bf16* out, const bf16* mat, const bf16* bias, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            out[i*cols + j] = bf16_add(mat[i*cols + j], bias[j]);
}

/* ============================================================================
 * Workspace-optimized GEMM: C = A @ B^T (eliminates malloc per call)
 * ============================================================================ */

void matmul_nt_with_workspace(bf16* C, const bf16* A, const bf16* B, int M, int N, int K, MatmulWorkspace* ws) {
    if (!ws) { matmul_nt(C, A, B, M, N, K); return; }
    
    memset(C, 0, (size_t)M * N * sizeof(bf16));
    
    // Use pre-allocated workspace (NO malloc here!)
    const int BM = 64, BN = 64, BK = 64;
    int ii, ie, bm, jj, je, bn, kk, ke, bk;
    int i, j, k, j8, len, v;
    float* Ab = ws->A_block;
    float* Bb = ws->B_block;
    float* Cb = ws->C_block;

    #ifdef _OPENMP
    #pragma omp parallel for private(jj, je, bn, kk, ke, bk, i, j, k, j8, len, v) schedule(dynamic, 2)
    #endif
    for (ii = 0; ii < M; ii += BM) {
        ie = (ii + BM < M) ? ii + BM : M;
        bm = ie - ii;

        for (jj = 0; jj < N; jj += BN) {
            je = (jj + BN < N) ? jj + BN : N;
            bn = je - jj;
            memset(Cb, 0, (size_t)bm * bn * sizeof(float));

            for (kk = 0; kk < K; kk += BK) {
                ke = (kk + BK < K) ? kk + BK : K;
                bk = ke - kk;

                for (i = 0; i < bm; i++)
                    for (k = 0; k < bk; k++)
                        Ab[i*bk + k] = bf16_to_fp32(A[(ii+i)*K + (kk+k)]);
                for (j = 0; j < bn; j++)
                    for (k = 0; k < bk; k++)
                        Bb[j*bk + k] = bf16_to_fp32(B[(jj+j)*K + (kk+k)]);

                for (i = 0; i < bm; i++) {
                    if (i + 2 < bm) _mm_prefetch((const char*)&Ab[(i+2)*bk], _MM_HINT_T0);
                    for (j = 0; j < bn; j += 8) {
                        j8 = (j + 8 < bn) ? j + 8 : bn;
                        len = j8 - j;
                        __m256 acc = _mm256_loadu_ps(&Cb[i*bn + j]);
                        for (k = 0; k < bk; k++) {
                            __m256 a = _mm256_set1_ps(Ab[i*bk + k]);
                            float bv[8] = {0};
                            for (v = 0; v < len; v++) bv[v] = Bb[(j+v)*bk + k];
                            acc = _mm256_fmadd_ps(a, _mm256_loadu_ps(bv), acc);
                        }
                        _mm256_storeu_ps(&Cb[i*bn + j], acc);
                    }
                }
            }

            for (i = 0; i < bm; i++)
                for (j = 0; j < bn; j++)
                    C[(ii+i)*N + (jj+j)] = bf16_from_fp32(Cb[i*bn + j]);
        }
    }
}
