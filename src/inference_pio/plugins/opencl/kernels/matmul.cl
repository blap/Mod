/*
=============================================================================
OPENCL KERNELS - MATRIX MULTIPLICATION (MATMUL)
=============================================================================

Kernels OpenCL para multiplicação de matrizes otimizada.
Implementa várias estratégias: naive, tiled, e vectorized.

100% código próprio - ZERO dependências externas.

Autor: Custom Implementation
=============================================================================
*/

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

/* =============================================================================
   KERNEL 1: MATMUL NAIVE
   Implementação básica para validação e fallback.
   ============================================================================= */

__kernel void matmul_naive(__global const float* A,
                           __global const float* B,
                           __global float* C,
                           const int M, const int N, const int K) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    
    if (row >= M || col >= N) return;
    
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        sum += A[row * K + i] * B[i * N + col];
    }
    C[row * N + col] = sum;
}

/* =============================================================================
   KERNEL 2: MATMUL TILED
   Usa local memory para reduzir acessos à memória global.
   Tile size configurável via compile-time constant.
   ============================================================================= */

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

__kernel void matmul_tiled(__global const float* A,
                           __global const float* B,
                           __global float* C,
                           const int M, const int N, const int K) {
    // Local memory para tiles de A e B
    __local float As[TILE_SIZE][TILE_SIZE];
    __local float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = get_group_id(0);
    int by = get_group_id(1);
    int tx = get_local_id(0);
    int ty = get_local_id(1);
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    // Loop sobre tiles
    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Carregar tile de A
        int a_col = t * TILE_SIZE + tx;
        if (row < M && a_col < K) {
            As[ty][tx] = A[row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        // Carregar tile de B
        int b_row = t * TILE_SIZE + ty;
        if (b_row < K && col < N) {
            Bs[ty][tx] = B[b_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Computar produto parcial
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    // Escrever resultado
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

/* =============================================================================
   KERNEL 3: MATMUL VECTORIZED
   Usa vetores float4 para maior throughput de memória.
   Requer que N seja múltiplo de 4.
   ============================================================================= */

__kernel void matmul_vectorized(__global const float4* A,
                                __global const float4* B,
                                __global float4* C,
                                const int M, const int N, const int K4) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    
    if (row >= M || col >= N / 4) return;
    
    float4 sum = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    
    for (int i = 0; i < K4; i++) {
        float4 a_val = A[row * K4 + i];
        float4 b0 = B[i * N + col];
        float4 b1 = B[i * N + col + N / 4];
        float4 b2 = B[i * N + col + 2 * N / 4];
        float4 b3 = B[i * N + col + 3 * N / 4];
        
        sum.x += a_val.x * b0.x + a_val.y * b1.x + a_val.z * b2.x + a_val.w * b3.x;
        sum.y += a_val.x * b0.y + a_val.y * b1.y + a_val.z * b2.y + a_val.w * b3.y;
        sum.z += a_val.x * b0.z + a_val.y * b1.z + a_val.z * b2.z + a_val.w * b3.z;
        sum.w += a_val.x * b0.w + a_val.y * b1.w + a_val.z * b2.w + a_val.w * b3.w;
    }
    
    C[row * N / 4 + col] = sum;
}

/* =============================================================================
   KERNEL 4: MATMUL TILED UNROLLED
   Combina tiling com loop unrolling para melhor ILP.
   ============================================================================= */

__kernel void matmul_tiled_unrolled(__global const float* A,
                                    __global const float* B,
                                    __global float* C,
                                    const int M, const int N, const int K) {
    __local float As[TILE_SIZE][TILE_SIZE];
    __local float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = get_group_id(0);
    int by = get_group_id(1);
    int tx = get_local_id(0);
    int ty = get_local_id(1);
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    
    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        int a_col = t * TILE_SIZE + tx;
        if (row < M && a_col < K) {
            As[ty][tx] = A[row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        int b_row = t * TILE_SIZE + ty;
        if (b_row < K && col < N) {
            Bs[ty][tx] = B[b_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Unroll por 4
        for (int k = 0; k < TILE_SIZE; k += 4) {
            sum0 += As[ty][k] * Bs[k][tx];
            sum1 += As[ty][k+1] * Bs[k+1][tx];
            sum2 += As[ty][k+2] * Bs[k+2][tx];
            sum3 += As[ty][k+3] * Bs[k+3][tx];
        }
        
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum0 + sum1 + sum2 + sum3;
    }
}

/* =============================================================================
   KERNEL 5: MATMUL BATCHED
   Multiplicação de matrizes em batch para transformers.
   ============================================================================= */

__kernel void matmul_batched(__global const float* A,
                             __global const float* B,
                             __global float* C,
                             const int batch,
                             const int M, const int N, const int K) {
    int b = get_global_id(0);
    int row = get_global_id(1);
    int col = get_global_id(2);
    
    if (b >= batch || row >= M || col >= N) return;
    
    int offset_a = b * M * K;
    int offset_b = b * K * N;
    int offset_c = b * M * N;
    
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        sum += A[offset_a + row * K + i] * B[offset_b + i * N + col];
    }
    C[offset_c + row * N + col] = sum;
}

/* =============================================================================
   KERNEL 6: MATMUL TRANSPOSE B
   Usa B transposto para acesso coalescido à memória.
   ============================================================================= */

__kernel void matmul_transpose_b(__global const float* A,
                                 __global const float* B_T,  // B transposto
                                 __global float* C,
                                 const int M, const int N, const int K) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    
    if (row >= M || col >= N) return;
    
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        sum += A[row * K + i] * B_T[col * K + i];  // Acesso coalescido
    }
    C[row * N + col] = sum;
}

/* =============================================================================
   FUNÇÕES AUXILIARES
   ============================================================================= */

// Converter float para half (BF16 simplificado)
float to_float(ushort h) {
    uint u = ((uint)h) << 16;
    return as_float(u);
}

// Converter float para half
ushort to_half(float f) {
    uint u = as_uint(f);
    return (ushort)(u >> 16);
}
