/**
 * =============================================================================
 * TILED MATRIX MULTIPLICATION - CUSTOM CUDA KERNELS
 * =============================================================================
 * 
 * Implementation 100% código próprio de multiplicação de matrizes otimizada
 * usando shared memory, tensor cores e técnicas avançadas de tiling.
 * 
 * Arquiteturas suportadas: sm_61, sm_75, sm_80, sm_86
 * 
 * Kernels implementados:
 * 1. tiled_matmul() - Tiled MatMul com shared memory (32x32 tiles)
 * 2. tiled_matmul_transposed() - MatMul com B transposto
 * 3. tensor_core_matmul() - Versão com Tensor Cores (WMMA)
 * 4. batched_tiled_matmul() - Batched matrix multiplication
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// CONFIGURAÇÕES E MACROS
// ============================================================================

#define TILE_SIZE 32
#define WARP_SIZE 32
#define MAX_THREADS_PER_BLOCK 1024

// Macro para checksção de errors CUDA
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
        } \
    } while (0)

// Macro para exportação de funções
#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT __attribute__((visibility("default")))
#endif

// ============================================================================
// FASE 1.1: TILED MATRIX MULTIPLICATION COM SHARED MEMORY
// ============================================================================

/**
 * Kernel de multiplicação de matrizes usando tiled algorithm com shared memory.
 * 
 * Estratégia:
 * - Divide as matrizes em tiles de 32x32
 * - Carrega tiles em shared memory para reduzir acessos à memory global
 * - Cada thread block computa um tile da matriz de saída
 * 
 * @param A Matriz A [M, K]
 * @param B Matriz B [K, N]
 * @param C Matriz de saída C [M, N]
 * @param M Número de linhas da matriz A e C
 * @param K Número de colunas de A e linhas de B (dimensão de redução)
 * @param N Número de colunas de B e C
 */
__global__ void tiled_matmul_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C,
                                     int M, int K, int N) {
    // Shared memory para armazenar tiles de A e B
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    // Índices do thread block
    int bx = blockIdx.x;
    int by = blockIdx.y;
    
    // Índices da thread dentro do block
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // Índice global da thread
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    // Acumulador para o resultado
    float sum = 0.0f;
    
    // Loop sobre todos os tiles
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        // Carregar tile de A para shared memory
        int a_col = t * TILE_SIZE + tx;
        if (row < M && a_col < K) {
            As[ty][tx] = A[row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        // Carregar tile de B para shared memory
        int b_row = t * TILE_SIZE + ty;
        if (b_row < K && col < N) {
            Bs[ty][tx] = B[b_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        // Sincronizar para garantir que todos os dados foram carregados
        __syncthreads();
        
        // Computar produto parcial do tile
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        // Sincronizar antes de carregar próximo tile
        __syncthreads();
    }
    
    // Writes resultado na memory global
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

/**
 * Wrapper para o kernel tiled_matmul.
 * 
 * @param A Matriz A [M, K]
 * @param B Matriz B [K, N]
 * @param C Matriz de saída C [M, N]
 * @param M Número de linhas da matriz A e C
 * @param K Número de colunas de A e linhas de B
 * @param N Número de colunas de B e C
 * @return 0 em success, -1 em error
 */
EXPORT int tiled_matmul(const float* A, const float* B, float* C, 
                        int M, int K, int N, cudaStream_t stream) {
    // Configures dimensões do grid e block
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((N + TILE_SIZE - 1) / TILE_SIZE,
                  (M + TILE_SIZE - 1) / TILE_SIZE);
    
    // Lançar kernel
    tiled_matmul_kernel<<<grid_dim, block_dim, 0, stream>>>(A, B, C, M, K, N);
    
    // Checksr errors de lançamento
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 1.2: TILED MATRIX MULTIPLICATION COM B TRANSPOSTO
// ============================================================================

/**
 * Kernel de multiplicação de matrizes com B transposto.
 * 
 * Quando B está armazenado como B^T, os acessos à memory são mais coalescidos,
 * melhorando a eficiência de memory.
 * 
 * @param A Matriz A [M, K]
 * @param B_T Matriz B transposta [N, K]
 * @param C Matriz de saída C [M, N]
 * @param M Número de linhas da matriz A e C
 * @param K Número de colunas de A e B
 * @param N Número de colunas de B e C
 */
__global__ void tiled_matmul_transposed_kernel(const float* __restrict__ A,
                                                const float* __restrict__ B_T,
                                                float* __restrict__ C,
                                                int M, int K, int N) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        // Carregar tile de A
        int a_col = t * TILE_SIZE + tx;
        if (row < M && a_col < K) {
            As[ty][tx] = A[row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        // Carregar tile de B_T (acesso coalescido)
        int b_col = t * TILE_SIZE + ty;
        if (col < N && b_col < K) {
            Bs[ty][tx] = B_T[col * K + b_col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        // Produto parcial
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

/**
 * Wrapper para tiled_matmul_transposed.
 */
EXPORT int tiled_matmul_transposed(const float* A, const float* B_T, float* C,
                                    int M, int K, int N, cudaStream_t stream) {
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((N + TILE_SIZE - 1) / TILE_SIZE,
                  (M + TILE_SIZE - 1) / TILE_SIZE);
    
    tiled_matmul_transposed_kernel<<<grid_dim, block_dim, 0, stream>>>(A, B_T, C, M, K, N);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 1.3: TENSOR CORE MATRIX MULTIPLICATION (WMMA)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
// Suporte para Tensor Cores (Volta e superior)

#include <mma.h>
using namespace nvcuda;

// Dimensões do tile para Tensor Cores
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

/**
 * Kernel usando Tensor Cores WMMA para multiplicação de matrizes.
 * 
 * Tensor Cores proporcionam até 8x mais throughput para operações matriciais.
 * Requer arquitetura sm_70 ou superior.
 * 
 * @param A Matriz A [M, K]
 * @param B Matriz B [K, N]
 * @param C Matriz de saída C [M, N]
 * @param M Número de linhas
 * @param K Dimensão de redução
 * @param N Número de colunas
 */
__global__ void tensor_core_matmul_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ C,
                                           int M, int K, int N) {
    // Índices do warp
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = blockIdx.y;
    
    // Fragmentos WMMA
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, float, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, float, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    
    // Initializesr acumulador
    wmma::fill_fragment(c_frag, 0.0f);
    
    // Loop sobre tiles K
    int num_tiles = (K + WMMA_K - 1) / WMMA_K;
    
    for (int t = 0; t < num_tiles; t++) {
        int k = t * WMMA_K;
        
        // Carregar fragmentos de A e B
        if (k < K) {
            int a_row = warpM * WMMA_M;
            int b_col = warpN * WMMA_N;
            
            if (a_row < M && k < K) {
                wmma::load_matrix_sync(a_frag, A + a_row * K + k, K);
            }
            if (k < K && b_col < N) {
                wmma::load_matrix_sync(b_frag, B + k * N + b_col, N);
            }
            
            // Executesr operação matricial
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }
    
    // Armazenar resultado
    int c_row = warpM * WMMA_M;
    int c_col = warpN * WMMA_N;
    
    if (c_row < M && c_col < N) {
        wmma::store_matrix_sync(C + c_row * N + c_col, c_frag, N, wmma::mem_row_major);
    }
}

/**
 * Wrapper para tensor_core_matmul.
 * 
 * @param A Matriz A [M, K]
 * @param B Matriz B [K, N]
 * @param C Matriz de saída C [M, N]
 * @param M Número de linhas
 * @param K Dimensão de redução
 * @param N Número de colunas
 * @param stream CUDA stream
 * @return 0 em success, -1 em error
 */
EXPORT int tensor_core_matmul(const float* A, const float* B, float* C,
                               int M, int K, int N, cudaStream_t stream) {
    // Checksr arquitetura
    int device = 0;
    cudaGetDevice(&device);
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    if (prop.major < 7) {
        fprintf(stderr, "Tensor Cores requerem arquitetura sm_70+\n");
        // Fallback para tiled_matmul
        return tiled_matmul(A, B, C, M, K, N, stream);
    }
    
    // Configures dimensões
    // Cada warp computa um tile 16x16
    dim3 block_dim(256);  // 8 warps por block
    dim3 grid_dim((M + WMMA_M * 8 - 1) / (WMMA_M * 8),
                  (N + WMMA_N - 1) / WMMA_N);
    
    tensor_core_matmul_kernel<<<grid_dim, block_dim, 0, stream>>>(A, B, C, M, K, N);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

#else
// Fallback para arquiteturas sem Tensor Cores

EXPORT int tensor_core_matmul(const float* A, const float* B, float* C,
                               int M, int K, int N, cudaStream_t stream) {
    // Fallback para tiled_matmul em GPUs sem Tensor Cores
    return tiled_matmul(A, B, C, M, K, N, stream);
}

#endif // __CUDA_ARCH__ >= 700

// ============================================================================
// FASE 1.4: BATCHED TILED MATRIX MULTIPLICATION
// ============================================================================

/**
 * Kernel para multiplicação de matrizes em batch.
 * 
 * Processes múltiplas matrizes independentes em paralelo,
 * ideal para processesmento de batches em redes neurais.
 * 
 * @param A Batch de matrizes A [batch, M, K]
 * @param B Batch de matrizes B [batch, K, N]
 * @param C Batch de matrizes de saída C [batch, M, N]
 * @param batch Número de matrizes no batch
 * @param M Número de linhas
 * @param K Dimensão de redução
 * @param N Número de colunas
 */
__global__ void batched_tiled_matmul_kernel(const float* __restrict__ A,
                                             const float* __restrict__ B,
                                             float* __restrict__ C,
                                             int batch, int M, int K, int N) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    // Índice do batch para este block
    int batch_idx = blockIdx.z;
    if (batch_idx >= batch) return;
    
    // Offsets para o batch current
    int batch_offset_a = batch_idx * M * K;
    int batch_offset_b = batch_idx * K * N;
    int batch_offset_c = batch_idx * M * N;
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE_SIZE + tx;
        if (row < M && a_col < K) {
            As[ty][tx] = A[batch_offset_a + row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        int b_row = t * TILE_SIZE + ty;
        if (b_row < K && col < N) {
            Bs[ty][tx] = B[batch_offset_b + b_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[batch_offset_c + row * N + col] = sum;
    }
}

/**
 * Wrapper para batched_tiled_matmul.
 * 
 * @param A Batch de matrizes A [batch, M, K]
 * @param B Batch de matrizes B [batch, K, N]
 * @param C Batch de matrizes de saída C [batch, M, N]
 * @param batch Número de matrizes no batch
 * @param M Número de linhas
 * @param K Dimensão de redução
 * @param N Número de colunas
 * @param stream CUDA stream
 * @return 0 em success, -1 em error
 */
EXPORT int batched_tiled_matmul(const float* A, const float* B, float* C,
                                 int batch, int M, int K, int N, cudaStream_t stream) {
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((N + TILE_SIZE - 1) / TILE_SIZE,
                  (M + TILE_SIZE - 1) / TILE_SIZE,
                  batch);
    
    batched_tiled_matmul_kernel<<<grid_dim, block_dim, 0, stream>>>(A, B, C, batch, M, K, N);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// KERNELS AUXILIARES PARA TRANSPOSIÇÃO E INICIALIZAÇÃO
// ============================================================================

/**
 * Kernel para transpor uma matriz.
 * 
 * @param input Matriz de entrada [M, N]
 * @param output Matriz de saída transposta [N, M]
 * @param M Número de linhas da entrada
 * @param N Número de colunas da entrada
 */
__global__ void transpose_kernel(const float* __restrict__ input,
                                  float* __restrict__ output,
                                  int M, int N) {
    __shared__ float tile[TILE_SIZE][TILE_SIZE + 1];  // +1 para evitar bank conflicts
    
    int x = blockIdx.x * TILE_SIZE + threadIdx.x;
    int y = blockIdx.y * TILE_SIZE + threadIdx.y;
    
    // Carregar tile da matriz de entrada (acesso coalescido)
    if (x < N && y < M) {
        tile[threadIdx.y][threadIdx.x] = input[y * N + x];
    }
    
    __syncthreads();
    
    // Calculates índices para a matriz transposta
    x = blockIdx.y * TILE_SIZE + threadIdx.x;
    y = blockIdx.x * TILE_SIZE + threadIdx.y;
    
    // Armazenar tile transposto (acesso coalescido)
    if (x < M && y < N) {
        output[y * M + x] = tile[threadIdx.x][threadIdx.y];
    }
}

/**
 * Wrapper para transpor matriz.
 */
EXPORT int transpose_matrix(const float* input, float* output, 
                            int M, int N, cudaStream_t stream) {
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((N + TILE_SIZE - 1) / TILE_SIZE,
                  (M + TILE_SIZE - 1) / TILE_SIZE);
    
    transpose_kernel<<<grid_dim, block_dim, 0, stream>>>(input, output, M, N);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

/**
 * Kernel para initializesr matriz com valor const.
 */
__global__ void matrix_fill_kernel(float* data, float value, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = value;
    }
}

/**
 * Preencher matriz com valor const.
 */
EXPORT int matrix_fill(float* data, float value, int size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    
    matrix_fill_kernel<<<blocks, threads, 0, stream>>>(data, value, size);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

/**
 * Kernel para copiar matriz.
 */
__global__ void matrix_copy_kernel(const float* __restrict__ src,
                                    float* __restrict__ dst,
                                    int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

/**
 * Copiar matriz.
 */
EXPORT int matrix_copy(const float* src, float* dst, int size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    
    matrix_copy_kernel<<<blocks, threads, 0, stream>>>(src, dst, size);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FUNÇÕES DE UTILIDADE
// ============================================================================

/**
 * Allocatesr memory CUDA para matriz.
 */
EXPORT float* cuda_matrix_alloc(int rows, int cols) {
    float* ptr = nullptr;
    int size = rows * cols;
    cudaError_t err = cudaMalloc(&ptr, size * sizeof(float));
    
    if (err != cudaSuccess || ptr == nullptr) {
        fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    
    return ptr;
}

/**
 * Freesr memory CUDA de matriz.
 */
EXPORT void cuda_matrix_free(float* ptr) {
    if (ptr != nullptr) {
        cudaFree(ptr);
    }
}

/**
 * Copiar matriz do host para device.
 */
EXPORT int cuda_matrix_copy_host_to_device(float* dst, const float* src, 
                                            int rows, int cols) {
    int size = rows * cols;
    cudaError_t err = cudaMemcpy(dst, src, size * sizeof(float), cudaMemcpyHostToDevice);
    
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy H2D failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    return 0;
}

/**
 * Copiar matriz do device para host.
 */
EXPORT int cuda_matrix_copy_device_to_host(float* dst, const float* src,
                                            int rows, int cols) {
    int size = rows * cols;
    cudaError_t err = cudaMemcpy(dst, src, size * sizeof(float), cudaMemcpyDeviceToHost);
    
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy D2H failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    return 0;
}

/**
 * Sincronizar CUDA.
 */
EXPORT int cuda_sync() {
    cudaError_t err = cudaDeviceSynchronize();
    
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaDeviceSynchronize failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    
    return 0;
}

#ifdef __cplusplus
}
#endif
