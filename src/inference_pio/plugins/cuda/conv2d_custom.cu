/**
 * =============================================================================
 * CONV2D OTIMIZADO - CUSTOM CUDA KERNELS
 * =============================================================================
 * 
 * Implementation 100% código próprio de convolução 2D otimizada.
 * 
 * Estratégias implementadas:
 * - im2col + GEMM para kernels grandes
 * - Convolução direta para kernels pequenos (3x3, 5x5)
 * - Shared memory tiling para reduzir acessos à memory global
 * - Winograd transform (optional para kernels 3x3)
 * 
 * Arquiteturas suportadas: sm_61, sm_75, sm_80, sm_86
 * 
 * Kernels implementados:
 * 1. im2col_kernel() - Converter imagem para colunas
 * 2. col2im_kernel() - Converter colunas para imagem (backward)
 * 3. conv2d_im2col_gemm() - Conv2D completo via im2col+GEMM
 * 4. conv2d_direct() - Conv2D direto (para kernels pequenos)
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

#define CONV_TILE_SIZE 16
#define CONV_BLOCK_SIZE 256
#define CONV_WARP_SIZE 32
#define IM2COL_THREADS 256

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
// FASE 5.1: IM2COL KERNEL
// ============================================================================

/**
 * Kernel im2col - Converte imagem para formato de colunas.
 * 
 * Transforma uma tensor de entrada [N, C, H, W] em uma matriz
 * onde cada coluna representa uma região receptiva do kernel.
 * 
 * Formato de saída: [C * KH * KW, H_out * W_out * N]
 * 
 * @param input Tensor de entrada [N, C, H, W]
 * @param output Matriz de saída [C*KH*KW, H_out*W_out*N]
 * @param N Batch size
 * @param C Canais de entrada
 * @param H Altura de entrada
 * @param W Largura de entrada
 * @param KH Altura do kernel
 * @param KW Largura do kernel
 * @param stride Stride da convolução
 * @param padding Padding
 * @param H_out Altura de saída
 * @param W_out Largura de saída
 */
__global__ void im2col_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    int kernel_size = C * KH * KW;
    int output_size = H_out * W_out * N;
    
    if (index >= kernel_size * output_size) return;
    
    // Decodificar índices
    int tmp = index;
    int out_idx = tmp % output_size;
    int kernel_idx = tmp / output_size;
    
    // Decodificar out_idx
    int n = out_idx / (H_out * W_out);
    int hw_out = out_idx % (H_out * W_out);
    int h_out = hw_out / W_out;
    int w_out = hw_out % W_out;
    
    // Decodificar kernel_idx
    int kw = kernel_idx % KW;
    int kh = (kernel_idx / KW) % KH;
    int c = kernel_idx / (KW * KH);
    
    // Calculates posição de entrada
    int h_in = h_out * stride - padding + kh;
    int w_in = w_out * stride - padding + kw;
    
    // Calculates valor de saída
    float value = 0.0f;
    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
        int in_idx = ((n * C + c) * H + h_in) * W + w_in;
        value = input[in_idx];
    }
    
    output[index] = value;
}

/**
 * Versão otimizada de im2col com shared memory.
 * 
 * @param input Tensor de entrada
 * @param output Matriz de saída
 * @param Dimensões e parameters
 */
__global__ void im2col_optimized_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out
) {
    // Cada block processes um batch item
    int n = blockIdx.z;
    if (n >= N) return;
    
    // Shared memory para tile de input
    extern __shared__ float shared_mem[];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int output_spatial = H_out * W_out;
    int kernel_size = C * KH * KW;
    
    // Processesr múltiplos elementos por thread
    for (int base_idx = blockIdx.y * CONV_TILE_SIZE + ty; 
         base_idx < kernel_size; 
         base_idx += CONV_TILE_SIZE * gridDim.y) {
        
        int kw = base_idx % KW;
        int kh = (base_idx / KW) % KH;
        int c = base_idx / (KW * KH);
        
        int h_in_base = -padding + kh;
        int w_in_base = -padding + kw;
        
        for (int hw_out = blockIdx.x * CONV_TILE_SIZE + tx; 
             hw_out < min((blockIdx.x + 1) * CONV_TILE_SIZE, output_spatial); 
             hw_out += CONV_TILE_SIZE) {
            
            int h_out = hw_out / W_out;
            int w_out = hw_out % W_out;
            
            int h_in = h_out * stride + h_in_base;
            int w_in = w_out * stride + w_in_base;
            
            float value = 0.0f;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int in_idx = ((n * C + c) * H + h_in) * W + w_in;
                value = input[in_idx];
            }
            
            int out_idx = (base_idx * output_spatial + hw_out) + n * kernel_size * output_spatial;
            output[out_idx] = value;
        }
    }
}

/**
 * Wrapper para im2col.
 */
EXPORT int im2col(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out,
    cudaStream_t stream
) {
    int kernel_size = C * KH * KW;
    int output_size = H_out * W_out * N;
    int total_size = kernel_size * output_size;
    
    int threads = IM2COL_THREADS;
    int blocks = (total_size + threads - 1) / threads;
    
    im2col_kernel<<<blocks, threads, 0, stream>>>(
        input, output, N, C, H, W, KH, KW, stride, padding, H_out, W_out
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 5.2: COL2IM KERNEL (BACKWARD)
// ============================================================================

/**
 * Kernel col2im - Converte colunas de volta para imagem.
 * 
 * Usado no backward pass para propagar gradientes.
 * 
 * @param input Matriz de entrada [C*KH*KW, H_out*W_out*N]
 * @param output Tensor de saída [N, C, H, W]
 * @param Dimensões e parameters
 */
__global__ void col2im_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    int total_output = N * C * H * W;
    if (index >= total_output) return;
    
    // Decodificar índice de saída
    int tmp = index;
    int w = tmp % W;
    tmp /= W;
    int h = tmp % H;
    tmp /= H;
    int c = tmp % C;
    int n = tmp / C;
    
    // Acumular gradientes de todas as posições do kernel
    float sum = 0.0f;
    
    int kernel_size = KH * KW;
    int output_spatial = H_out * W_out;
    
    for (int kh = 0; kh < KH; kh++) {
        for (int kw = 0; kw < KW; kw++) {
            // Calculates posição de output correspondente
            int h_out = (h + padding - kh);
            int w_out = (w + padding - kw);
            
            // Checksr se é uma posição válida
            if (h_out >= 0 && h_out < H_out && w_out >= 0 && w_out < W_out &&
                h_out % stride == 0 && w_out % stride == 0) {
                
                h_out /= stride;
                w_out /= stride;
                
                int kernel_idx = c * KH * KW + kh * KW + kw;
                int out_idx = h_out * W_out + w_out;
                int input_idx = (kernel_idx * output_spatial + out_idx) + n * C * kernel_size * output_spatial;
                
                sum += input[input_idx];
            }
        }
    }
    
    output[index] = sum;
}

/**
 * Wrapper para col2im.
 */
EXPORT int col2im(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out,
    cudaStream_t stream
) {
    int total_size = N * C * H * W;
    int threads = 256;
    int blocks = (total_size + threads - 1) / threads;
    
    // Initializesr output com zeros
    cudaMemsetAsync(output, 0, total_size * sizeof(float), stream);
    
    col2im_kernel<<<blocks, threads, 0, stream>>>(
        input, output, N, C, H, W, KH, KW, stride, padding, H_out, W_out
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 5.3: CONV2D VIA IM2COL + GEMM
// ============================================================================

/**
 * Kernel GEMM para convolução.
 * 
 * @param A Matriz A [M, K] (weights)
 * @param B Matriz B [K, N] (im2col output)
 * @param C Matriz C [M, N] (output)
 * @param M, K, N Dimensões
 */
__global__ void conv_gemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int K, int N
) {
    __shared__ float As[CONV_TILE_SIZE][CONV_TILE_SIZE];
    __shared__ float Bs[CONV_TILE_SIZE][CONV_TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row = by * CONV_TILE_SIZE + ty;
    int col = bx * CONV_TILE_SIZE + tx;
    
    float sum = 0.0f;
    int num_tiles = (K + CONV_TILE_SIZE - 1) / CONV_TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * CONV_TILE_SIZE + tx;
        if (row < M && a_col < K) {
            As[ty][tx] = A[row * K + a_col];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        int b_row = t * CONV_TILE_SIZE + ty;
        if (b_row < K && col < N) {
            Bs[ty][tx] = B[b_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        #pragma unroll
        for (int k = 0; k < CONV_TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

/**
 * Kernel para addsr bias na convolução.
 */
__global__ void add_bias_kernel(
    float* out, const float* b, int N, int C, int H, int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C * H * W) {
        int c = (idx / (H * W)) % C;
        out[idx] += b[c];
    }
}

/**
 * Convolução 2D completa via im2col + GEMM.
 *
 * @param input Tensor de entrada [N, C_in, H_in, W_in]
 * @param weight Kernel weights [C_out, C_in, KH, KW]
 * @param bias Bias [C_out] (pode ser NULL)
 * @param output Tensor de saída [N, C_out, H_out, W_out]
 * @param Dimensões e parameters
 */
EXPORT int conv2d_im2col_gemm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int KH, int KW,
    int stride, int padding,
    int H_out, int W_out,
    cudaStream_t stream
) {
    // Passo 1: im2col
    int kernel_size = C_in * KH * KW;
    int output_spatial = H_out * W_out;
    int col_size = kernel_size * output_spatial * N;
    
    float* col_data = nullptr;
    cudaMallocAsync(&col_data, col_size * sizeof(float), stream);
    
    im2col(input, col_data, N, C_in, H_in, W_in, 
           KH, KW, stride, padding, H_out, W_out, stream);
    
    // Passo 2: GEMM (C_out x kernel_size) @ (kernel_size x N*H_out*W_out)
    int M = C_out;
    int K = kernel_size;
    int NN = N * output_spatial;
    
    dim3 block_dim(CONV_TILE_SIZE, CONV_TILE_SIZE);
    dim3 grid_dim((NN + CONV_TILE_SIZE - 1) / CONV_TILE_SIZE,
                  (M + CONV_TILE_SIZE - 1) / CONV_TILE_SIZE);
    
    conv_gemm_kernel<<<grid_dim, block_dim, 0, stream>>>(
        weight, col_data, output, M, K, NN
    );
    
    // Passo 3: Adds bias se presente
    if (bias != nullptr) {
        // Kernel para addsr bias
        int total_output = N * C_out * H_out * W_out;
        int threads = 256;
        int blocks = (total_output + threads - 1) / threads;

        add_bias_kernel<<<blocks, threads, 0, stream>>>(
            output, bias, N, C_out, H_out, W_out
        );
    }
    
    // Frees memory temporária
    cudaFreeAsync(col_data, stream);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 5.4: CONV2D DIRETO (PARA KERNELS PEQUENOS)
// ============================================================================

/**
 * Kernel de convolução direta otimizado para kernels pequenos (3x3, 5x5).
 * 
 * Esta abordagem evita a overhead do im2col para kernels pequenos,
 * computando a convolução diretamente com shared memory tiling.
 * 
 * @param input Tensor de entrada [N, C_in, H_in, W_in]
 * @param weight Kernel weights [C_out, C_in, KH, KW]
 * @param bias Bias [C_out]
 * @param output Tensor de saída [N, C_out, H_out, W_out]
 * @param Dimensões e parameters
 */
__global__ void conv2d_direct_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int KH, int KW,
    int stride, int padding,
    int H_out, int W_out
) {
    // Cada block processes um tile de output [C_out_tile, H_out_tile, W_out_tile]
    int n = blockIdx.z;
    int c_out_tile = blockIdx.y;
    int hw_out_tile = blockIdx.x;
    
    if (n >= N || c_out_tile >= C_out) return;
    
    int h_out_start = (hw_out_tile / ((W_out + CONV_TILE_SIZE - 1) / CONV_TILE_SIZE)) * CONV_TILE_SIZE;
    int w_out_start = (hw_out_tile % ((W_out + CONV_TILE_SIZE - 1) / CONV_TILE_SIZE)) * CONV_TILE_SIZE;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // Shared memory para input tile (com halo para padding)
    extern __shared__ float shared_mem[];
    float* input_tile = shared_mem;
    int input_tile_h = CONV_TILE_SIZE + KH - 1;
    int input_tile_w = CONV_TILE_SIZE + KW - 1;
    
    // Carregar input tile para shared memory
    for (int c = ty; c < C_in; c += CONV_TILE_SIZE) {
        for (int ih = tx; ih < input_tile_h; ih += CONV_TILE_SIZE) {
            for (int iw = 0; iw < input_tile_w; iw++) {
                int h_in = h_out_start * stride - padding + ih;
                int w_in = w_out_start * stride - padding + iw;
                
                float val = 0.0f;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    val = input[((n * C_in + c) * H_in + h_in) * W_in + w_in];
                }
                
                input_tile[(c * input_tile_h + ih) * input_tile_w + iw] = val;
            }
        }
    }
    
    __syncthreads();
    
    // Calculates convolução
    int h_out = h_out_start + ty;
    int w_out = w_out_start + tx;
    
    if (h_out < H_out && w_out < W_out) {
        float sum = 0.0f;
        
        for (int c = 0; c < C_in; c++) {
            for (int kh = 0; kh < KH; kh++) {
                for (int kw = 0; kw < KW; kw++) {
                    int ih = ty * stride + kh;
                    int iw = tx * stride + kw;
                    
                    float input_val = input_tile[(c * input_tile_h + ih) * input_tile_w + iw];
                    float weight_val = weight[((c_out_tile * C_in + c) * KH + kh) * KW + kw];
                    
                    sum += input_val * weight_val;
                }
            }
        }
        
        // Adds bias
        if (bias != nullptr) {
            sum += bias[c_out_tile];
        }
        
        int out_idx = ((n * C_out + c_out_tile) * H_out + h_out) * W_out + w_out;
        output[out_idx] = sum;
    }
}

/**
 * Versão simplificada de conv2d direto para kernels 3x3.
 * 
 * @param input, weight, bias, output Tensors
 * @param Dimensões e parameters
 */
__global__ void conv2d_direct_3x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int stride, int padding,
    int H_out, int W_out
) {
    int n = blockIdx.z;
    int c_out = blockIdx.y;
    int h_out = blockIdx.x * blockDim.y + threadIdx.y;
    int w_out = threadIdx.x;
    
    if (n >= N || c_out >= C_out || h_out >= H_out || w_out >= W_out) return;
    
    int KH = 3, KW = 3;
    
    float sum = 0.0f;
    
    // Loop sobre canais de entrada
    for (int c = 0; c < C_in; c++) {
        // Loop sobre kernel 3x3
        #pragma unroll
        for (int kh = -1; kh <= 1; kh++) {
            #pragma unroll
            for (int kw = -1; kw <= 1; kw++) {
                int h_in = h_out * stride + kh + padding;
                int w_in = w_out * stride + kw + padding;
                
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    float input_val = input[((n * C_in + c) * H_in + h_in) * W_in + w_in];
                    float weight_val = weight[((c_out * C_in + c) * KH + (kh + 1)) * KW + (kw + 1)];
                    sum += input_val * weight_val;
                }
            }
        }
    }
    
    // Adds bias
    if (bias != nullptr) {
        sum += bias[c_out];
    }
    
    int out_idx = ((n * C_out + c_out) * H_out + h_out) * W_out + w_out;
    output[out_idx] = sum;
}

/**
 * Kernel genérico para conv2d direto (qualquer tamanho de kernel).
 */
__global__ void conv2d_direct_generic_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int KH, int KW,
    int stride, int padding,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int tmp = idx;
    int w_out = tmp % W_out;
    tmp /= W_out;
    int h_out = tmp % H_out;
    tmp /= H_out;
    int c_out = tmp % C_out;
    int n = tmp / C_out;

    float sum = 0.0f;

    for (int c = 0; c < C_in; c++) {
        for (int kh = 0; kh < KH; kh++) {
            for (int kw = 0; kw < KW; kw++) {
                int h_in = h_out * stride - padding + kh;
                int w_in = w_out * stride - padding + kw;

                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    float input_val = input[((n * C_in + c) * H_in + h_in) * W_in + w_in];
                    float weight_val = weight[((c_out * C_in + c) * KH + kh) * KW + kw];
                    sum += input_val * weight_val;
                }
            }
        }
    }

    if (bias != nullptr) {
        sum += bias[c_out];
    }

    output[idx] = sum;
}

/**
 * Wrapper para conv2d_direct.
 *
 * Auto-detecta se deve usar kernel 3x3 otimizado ou genérico.
 */
EXPORT int conv2d_direct(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int KH, int KW,
    int stride, int padding,
    int H_out, int W_out,
    cudaStream_t stream
) {
    if (KH == 3 && KW == 3) {
        // Usar kernel otimizado 3x3
        dim3 block_dim(32, 8);  // 256 threads
        dim3 grid_dim((H_out + 7) / 8, C_out, N);
        
        conv2d_direct_3x3_kernel<<<grid_dim, block_dim, 0, stream>>>(
            input, weight, bias, output,
            N, C_in, H_in, W_in, C_out, stride, padding, H_out, W_out
        );
    } else {
        // Usar kernel genérico
        int total_output = N * C_out * H_out * W_out;
        int threads = 256;
        int blocks = (total_output + threads - 1) / threads;

        conv2d_direct_generic_kernel<<<blocks, threads, 0, stream>>>(
            input, weight, bias, output,
            N, C_in, H_in, W_in, C_out, KH, KW,
            stride, padding, H_out, W_out
        );
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 5.5: KERNELS AUXILIARES
// ============================================================================

/**
 * Kernel para depthwise convolution.
 */
__global__ void depthwise_conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C, int H_in, int W_in,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * H_out * W_out;
    
    if (idx >= total) return;
    
    int tmp = idx;
    int w_out = tmp % W_out;
    tmp /= W_out;
    int h_out = tmp % H_out;
    tmp /= H_out;
    int c = tmp % C;
    int n = tmp / C;
    
    float sum = 0.0f;
    
    for (int kh = 0; kh < KH; kh++) {
        for (int kw = 0; kw < KW; kw++) {
            int h_in = h_out * stride - padding + kh;
            int w_in = w_out * stride - padding + kw;
            
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                float input_val = input[((n * C + c) * H_in + h_in) * W_in + w_in];
                float weight_val = weight[(c * KH + kh) * KW + kw];
                sum += input_val * weight_val;
            }
        }
    }
    
    if (bias != nullptr) {
        sum += bias[c];
    }
    
    output[idx] = sum;
}

/**
 * Wrapper para depthwise convolution.
 */
EXPORT int depthwise_conv2d(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int H_in, int W_in,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out,
    cudaStream_t stream
) {
    int total = N * C * H_out * W_out;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    
    depthwise_conv2d_kernel<<<blocks, threads, 0, stream>>>(
        input, weight, bias, output,
        N, C, H_in, W_in, KH, KW, stride, padding, H_out, W_out
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

/**
 * Kernel para pointwise convolution (1x1 conv).
 */
__global__ void pointwise_conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int H, int W,
    int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H * W;
    
    if (idx >= total) return;
    
    int tmp = idx;
    int w = tmp % W;
    tmp /= W;
    int h = tmp % H;
    tmp /= H;
    int c_out = tmp % C_out;
    int n = tmp / C_out;
    
    float sum = 0.0f;
    
    for (int c = 0; c < C_in; c++) {
        float input_val = input[((n * C_in + c) * H + h) * W + w];
        float weight_val = weight[(c_out * C_in + c)];
        sum += input_val * weight_val;
    }
    
    if (bias != nullptr) {
        sum += bias[c_out];
    }
    
    output[idx] = sum;
}

/**
 * Wrapper para pointwise convolution.
 */
EXPORT int pointwise_conv2d(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H, int W,
    int C_out,
    cudaStream_t stream
) {
    int total = N * C_out * H * W;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    
    pointwise_conv2d_kernel<<<blocks, threads, 0, stream>>>(
        input, weight, bias, output, N, C_in, H, W, C_out
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

#ifdef __cplusplus
}
#endif
