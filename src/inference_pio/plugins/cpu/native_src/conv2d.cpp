/**
 * =============================================================================
 * CONV2D - Generic 2D Convolution Implementation
 * =============================================================================
 *
 * Implementation C++ otimizada para Conv2d genérico.
 *
 * Este módulo fornece:
 * - Conv2d com im2col + GEMM para eficiência
 * - Suporte a kernel size, stride, padding arbitrários
 * - Suporte a grouped convolution
 * - Patch embedding como caso especial (stride = kernel_size)
 *
 * Autor: Custom Implementation
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

// OpenMP for parallelization
#ifdef _OPENMP
#include <omp.h>
#endif

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// CONFIGURAÇÕES E CONSTANTES
// ============================================================================

#define CONV2D_EPS 1e-6

// Forward declarations
static void im2col(const float* input, float* col,
    int N, int C_in, int H, int W,
    int KH, int KW, int stride, int padding, int H_out, int W_out);

EXPORT void conv2d_direct(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding, int groups);

// ============================================================================
// CONV2D - IM2COL + GEMM IMPLEMENTATION
// ============================================================================

/**
 * Im2Col transformation - converte input tensor para column matrix.
 *
 * Input: [N, C_in, H, W]
 * Output: [N * H_out * W_out, C_in * KH * KW]
 *
 * @param input Input tensor [N, C_in, H, W]
 * @param col Output column matrix [N * H_out * W_out, C_in * KH * KW]
 * @param N, C_in, H, W Input dimensions
 * @param KH, KW Kernel dimensions
 * @param stride, padding Conv2d parameters
 * @param H_out, W_out Output dimensions
 */
static void im2col(
    const float* input,
    float* col,
    int N, int C_in, int H, int W,
    int KH, int KW,
    int stride, int padding,
    int H_out, int W_out
) {
    int col_size = N * H_out * W_out * C_in * KH * KW;
    
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3)
    #endif
    for (int n = 0; n < N; n++) {
        for (int h_out = 0; h_out < H_out; h_out++) {
            for (int w_out = 0; w_out < W_out; w_out++) {
                int h_start = h_out * stride - padding;
                int w_start = w_out * stride - padding;
                
                int col_row = (n * H_out + h_out) * W_out + w_out;
                
                for (int c = 0; c < C_in; c++) {
                    for (int kh = 0; kh < KH; kh++) {
                        for (int kw = 0; kw < KW; kw++) {
                            int h_in = h_start + kh;
                            int w_in = w_start + kw;
                            
                            int col_idx = ((col_row * C_in + c) * KH + kh) * KW + kw;
                            
                            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                col[col_idx] = input[((n * C_in + c) * H + h_in) * W + w_in];
                            } else {
                                col[col_idx] = 0.0f;
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * GEMM - General Matrix Multiply.
 *
 * C = A @ B^T + bias
 * 
 * A: [M, K] (col matrix from im2col)
 * B: [N, K] (weights reshaped)
 * C: [M, N] (output)
 *
 * @param A Matrix A [M, K]
 * @param B Matrix B [N, K]
 * @param bias Bias vector [N]
 * @param C Output matrix [M, N]
 * @param M, N, K Matrix dimensions
 */
static void gemm(
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    int M, int N, int K
) {
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            
            for (int k = 0; k < K; k++) {
                sum += A[m * K + k] * B[n * K + k];
            }
            
            if (bias) {
                sum += bias[n];
            }
            
            C[m * N + n] = sum;
        }
    }
}

/**
 * Conv2d genérico com método direto (otimizado com OpenMP).
 * 
 * @param input Input tensor [N, C_in, H, W] (flattened NCHW)
 * @param weight Conv2d weight [C_out, C_in/groups, KH, KW]
 * @param bias Conv2d bias [C_out] (can be NULL)
 * @param output Output tensor [N, C_out, H_out, W_out]
 * @param N, C_in, H, W Input dimensions
 * @param C_out, KH, KW Output channels, kernel size
 * @param stride, padding Conv2d params
 * @param groups Groups for grouped convolution
 */
EXPORT void conv2d_im2col_gemm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding,
    int groups
) {
    // Use direct method for all cases (more reliable)
    conv2d_direct(input, weight, bias, output, N, C_in, H, W, 
                  C_out, KH, KW, stride, padding, groups);
}

/**
 * Conv2d direto (sem im2col) - mais simples mas menos eficiente.
 * Útil para kernels pequenos ou debugging.
 *
 * @param input Input tensor [N, C_in, H, W]
 * @param weight Conv2d weight [C_out, C_in/groups, KH, KW]
 * @param bias Conv2d bias [C_out] (can be NULL)
 * @param output Output tensor [N, C_out, H_out, W_out]
 * @param N, C_in, H, W Input dimensions
 * @param C_out, KH, KW Output channels, kernel size
 * @param stride, padding Conv2d params
 * @param groups Groups for grouped convolution
 */
EXPORT void conv2d_direct(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding,
    int groups
) {
    int H_out = (H + 2 * padding - KH) / stride + 1;
    int W_out = (W + 2 * padding - KW) / stride + 1;
    int C_in_per_group = C_in / groups;
    int C_out_per_group = C_out / groups;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(4)
    #endif
    for (int n = 0; n < N; n++) {
        for (int c_out = 0; c_out < C_out; c_out++) {
            for (int h = 0; h < H_out; h++) {
                for (int w = 0; w < W_out; w++) {
                    float sum = bias ? bias[c_out] : 0.0f;

                    int h_start = h * stride - padding;
                    int w_start = w * stride - padding;
                    
                    // Determine which group this output channel belongs to
                    int g = c_out / C_out_per_group;
                    int c_out_in_group = c_out % C_out_per_group;
                    int c_in_start = g * C_in_per_group;

                    for (int c_in = 0; c_in < C_in_per_group; c_in++) {
                        for (int kh = 0; kh < KH; kh++) {
                            for (int kw = 0; kw < KW; kw++) {
                                int h_in = h_start + kh;
                                int w_in = w_start + kw;

                                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                    int in_idx = ((n * C_in + c_in_start + c_in) * H + h_in) * W + w_in;
                                    // Weight: [C_out, C_in/groups, KH, KW]
                                    // Index: ((c_out * C_in_per_group + c_in) * KH + kh) * KW + kw
                                    // But c_out already accounts for groups, so:
                                    int w_idx = ((c_out * C_in_per_group + c_in) * KH + kh) * KW + kw;
                                    sum += input[in_idx] * weight[w_idx];
                                }
                            }
                        }
                    }

                    int out_idx = ((n * C_out + c_out) * H_out + h) * W_out + w;
                    output[out_idx] = sum;
                }
            }
        }
    }
}

/**
 * Conv2d simplificado para patch embedding (stride = kernel_size, padding = 0).
 * 
 * @param input Input tensor [N, C_in, H, W]
 * @param weight Conv2d weight [C_out, C_in, patch_size, patch_size]
 * @param bias Conv2d bias [C_out] (can be NULL)
 * @param output Output tensor [N, C_out, H_out, W_out]
 * @param N, C_in, H, W Input dimensions
 * @param patch_size Patch size (kernel size)
 * @param C_out Output channels (hidden dimension)
 */
EXPORT void conv2d_patch_embed(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H, int W,
    int patch_size, int C_out
) {
    conv2d_im2col_gemm(input, weight, bias, output,
                       N, C_in, H, W,
                       C_out, patch_size, patch_size,
                       patch_size, 0, 1);
}

/**
 * Conv2d com grouped convolution.
 * 
 * @param input Input tensor [N, C_in, H, W]
 * @param weight Conv2d weight [C_out, C_in/groups, KH, KW]
 * @param bias Conv2d bias [C_out] (can be NULL)
 * @param output Output tensor [N, C_out, H_out, W_out]
 * @param N, C_in, H, W Input dimensions
 * @param C_out, KH, KW Output channels, kernel size
 * @param stride, padding Conv2d params
 * @param groups Number of groups
 */
EXPORT void conv2d_grouped(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding,
    int groups
) {
    int H_out = (H + 2 * padding - KH) / stride + 1;
    int W_out = (W + 2 * padding - KW) / stride + 1;
    int C_in_per_group = C_in / groups;
    int C_out_per_group = C_out / groups;
    
    // Process each group independently
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int g = 0; g < groups; g++) {
        int c_in_start = g * C_in_per_group;
        int c_out_start = g * C_out_per_group;
        
        for (int n = 0; n < N; n++) {
            for (int c_out = 0; c_out < C_out_per_group; c_out++) {
                for (int h = 0; h < H_out; h++) {
                    for (int w = 0; w < W_out; w++) {
                        float sum = bias ? bias[c_out_start + c_out] : 0.0f;
                        
                        int h_start = h * stride - padding;
                        int w_start = w * stride - padding;
                        
                        for (int c_in = 0; c_in < C_in_per_group; c_in++) {
                            for (int kh = 0; kh < KH; kh++) {
                                for (int kw = 0; kw < KW; kw++) {
                                    int h_in = h_start + kh;
                                    int w_in = w_start + kw;
                                    
                                    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                        int in_idx = ((n * C_in + c_in_start + c_in) * H + h_in) * W + w_in;
                                        int w_idx = ((c_out * C_in_per_group + c_in) * KH + kh) * KW + kw;
                                        sum += input[in_idx] * weight[w_idx];
                                    }
                                }
                            }
                        }
                        
                        int out_idx = ((n * C_out + c_out_start + c_out) * H_out + h) * W_out + w;
                        output[out_idx] = sum;
                    }
                }
            }
        }
    }
}

/**
 * Depthwise Conv2d (caso especial onde groups = C_in = C_out).
 * 
 * @param input Input tensor [N, C, H, W]
 * @param weight Depthwise weight [C, 1, KH, KW]
 * @param bias Bias [C] (can be NULL)
 * @param output Output tensor [N, C, H_out, W_out]
 * @param N, C, H, W Input dimensions
 * @param KH, KW Kernel size
 * @param stride, padding Conv2d params
 */
EXPORT void conv2d_depthwise(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int H, int W,
    int KH, int KW,
    int stride, int padding
) {
    int H_out = (H + 2 * padding - KH) / stride + 1;
    int W_out = (W + 2 * padding - KW) / stride + 1;
    
    #ifdef _OPENMP
    #pragma omp parallel for collapse(4)
    #endif
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int h = 0; h < H_out; h++) {
                for (int w = 0; w < W_out; w++) {
                    float sum = bias ? bias[c] : 0.0f;
                    
                    int h_start = h * stride - padding;
                    int w_start = w * stride - padding;
                    
                    for (int kh = 0; kh < KH; kh++) {
                        for (int kw = 0; kw < KW; kw++) {
                            int h_in = h_start + kh;
                            int w_in = w_start + kw;
                            
                            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                int in_idx = ((n * C + c) * H + h_in) * W + w_in;
                                int w_idx = (c * KH + kh) * KW + kw;
                                sum += input[in_idx] * weight[w_idx];
                            }
                        }
                    }
                    
                    int out_idx = ((n * C + c) * H_out + h) * W_out + w;
                    output[out_idx] = sum;
                }
            }
        }
    }
}

/**
 * Pointwise Conv2d (kernel 1x1).
 * 
 * @param input Input tensor [N, C_in, H, W]
 * @param weight Pointwise weight [C_out, C_in, 1, 1]
 * @param bias Bias [C_out] (can be NULL)
 * @param output Output tensor [N, C_out, H, W]
 * @param N, C_in, H, W Input dimensions
 * @param C_out Output channels
 */
EXPORT void conv2d_pointwise(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H, int W,
    int C_out
) {
    #ifdef _OPENMP
    #pragma omp parallel for collapse(4)
    #endif
    for (int n = 0; n < N; n++) {
        for (int c_out = 0; c_out < C_out; c_out++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    float sum = bias ? bias[c_out] : 0.0f;
                    
                    for (int c_in = 0; c_in < C_in; c_in++) {
                        int in_idx = ((n * C_in + c_in) * H + h) * W + w;
                        int w_idx = c_out * C_in + c_in;
                        sum += input[in_idx] * weight[w_idx];
                    }
                    
                    int out_idx = ((n * C_out + c_out) * H + h) * W + w;
                    output[out_idx] = sum;
                }
            }
        }
    }
}

/**
 * Conv2d transpose (deconvolution) - para upsampling.
 * 
 * @param input Input tensor [N, C_in, H, W]
 * @param weight Weight [C_in, C_out, KH, KW]
 * @param bias Bias [C_out] (can be NULL)
 * @param output Output tensor [N, C_out, H_out, W_out]
 * @param N, C_in, H, W Input dimensions
 * @param C_out, KH, KW Output channels, kernel size
 * @param stride, padding Conv2d params
 * @param output_padding Additional padding for output
 */
EXPORT void conv2d_transpose(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int stride, int padding,
    int output_padding
) {
    int H_out = (H - 1) * stride + KH - 2 * padding + output_padding;
    int W_out = (W - 1) * stride + KW - 2 * padding + output_padding;
    
    // Initialize output to zeros
    int out_size = N * C_out * H_out * W_out;
    memset(output, 0, out_size * sizeof(float));
    
    #ifdef _OPENMP
    #pragma omp parallel for collapse(4)
    #endif
    for (int n = 0; n < N; n++) {
        for (int c_in = 0; c_in < C_in; c_in++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    float in_val = input[((n * C_in + c_in) * H + h) * W + w];
                    
                    for (int c_out = 0; c_out < C_out; c_out++) {
                        for (int kh = 0; kh < KH; kh++) {
                            for (int kw = 0; kw < KW; kw++) {
                                int h_out = h * stride + kh;
                                int w_out = w * stride + kw;
                                
                                // Adjust for padding
                                int h_out_adj = h_out - padding;
                                int w_out_adj = w_out - padding;
                                
                                if (h_out_adj >= 0 && h_out_adj < H_out &&
                                    w_out_adj >= 0 && w_out_adj < W_out) {
                                    int out_idx = ((n * C_out + c_out) * H_out + h_out_adj) * W_out + w_out_adj;
                                    int w_idx = ((c_in * C_out + c_out) * KH + kh) * KW + kw;
                                    
                                    #ifdef _OPENMP
                                    #pragma omp atomic
                                    #endif
                                    output[out_idx] += in_val * weight[w_idx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    // Add bias
    if (bias) {
        #ifdef _OPENMP
        #pragma omp parallel for collapse(3)
        #endif
        for (int n = 0; n < N; n++) {
            for (int c_out = 0; c_out < C_out; c_out++) {
                for (int idx = 0; idx < H_out * W_out; idx++) {
                    int out_idx = (n * C_out + c_out) * H_out * W_out + idx;
                    output[out_idx] += bias[c_out];
                }
            }
        }
    }
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_conv2d_version() {
    return "1.0.0";
}

/**
 * Get Conv2d backend info.
 * 
 * @param buffer Output buffer for info string
 * @param buffer_size Size of output buffer
 */
EXPORT void get_conv2d_info(char* buffer, int buffer_size) {
    const char* version = get_conv2d_version();
    
    #ifdef _OPENMP
    const char* omp = "OpenMP enabled";
    #else
    const char* omp = "OpenMP disabled";
    #endif
    
    #ifdef _WIN32
    const char* platform = "Windows";
    #else
    const char* platform = "Linux/Mac";
    #endif
    
    snprintf(buffer, buffer_size, "Conv2d v%s (%s, %s)", version, platform, omp);
}
