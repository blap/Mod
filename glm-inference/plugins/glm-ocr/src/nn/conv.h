#ifndef CONV_H
#define CONV_H

#include "../core/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * 2D Convolution layer.
 *
 * Uses im2col + GEMM approach for efficiency:
 * 1. Extract patches from input (im2col)
 * 2. Perform matrix multiplication
 * 3. Add bias
 *
 * Input:  [batch, in_channels, H, W]
 * Weight: [out_channels, in_channels, kernel_h, kernel_w]
 * Bias:   [out_channels] or NULL
 * Output: [batch, out_channels, H_out, W_out]
 */
typedef struct {
    Tensor* weight;   // [out_channels, in_channels, kernel_h, kernel_w]
    Tensor* bias;     // [out_channels] or NULL
    int in_channels, out_channels;
    int kernel_h, kernel_w;
    int stride_h, stride_w;
    int padding_h, padding_w;
} Conv2dLayer;

/**
 * 3D Convolution layer (for vision patch embedding).
 *
 * Input:  [batch, in_channels, T, H, W]
 * Weight: [out_channels, in_channels, kernel_t, kernel_h, kernel_w]
 * Output: [batch, out_channels, T_out, H_out, W_out]
 */
typedef struct {
    Tensor* weight;   // [out_channels, in_channels, kernel_t, kernel_h, kernel_w]
    Tensor* bias;     // [out_channels] or NULL
    int in_channels, out_channels;
    int kernel_t, kernel_h, kernel_w;
    int stride_t, stride_h, stride_w;
    int padding_t, padding_h, padding_w;
} Conv3dLayer;

/**
 * Create a 2D convolution layer.
 */
Conv2dLayer* conv2d_create(int in_channels, int out_channels,
                           int kernel_h, int kernel_w,
                           int stride_h, int stride_w,
                           int padding_h, int padding_w,
                           int use_bias);

/**
 * Free 2D convolution layer.
 */
void conv2d_free(Conv2dLayer* conv);

/**
 * Forward pass for 2D convolution.
 *
 * @param conv Conv2d layer
 * @param input Input tensor [batch, in_channels, H, W]
 * @param output Output tensor [batch, out_channels, H_out, W_out] (pre-allocated)
 */
void conv2d_forward(const Conv2dLayer* conv, const Tensor* input, Tensor* output);

/**
 * Create a 3D convolution layer.
 */
Conv3dLayer* conv3d_create(int in_channels, int out_channels,
                           int kernel_t, int kernel_h, int kernel_w,
                           int stride_t, int stride_h, int stride_w,
                           int padding_t, int padding_h, int padding_w,
                           int use_bias);

/**
 * Free 3D convolution layer.
 */
void conv3d_free(Conv3dLayer* conv);

/**
 * Forward pass for 3D convolution.
 *
 * @param conv Conv3d layer
 * @param input Input tensor [batch, in_channels, T, H, W]
 * @param output Output tensor [batch, out_channels, T_out, H_out, W_out] (pre-allocated)
 */
void conv3d_forward(const Conv3dLayer* conv, const Tensor* input, Tensor* output);

#ifdef __cplusplus
}
#endif

#endif // CONV_H
