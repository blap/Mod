#include "conv.h"
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Conv2d Implementation
// ============================================================================

Conv2dLayer* conv2d_create(int in_channels, int out_channels,
                           int kernel_h, int kernel_w,
                           int stride_h, int stride_w,
                           int padding_h, int padding_w,
                           int use_bias) {
    Conv2dLayer* conv = (Conv2dLayer*)malloc(sizeof(Conv2dLayer));
    if (!conv) return NULL;

    conv->in_channels = in_channels;
    conv->out_channels = out_channels;
    conv->kernel_h = kernel_h;
    conv->kernel_w = kernel_w;
    conv->stride_h = stride_h;
    conv->stride_w = stride_w;
    conv->padding_h = padding_h;
    conv->padding_w = padding_w;

    // Weight: [out_channels, in_channels, kernel_h, kernel_w]
    int w_shape[4] = {out_channels, in_channels, kernel_h, kernel_w};
    conv->weight = tensor_create(4, w_shape);
    if (!conv->weight) {
        free(conv);
        return NULL;
    }

    if (use_bias) {
        int b_shape[1] = {out_channels};
        conv->bias = tensor_create(1, b_shape);
        if (!conv->bias) {
            tensor_free(conv->weight);
            free(conv);
            return NULL;
        }
    } else {
        conv->bias = NULL;
    }

    return conv;
}

void conv2d_free(Conv2dLayer* conv) {
    if (!conv) return;
    tensor_free(conv->weight);
    tensor_free(conv->bias);
    free(conv);
}

/**
 * Compute output spatial dimension.
 */
static int conv2d_output_size(int input_size, int kernel_size, int stride, int padding) {
    return (input_size + 2 * padding - kernel_size) / stride + 1;
}

/**
 * Naive 2D convolution (direct implementation, not im2col).
 * This is simpler but less efficient than im2col+GEMM.
 * For production, consider im2col transformation.
 */
void conv2d_forward(const Conv2dLayer* conv, const Tensor* input, Tensor* output) {
    if (!conv || !input || !output) return;

    int batch = input->shape[0];
    int in_c = input->shape[1];
    int in_h = input->shape[2];
    int in_w = input->shape[3];

    int out_c = conv->out_channels;
    int out_h = conv2d_output_size(in_h, conv->kernel_h, conv->stride_h, conv->padding_h);
    int out_w = conv2d_output_size(in_w, conv->kernel_w, conv->stride_w, conv->padding_w);

    tensor_zero(output);

    // For each batch
    for (int n = 0; n < batch; n++) {
        // For each output channel
        for (int oc = 0; oc < out_c; oc++) {
            // Add bias if present
            if (conv->bias) {
                bf16 bias_val = conv->bias->data[oc];
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        int out_idx = ((n * out_c + oc) * out_h + oh) * out_w + ow;
                        output->data[out_idx] = bias_val;
                    }
                }
            }

            // For each input channel
            for (int ic = 0; ic < in_c; ic++) {
                // For each kernel position
                for (int kh = 0; kh < conv->kernel_h; kh++) {
                    for (int kw = 0; kw < conv->kernel_w; kw++) {
                        // Get weight value
                        int w_idx = ((oc * in_c + ic) * conv->kernel_h + kh) * conv->kernel_w + kw;
                        bf16 w_val = conv->weight->data[w_idx];

                        // Apply convolution
                        for (int oh = 0; oh < out_h; oh++) {
                            for (int ow = 0; ow < out_w; ow++) {
                                // Input position with stride and padding
                                int ih = oh * conv->stride_h - conv->padding_h + kh;
                                int iw = ow * conv->stride_w - conv->padding_w + kw;

                                // Skip if outside input bounds (padding region)
                                if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                                    continue;
                                }

                                int in_idx = ((n * in_c + ic) * in_h + ih) * in_w + iw;
                                int out_idx = ((n * out_c + oc) * out_h + oh) * out_w + ow;

                                // Multiply and accumulate (in fp32 for precision)
                                float in_val = bf16_to_fp32(input->data[in_idx]);
                                float w_val_f = bf16_to_fp32(w_val);
                                float out_val = bf16_to_fp32(output->data[out_idx]);
                                output->data[out_idx] = bf16_from_fp32(out_val + in_val * w_val_f);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Conv3d Implementation
// ============================================================================

Conv3dLayer* conv3d_create(int in_channels, int out_channels,
                           int kernel_t, int kernel_h, int kernel_w,
                           int stride_t, int stride_h, int stride_w,
                           int padding_t, int padding_h, int padding_w,
                           int use_bias) {
    Conv3dLayer* conv = (Conv3dLayer*)malloc(sizeof(Conv3dLayer));
    if (!conv) return NULL;

    conv->in_channels = in_channels;
    conv->out_channels = out_channels;
    conv->kernel_t = kernel_t;
    conv->kernel_h = kernel_h;
    conv->kernel_w = kernel_w;
    conv->stride_t = stride_t;
    conv->stride_h = stride_h;
    conv->stride_w = stride_w;
    conv->padding_t = padding_t;
    conv->padding_h = padding_h;
    conv->padding_w = padding_w;

    // Weight: [out_channels, in_channels, kernel_t, kernel_h, kernel_w]
    int w_shape[5] = {out_channels, in_channels, kernel_t, kernel_h, kernel_w};
    conv->weight = tensor_create(5, w_shape);
    if (!conv->weight) {
        free(conv);
        return NULL;
    }

    if (use_bias) {
        int b_shape[1] = {out_channels};
        conv->bias = tensor_create(1, b_shape);
        if (!conv->bias) {
            tensor_free(conv->weight);
            free(conv);
            return NULL;
        }
    } else {
        conv->bias = NULL;
    }

    return conv;
}

void conv3d_free(Conv3dLayer* conv) {
    if (!conv) return;
    tensor_free(conv->weight);
    tensor_free(conv->bias);
    free(conv);
}

/**
 * Compute output dimension for 3D.
 */
static int conv3d_output_size(int input_size, int kernel_size, int stride, int padding) {
    return (input_size + 2 * padding - kernel_size) / stride + 1;
}

/**
 * Naive 3D convolution.
 */
void conv3d_forward(const Conv3dLayer* conv, const Tensor* input, Tensor* output) {
    if (!conv || !input || !output) return;

    int batch = input->shape[0];
    int in_c = input->shape[1];
    int in_t = input->shape[2];
    int in_h = input->shape[3];
    int in_w = input->shape[4];

    int out_c = conv->out_channels;
    int out_t = conv3d_output_size(in_t, conv->kernel_t, conv->stride_t, conv->padding_t);
    int out_h = conv3d_output_size(in_h, conv->kernel_h, conv->stride_h, conv->padding_h);
    int out_w = conv3d_output_size(in_w, conv->kernel_w, conv->stride_w, conv->padding_w);

    /* Debug: check input and weights for NaN */
    {
        int nan_input = 0, nan_weight = 0;
        for (int i = 0; i < 100 && i < (int)input->size; i++) {
            float v = bf16_to_fp32(input->data[i]);
            if (v != v) { nan_input = 1; break; }
        }
        for (int i = 0; i < 100 && i < (int)conv->weight->size; i++) {
            float v = bf16_to_fp32(conv->weight->data[i]);
            if (v != v) { nan_weight = 1; break; }
        }
        if (nan_input || nan_weight) {
            fprintf(stderr, "[conv3d] NaN detected: input_nan=%d, weight_nan=%d, shape=[%d,%d,%d,%d,%d] -> [%d,%d,%d,%d,%d]\n",
                    nan_input, nan_weight, batch, in_c, in_t, in_h, in_w, batch, out_c, out_t, out_h, out_w);
        }
    }

    tensor_zero(output);

    // For each batch
    for (int n = 0; n < batch; n++) {
        // For each output channel
        for (int oc = 0; oc < out_c; oc++) {
            // For each output position
            for (int ot = 0; ot < out_t; ot++) {
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        /* Accumulate in fp32 to avoid bf16 overflow */
                        float acc = 0.0f;
                        
                        // Add bias if present
                        if (conv->bias) {
                            acc = bf16_to_fp32(conv->bias->data[oc]);
                        }
                        
                        // For each input channel
                        for (int ic = 0; ic < in_c; ic++) {
                            // For each kernel position
                            for (int kt = 0; kt < conv->kernel_t; kt++) {
                                for (int kh = 0; kh < conv->kernel_h; kh++) {
                                    for (int kw = 0; kw < conv->kernel_w; kw++) {
                                        // Input position with stride and padding
                                        int it = ot * conv->stride_t - conv->padding_t + kt;
                                        int ih = oh * conv->stride_h - conv->padding_h + kh;
                                        int iw = ow * conv->stride_w - conv->padding_w + kw;

                                        // Skip if outside input bounds
                                        if (it < 0 || it >= in_t || ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                                            continue;
                                        }

                                        int in_idx = (((n * in_c + ic) * in_t + it) * in_h + ih) * in_w + iw;
                                        
                                        // Get weight value
                                        int w_idx = (((oc * in_c + ic) * conv->kernel_t + kt) * conv->kernel_h + kh) * conv->kernel_w + kw;
                                        
                                        /* Accumulate in fp32 */
                                        float in_val = bf16_to_fp32(input->data[in_idx]);
                                        float w_val = bf16_to_fp32(conv->weight->data[w_idx]);
                                        acc += in_val * w_val;
                                    }
                                }
                            }
                        }
                        
                        /* Convert final result to bf16 */
                        int out_idx = (((n * out_c + oc) * out_t + ot) * out_h + oh) * out_w + ow;
                        output->data[out_idx] = bf16_from_fp32(acc);
                    }
                }
            }
        }
    }
}
