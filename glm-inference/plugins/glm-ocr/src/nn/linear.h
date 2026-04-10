#ifndef LINEAR_H
#define LINEAR_H

#include "../core/tensor.h"
#include "../math/matmul.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Linear layer (fully connected): y = xW + b
 *
 * Input:  [batch, in_features]
 * Weight: [out_features, in_features]
 * Bias:   [out_features] or NULL
 * Output: [batch, out_features]
 */
typedef struct {
    Tensor* weight;    // [out_features, in_features]
    Tensor* bias;      // [out_features] or NULL
    int in_features;
    int out_features;
} LinearLayer;

/**
 * Create a new linear layer with allocated weights.
 * Weights are zero-initialized (caller should load actual values).
 *
 * @param in_features Number of input features
 * @param out_features Number of output features
 * @param use_bias If 1, allocate bias tensor
 * @return Newly allocated LinearLayer, or NULL on failure
 */
LinearLayer* linear_create(int in_features, int out_features, int use_bias);

/**
 * Free linear layer and its tensors.
 */
void linear_free(LinearLayer* layer);

/**
 * Forward pass: output = input @ weight^T + bias
 *
 * @param layer Linear layer
 * @param input Input tensor [batch, in_features]
 * @param output Output tensor [batch, out_features] (pre-allocated)
 */
void linear_forward(const LinearLayer* layer, const Tensor* input, Tensor* output);

/**
 * Load weights from raw bf16 arrays.
 *
 * @param layer Linear layer
 * @param weight_data Weight array [out_features * in_features]
 * @param bias_data Bias array [out_features] or NULL if no bias
 */
void linear_load_weights(LinearLayer* layer, const bf16* weight_data, const bf16* bias_data);

#ifdef __cplusplus
}
#endif

#endif // LINEAR_H
