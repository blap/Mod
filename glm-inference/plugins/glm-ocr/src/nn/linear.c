#include "linear.h"
#include <stdlib.h>
#include <string.h>

LinearLayer* linear_create(int in_features, int out_features, int use_bias) {
    LinearLayer* layer = (LinearLayer*)malloc(sizeof(LinearLayer));
    if (!layer) return NULL;

    layer->in_features = in_features;
    layer->out_features = out_features;

    // Weight: [out_features, in_features]
    int w_shape[2] = {out_features, in_features};
    layer->weight = tensor_create(2, w_shape);
    if (!layer->weight) {
        free(layer);
        return NULL;
    }

    // Bias: [out_features] or NULL
    if (use_bias) {
        int b_shape[1] = {out_features};
        layer->bias = tensor_create(1, b_shape);
        if (!layer->bias) {
            tensor_free(layer->weight);
            free(layer);
            return NULL;
        }
    } else {
        layer->bias = NULL;
    }

    return layer;
}

void linear_free(LinearLayer* layer) {
    if (!layer) return;
    tensor_free(layer->weight);
    tensor_free(layer->bias);
    free(layer);
}

void linear_forward(const LinearLayer* layer, const Tensor* input, Tensor* output) {
    if (!layer || !input || !output) return;

    int batch = input->shape[0];
    int in_features = layer->in_features;
    int out_features = layer->out_features;

    // output = input @ weight^T
    // input: [batch, in_features]
    // weight: [out_features, in_features]
    // output: [batch, out_features]
    matmul_nt(output->data, input->data, layer->weight->data, batch, out_features, in_features);

    // Add bias if present: output[i,j] += bias[j]
    if (layer->bias) {
        matmul_add_bias(output->data, output->data, layer->bias->data, batch, out_features);
    }
}

void linear_load_weights(LinearLayer* layer, const bf16* weight_data, const bf16* bias_data) {
    if (!layer) return;

    // Copy weight data
    size_t weight_size = (size_t)layer->out_features * layer->in_features;
    memcpy(layer->weight->data, weight_data, weight_size * sizeof(bf16));

    // Copy bias data if present
    if (layer->bias && bias_data) {
        memcpy(layer->bias->data, bias_data, (size_t)layer->out_features * sizeof(bf16));
    }
}
