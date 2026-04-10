#include "decoder_layer.h"
#include "../core/bfloat16.h"
#include "../math/layernorm.h"
#include "../math/elementwise.h"
#include "../math/softmax.h"
#include "../math/matmul.h"
#include "../nn/attention.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

TextDecoderLayer* decoder_layer_create(int hidden_size, int num_heads, int num_kv_heads,
                                        int intermediate_size, float rms_norm_eps) {
    TextDecoderLayer* layer = (TextDecoderLayer*)calloc(1, sizeof(TextDecoderLayer));
    if (!layer) return NULL;

    layer->hidden_size = hidden_size;
    layer->num_heads = num_heads;
    layer->num_kv_heads = num_kv_heads;
    layer->head_dim = hidden_size / num_heads;
    layer->intermediate_size = intermediate_size;
    layer->rms_norm_eps = rms_norm_eps;

    /* GQA projections */
    layer->q_proj = linear_create(hidden_size, hidden_size, 0);       /* no bias */
    layer->k_proj = linear_create(hidden_size, num_kv_heads * layer->head_dim, 0);
    layer->v_proj = linear_create(hidden_size, num_kv_heads * layer->head_dim, 0);
    layer->o_proj = linear_create(hidden_size, hidden_size, 0);
    /* SwiGLU MLP: fused gate+up -> intermediate_size * 2 */
    layer->gate_up_proj = linear_create(hidden_size, intermediate_size * 2, 0);
    layer->down_proj = linear_create(intermediate_size, hidden_size, 0);

    /* 4 RMSNorm weights */
    layer->input_layernorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    layer->post_self_attn_layernorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    layer->post_attention_layernorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    layer->post_mlp_layernorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));

    if (!layer->q_proj || !layer->k_proj || !layer->v_proj || !layer->o_proj ||
        !layer->gate_up_proj || !layer->down_proj ||
        !layer->input_layernorm_weight || !layer->post_self_attn_layernorm_weight ||
        !layer->post_attention_layernorm_weight || !layer->post_mlp_layernorm_weight) {
        decoder_layer_free(layer);
        return NULL;
    }

    /* Init to 1.0 */
    for (int i = 0; i < hidden_size; i++) {
        bf16 one = bf16_from_fp32(1.0f);
        layer->input_layernorm_weight[i] = one;
        layer->post_self_attn_layernorm_weight[i] = one;
        layer->post_attention_layernorm_weight[i] = one;
        layer->post_mlp_layernorm_weight[i] = one;
    }

    return layer;
}

void decoder_layer_forward(const TextDecoderLayer* layer, const Tensor* hidden_states,
                           const Tensor* attention_mask, const int* position_ids,
                           int seq_len, Tensor* out) {
    int hs = layer->hidden_size;
    int num_heads = layer->num_heads;
    int num_kv_heads = layer->num_kv_heads;
    int head_dim = layer->head_dim;
    int isz = layer->intermediate_size;
    float eps = layer->rms_norm_eps;

    (void)attention_mask;
    (void)position_ids;

    /* 1. RMSNorm (input_layernorm) */
    bf16* normed = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
    if (!normed) return;
    rmsnorm_batch(normed, hidden_states->data, layer->input_layernorm_weight, seq_len, hs, eps);

    /* 2. Q, K, V projections */
    int q_shape[] = {seq_len, hs};
    int kv_shape_arr[] = {seq_len, num_kv_heads * head_dim};
    Tensor* q = tensor_create(2, q_shape);
    Tensor* k = tensor_create(2, kv_shape_arr);
    Tensor* v = tensor_create(2, kv_shape_arr);
    if (!q || !k || !v) {
        free(normed); tensor_free(q); tensor_free(k); tensor_free(v); return;
    }

    Tensor normed_tensor;
    normed_tensor.data = normed;
    normed_tensor.shape = (int[]){seq_len, hs};
    normed_tensor.ndim = 2;
    normed_tensor.size = (size_t)seq_len * hs;
    normed_tensor.owns_data = 0;
    normed_tensor.strides = NULL;

    linear_forward(layer->q_proj, &normed_tensor, q);
    linear_forward(layer->k_proj, &normed_tensor, k);
    linear_forward(layer->v_proj, &normed_tensor, v);

    /* 3. Reshape Q para [seq_len, num_heads, head_dim] */
    int q_3d_shape[] = {seq_len, num_heads, head_dim};
    Tensor* q_3d_t = tensor_create(3, q_3d_shape);
    if (q_3d_t) memcpy(q_3d_t->data, q->data, q->size * sizeof(bf16));

    /* Reshape K,V para [seq_len, num_kv_heads, head_dim] */
    int kv_3d_shape[] = {seq_len, num_kv_heads, head_dim};
    Tensor* k_3d_t = tensor_create(3, kv_3d_shape);
    Tensor* v_3d_t = tensor_create(3, kv_3d_shape);
    if (k_3d_t) memcpy(k_3d_t->data, k->data, k->size * sizeof(bf16));
    if (v_3d_t) memcpy(v_3d_t->data, v->data, v->size * sizeof(bf16));

    /* 4. GQA: reshape para [1, heads, seq, head_dim] para attention */
    int q_attn_shape[] = {1, num_heads, seq_len, head_dim};
    int kv_attn_shape[] = {1, num_kv_heads, seq_len, head_dim};
    Tensor* q_attn = tensor_create(4, q_attn_shape);
    Tensor* k_attn = tensor_create(4, kv_attn_shape);
    Tensor* v_attn = tensor_create(4, kv_attn_shape);
    Tensor* attn_out = tensor_create(4, q_attn_shape);

    if (q_attn && q_3d_t) memcpy(q_attn->data, q_3d_t->data, q_3d_t->size * sizeof(bf16));
    if (k_attn && k_3d_t) memcpy(k_attn->data, k_3d_t->data, k_3d_t->size * sizeof(bf16));
    if (v_attn && v_3d_t) memcpy(v_attn->data, v_3d_t->data, v_3d_t->size * sizeof(bf16));

    float scale = 1.0f / sqrtf((float)head_dim);
    if (q_attn && k_attn && v_attn && attn_out) {
        gqa_forward(q_attn, k_attn, v_attn, attn_out, num_heads, num_kv_heads, scale, 1 /* causal */);
    }

    /* 5. Flatten attn_out para [seq_len, hs] */
    bf16* attn_flat = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
    if (attn_flat && attn_out) {
        memcpy(attn_flat, attn_out->data, (size_t)seq_len * hs * sizeof(bf16));
    }
    Tensor attn_flat_t;
    attn_flat_t.data = attn_flat;
    attn_flat_t.shape = (int[]){seq_len, hs};
    attn_flat_t.ndim = 2;
    attn_flat_t.size = (size_t)seq_len * hs;
    attn_flat_t.owns_data = 0;
    attn_flat_t.strides = NULL;

    /* 6. O projection */
    Tensor* o_proj_out = tensor_create(2, (int[]){seq_len, hs});
    if (o_proj_out) linear_forward(layer->o_proj, &attn_flat_t, o_proj_out);

    /* 7. Residual 1: out = hidden_states + o_proj */
    for (size_t i = 0; i < (size_t)seq_len * hs; i++) {
        out->data[i] = o_proj_out ? bf16_add(hidden_states->data[i], o_proj_out->data[i])
                                   : hidden_states->data[i];
    }

    /* 8. RMSNorm (post_self_attn_layernorm) */
    bf16* normed2 = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
    if (!normed2) {
        free(normed); free(attn_flat);
        tensor_free(q); tensor_free(k); tensor_free(v);
        tensor_free(q_3d_t); tensor_free(k_3d_t); tensor_free(v_3d_t);
        tensor_free(q_attn); tensor_free(k_attn); tensor_free(v_attn);
        tensor_free(attn_out); tensor_free(o_proj_out);
        return;
    }
    rmsnorm_batch(normed2, out->data, layer->post_self_attn_layernorm_weight, seq_len, hs, eps);

    /* 9. SwiGLU MLP: gate_up -> split -> SiLU(gate)*up -> down */
    Tensor normed2_t;
    normed2_t.data = normed2;
    normed2_t.shape = (int[]){seq_len, hs};
    normed2_t.ndim = 2;
    normed2_t.size = (size_t)seq_len * hs;
    normed2_t.owns_data = 0;
    normed2_t.strides = NULL;

    Tensor* gate_up = tensor_create(2, (int[]){seq_len, isz * 2});
    if (gate_up) linear_forward(layer->gate_up_proj, &normed2_t, gate_up);

    /* Split gate e up */
    bf16* gate = (bf16*)calloc((size_t)seq_len * isz, sizeof(bf16));
    bf16* up = (bf16*)calloc((size_t)seq_len * isz, sizeof(bf16));
    if (gate && up && gate_up) {
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < isz; j++) {
                gate[i * isz + j] = gate_up->data[i * (isz * 2) + j];
                up[i * isz + j] = gate_up->data[i * (isz * 2) + isz + j];
            }
        }
    }

    /* SiLU(gate) * up */
    if (gate) bf16_silu_batch(gate, gate, (size_t)seq_len * isz);
    if (up && gate) bf16_mul_binary(up, gate, up, (size_t)seq_len * isz);

    /* Down projection */
    Tensor up_t;
    up_t.data = up;
    up_t.shape = (int[]){seq_len, isz};
    up_t.ndim = 2;
    up_t.size = (size_t)seq_len * isz;
    up_t.owns_data = 0;
    up_t.strides = NULL;

    Tensor* mlp_out = tensor_create(2, (int[]){seq_len, hs});
    if (mlp_out) linear_forward(layer->down_proj, &up_t, mlp_out);

    /* 10. Residual 2: out = out + mlp_out */
    for (size_t i = 0; i < (size_t)seq_len * hs; i++) {
        bf16 mlp_val = mlp_out ? mlp_out->data[i] : bf16_from_fp32(0.0f);
        out->data[i] = bf16_add(out->data[i], mlp_val);
    }

    /* Cleanup */
    free(normed); free(attn_flat); free(normed2); free(gate); free(up);
    tensor_free(q); tensor_free(k); tensor_free(v);
    tensor_free(q_3d_t); tensor_free(k_3d_t); tensor_free(v_3d_t);
    tensor_free(q_attn); tensor_free(k_attn); tensor_free(v_attn);
    tensor_free(attn_out); tensor_free(o_proj_out);
    tensor_free(gate_up); tensor_free(mlp_out);
}

void decoder_layer_free(TextDecoderLayer* layer) {
    if (!layer) return;
    linear_free(layer->q_proj);
    linear_free(layer->k_proj);
    linear_free(layer->v_proj);
    linear_free(layer->o_proj);
    linear_free(layer->gate_up_proj);
    linear_free(layer->down_proj);
    free(layer->input_layernorm_weight);
    free(layer->post_self_attn_layernorm_weight);
    free(layer->post_attention_layernorm_weight);
    free(layer->post_mlp_layernorm_weight);
    free(layer);
}
