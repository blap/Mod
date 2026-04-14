#include "decoder_layer.h"
#include "../core/bfloat16.h"
#include "../math/layernorm.h"
#include "../math/elementwise.h"
#include "../math/softmax.h"
#include "../math/matmul.h"
#include "../nn/attention.h"
#include "../nn/rope.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <intrin.h>
#endif

TextDecoderLayer* decoder_layer_create(int hidden_size, int num_heads, int num_kv_heads,
                                        int head_dim, int intermediate_size, float rms_norm_eps) {
    TextDecoderLayer* layer = (TextDecoderLayer*)calloc(1, sizeof(TextDecoderLayer));
    if (!layer) return NULL;

    layer->hidden_size = hidden_size;
    layer->num_heads = num_heads;
    layer->num_kv_heads = num_kv_heads;
    layer->head_dim = head_dim;
    layer->intermediate_size = intermediate_size;
    layer->rms_norm_eps = rms_norm_eps;

    /* GQA projections: Q/K/V output sizes based on actual head_dim */
    int q_out = num_heads * head_dim;       /* 16 * 128 = 2048 */
    int kv_out = num_kv_heads * head_dim;   /* 8 * 128 = 1024 */
    layer->q_proj = linear_create(hidden_size, q_out, 0);       /* hidden_size -> q_out */
    layer->k_proj = linear_create(hidden_size, kv_out, 0);      /* hidden_size -> kv_out */
    layer->v_proj = linear_create(hidden_size, kv_out, 0);      /* hidden_size -> kv_out */
    layer->o_proj = linear_create(q_out, hidden_size, 0);       /* q_out -> hidden_size */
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
                           int seq_len, Tensor* out, KVCache* kv_cache, int layer_idx, int is_incremental) {
    int hs = layer->hidden_size;
    int num_heads = layer->num_heads;
    int num_kv_heads = layer->num_kv_heads;
    int head_dim = layer->head_dim;
    int isz = layer->intermediate_size;
    float eps = layer->rms_norm_eps;
    int q_out = num_heads * head_dim;
    int kv_out = num_kv_heads * head_dim;

    (void)attention_mask;

    /* Determine if we're in incremental mode */
    int use_cache = (kv_cache != NULL && is_incremental && layer_idx >= 0);
    int cache_len = use_cache ? kv_cache->current_len : 0;
    (void)layer_idx; /* used only for cache logic above */

    /* 1. RMSNorm (input_layernorm) */
    bf16* normed = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
    if (!normed) return;
    rmsnorm_batch(normed, hidden_states->data, layer->input_layernorm_weight, seq_len, hs, eps);

    /* 2. Q, K, V projections */
    int q_shape[] = {seq_len, q_out};
    int kv_shape_arr[] = {seq_len, kv_out};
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

    /* Memory barrier to ensure all writes are visible before RoPE */
    _ReadWriteBarrier();

    /* Force compiler to not optimize away intermediate results */
    volatile float q_check = bf16_to_fp32(q->data[0]);
    (void)q_check;

    /* 2b. Apply M-RoPE to Q and K */
    /* M-RoPE: split head_dim into 3 sections using different position axes */
    /* position_ids layout: [seq_len, 3] = [temporal, height, width] */
    /* If position_ids is NULL, fall back to sequential positions [s, s, s] */
    {
        /* Scale M-RoPE sections to fit within head_dim/2 */
        int max_rope = head_dim / 2;
        int ref_section[3] = {16, 24, 24};  /* GLM-OCR config for head_dim=128 */
        int ref_total = ref_section[0] + ref_section[1] + ref_section[2];  /* 64 */

        int mrope_section[3];
        if (max_rope >= ref_total) {
            /* Full sections for head_dim >= 128 */
            mrope_section[0] = ref_section[0];
            mrope_section[1] = ref_section[1];
            mrope_section[2] = ref_section[2];
        } else {
            /* Scale proportionally for smaller head_dim (tests) */
            int t = max_rope * ref_section[0] / ref_total;
            int h = max_rope * ref_section[1] / ref_total;
            int w = max_rope - t - h;  /* Ensure sum = max_rope */
            mrope_section[0] = (t > 0) ? t : 1;
            mrope_section[1] = (h > 0) ? h : 1;
            mrope_section[2] = (w > 0) ? w : 1;
        }
        const float theta = 10000.0f;

        /* Build position_ids[seq_len][3] if not provided */
        int* pos_ids = NULL;
        int pos_ids_storage[3];  /* For incremental mode (seq_len=1) */

        if (position_ids == NULL) {
            /* Fallback: generate sequential 3D positions */
            if (seq_len == 1 && use_cache) {
                /* Incremental: single token at cache_len */
                int pos = cache_len;
                pos_ids_storage[0] = pos;
                pos_ids_storage[1] = pos;
                pos_ids_storage[2] = pos;
                pos_ids = pos_ids_storage;
            } else {
                /* Prefill: allocate temporary storage */
                pos_ids = (int*)calloc((size_t)seq_len * 3, sizeof(int));
                if (pos_ids) {
                    for (int s = 0; s < seq_len; s++) {
                        pos_ids[s * 3 + 0] = s;
                        pos_ids[s * 3 + 1] = s;
                        pos_ids[s * 3 + 2] = s;
                    }
                }
            }
        } else {
            pos_ids = (int*)position_ids;
        }

        /* Apply M-RoPE: Q and K are [seq_len, num_heads, head_dim] after reshape */
        /* But currently q/k are [seq_len, q_out/kv_out] flattened */
        /* We need to apply RoPE on the flattened layout: Q[s, h, d] = q->data[s * q_out + h * head_dim + d] */

        /* Precompute M-RoPE cos/sin tables using global inv_freq */
        int dim_rope = mrope_section[0] + mrope_section[1] + mrope_section[2];  /* 64 */
        float inv_freq[64];
        for (int i = 0; i < dim_rope / 2 && i < 64; i++) {
            inv_freq[i] = powf(theta, -2.0f * (float)i / (float)head_dim);
        }

        int t_start = 0;
        int h_start = mrope_section[0] / 2;       /* 8 */
        int w_start = h_start + mrope_section[1] / 2;  /* 20 */

        int half_t = mrope_section[0] / 2;  /* 8 */
        int half_h = mrope_section[1] / 2;  /* 12 */
        int half_w = mrope_section[2] / 2;  /* 12 */

        /* Apply M-RoPE to Q */
        for (int s = 0; s < seq_len; s++) {
            int pos_t = pos_ids ? pos_ids[s * 3 + 0] : s;
            int pos_h = pos_ids ? pos_ids[s * 3 + 1] : s;
            int pos_w = pos_ids ? pos_ids[s * 3 + 2] : s;

            /* Precompute cos/sin for this position's 3 sections */
            float cos_t[32], sin_t[32], cos_h[32], sin_h[32], cos_w[32], sin_w[32];
            for (int i = 0; i < half_t && i < 32; i++) {
                float val = pos_t * inv_freq[t_start + i];
                cos_t[i] = cosf(val); sin_t[i] = sinf(val);
            }
            for (int i = 0; i < half_h && i < 32; i++) {
                float val = pos_h * inv_freq[h_start + i];
                cos_h[i] = cosf(val); sin_h[i] = sinf(val);
            }
            for (int i = 0; i < half_w && i < 32; i++) {
                float val = pos_w * inv_freq[w_start + i];
                cos_w[i] = cosf(val); sin_w[i] = sinf(val);
            }

            /* Apply to each Q head */
            for (int h = 0; h < num_heads; h++) {
                int base = s * q_out + h * head_dim;
                int offset = 0;
                /* Temporal section */
                for (int i = 0; i < half_t; i++, offset++) {
                    float x0 = bf16_to_fp32(q->data[base + 2*offset]);
                    float x1 = bf16_to_fp32(q->data[base + 2*offset+1]);
                    q->data[base + 2*offset]   = bf16_from_fp32(x0*cos_t[i] - x1*sin_t[i]);
                    q->data[base + 2*offset+1] = bf16_from_fp32(x0*sin_t[i] + x1*cos_t[i]);
                }
                /* Height section */
                for (int i = 0; i < half_h; i++, offset++) {
                    float x0 = bf16_to_fp32(q->data[base + 2*offset]);
                    float x1 = bf16_to_fp32(q->data[base + 2*offset+1]);
                    q->data[base + 2*offset]   = bf16_from_fp32(x0*cos_h[i] - x1*sin_h[i]);
                    q->data[base + 2*offset+1] = bf16_from_fp32(x0*sin_h[i] + x1*cos_h[i]);
                }
                /* Width section */
                for (int i = 0; i < half_w; i++, offset++) {
                    float x0 = bf16_to_fp32(q->data[base + 2*offset]);
                    float x1 = bf16_to_fp32(q->data[base + 2*offset+1]);
                    q->data[base + 2*offset]   = bf16_from_fp32(x0*cos_w[i] - x1*sin_w[i]);
                    q->data[base + 2*offset+1] = bf16_from_fp32(x0*sin_w[i] + x1*cos_w[i]);
                }
            }
        }

        /* Apply M-RoPE to K */
        for (int s = 0; s < seq_len; s++) {
            int pos_t = pos_ids ? pos_ids[s * 3 + 0] : s;
            int pos_h = pos_ids ? pos_ids[s * 3 + 1] : s;
            int pos_w = pos_ids ? pos_ids[s * 3 + 2] : s;

            float cos_t[32], sin_t[32], cos_h[32], sin_h[32], cos_w[32], sin_w[32];
            for (int i = 0; i < half_t && i < 32; i++) {
                float val = pos_t * inv_freq[t_start + i];
                cos_t[i] = cosf(val); sin_t[i] = sinf(val);
            }
            for (int i = 0; i < half_h && i < 32; i++) {
                float val = pos_h * inv_freq[h_start + i];
                cos_h[i] = cosf(val); sin_h[i] = sinf(val);
            }
            for (int i = 0; i < half_w && i < 32; i++) {
                float val = pos_w * inv_freq[w_start + i];
                cos_w[i] = cosf(val); sin_w[i] = sinf(val);
            }

            for (int h = 0; h < num_kv_heads; h++) {
                int base = s * kv_out + h * head_dim;
                int offset = 0;
                for (int i = 0; i < half_t; i++, offset++) {
                    float x0 = bf16_to_fp32(k->data[base + 2*offset]);
                    float x1 = bf16_to_fp32(k->data[base + 2*offset+1]);
                    k->data[base + 2*offset]   = bf16_from_fp32(x0*cos_t[i] - x1*sin_t[i]);
                    k->data[base + 2*offset+1] = bf16_from_fp32(x0*sin_t[i] + x1*cos_t[i]);
                }
                for (int i = 0; i < half_h; i++, offset++) {
                    float x0 = bf16_to_fp32(k->data[base + 2*offset]);
                    float x1 = bf16_to_fp32(k->data[base + 2*offset+1]);
                    k->data[base + 2*offset]   = bf16_from_fp32(x0*cos_h[i] - x1*sin_h[i]);
                    k->data[base + 2*offset+1] = bf16_from_fp32(x0*sin_h[i] + x1*cos_h[i]);
                }
                for (int i = 0; i < half_w; i++, offset++) {
                    float x0 = bf16_to_fp32(k->data[base + 2*offset]);
                    float x1 = bf16_to_fp32(k->data[base + 2*offset+1]);
                    k->data[base + 2*offset]   = bf16_from_fp32(x0*cos_w[i] - x1*sin_w[i]);
                    k->data[base + 2*offset+1] = bf16_from_fp32(x0*sin_w[i] + x1*cos_w[i]);
                }
            }
        }

        /* Free temporary position storage if we allocated it */
        if (position_ids == NULL && pos_ids != pos_ids_storage) {
            free(pos_ids);
        }
    }

    /* 3. Populate KV cache (both prefill and incremental) */
    if (kv_cache != NULL && layer_idx >= 0) {
        if (use_cache) {
            /* Incremental: single token at cache_len position */
            kv_cache_append(kv_cache, layer_idx, k->data, v->data, cache_len);
        } else if (!is_incremental) {
            /* Prefill: append all tokens one by one */
            int kv_stride = num_kv_heads * head_dim;
            for (int s = 0; s < seq_len; s++) {
                kv_cache_append(kv_cache, layer_idx,
                               &k->data[s * kv_stride],
                               &v->data[s * kv_stride], s);
            }
        }
    }

    /* 4. Reshape Q para [seq_len, num_heads, head_dim] */
    int q_3d_shape[] = {seq_len, num_heads, head_dim};
    Tensor* q_3d_t = tensor_create(3, q_3d_shape);
    if (q_3d_t) memcpy(q_3d_t->data, q->data, q->size * sizeof(bf16));

    /* Reshape K,V para [seq_len, num_kv_heads, head_dim] */
    int kv_3d_shape[] = {seq_len, num_kv_heads, head_dim};
    Tensor* k_3d_t = tensor_create(3, kv_3d_shape);
    Tensor* v_3d_t = tensor_create(3, kv_3d_shape);
    if (k_3d_t) memcpy(k_3d_t->data, k->data, k->size * sizeof(bf16));
    if (v_3d_t) memcpy(v_3d_t->data, v->data, v->size * sizeof(bf16));

    /* 5. GQA: reshape para attention shape */
    int q_attn_shape[] = {1, num_heads, seq_len, head_dim};
    int kv_attn_shape[] = {1, num_kv_heads, seq_len, head_dim};

    if (use_cache) {
        /* Incremental: Q is [1, heads, 1, head_dim], K/V are from cache [1, kv_heads, cache_len+1, head_dim] */
        /* For incremental, we need to build K/V tensors from cache that include the new token */
        const Tensor* k_cached = kv_cache_get_k(kv_cache, layer_idx);
        const Tensor* v_cached = kv_cache_get_v(kv_cache, layer_idx);

        /* K/V from cache: [cache_len+1, num_kv_heads, head_dim] -> we need [1, num_kv_heads, cache_len+1, head_dim] */
        int new_seq_len = cache_len + 1;  /* includes the just-appended token */
        int cache_kv_size = (size_t)new_seq_len * num_kv_heads * head_dim;
        bf16* k_full = (bf16*)calloc(cache_kv_size, sizeof(bf16));
        bf16* v_full = (bf16*)calloc(cache_kv_size, sizeof(bf16));

        if (k_cached && k_full) {
            /* Copy K from cache: shape is [max_seq, num_kv_heads, head_dim] */
            int kv_stride = num_kv_heads * head_dim;
            for (int t = 0; t < new_seq_len; t++) {
                memcpy(&k_full[t * kv_stride], &k_cached->data[t * kv_stride],
                       kv_stride * sizeof(bf16));
            }
        }
        if (v_cached && v_full) {
            int kv_stride = num_kv_heads * head_dim;
            for (int t = 0; t < new_seq_len; t++) {
                memcpy(&v_full[t * kv_stride], &v_cached->data[t * kv_stride],
                       kv_stride * sizeof(bf16));
            }
        }

        /* Q: [1, num_heads, 1, head_dim] */
        Tensor* q_attn = tensor_create(4, q_attn_shape);
        /* K/V: [1, num_kv_heads, new_seq_len, head_dim] */
        int kv_attn_shape_cached[] = {1, num_kv_heads, new_seq_len, head_dim};
        Tensor* k_attn = tensor_create(4, kv_attn_shape_cached);
        Tensor* v_attn = tensor_create(4, kv_attn_shape_cached);
        Tensor* attn_out = tensor_create(4, q_attn_shape);  /* [1, num_heads, 1, head_dim] */

        if (q_attn && q_3d_t) memcpy(q_attn->data, q_3d_t->data, q_3d_t->size * sizeof(bf16));
        if (k_attn && k_full) memcpy(k_attn->data, k_full, k_attn->size * sizeof(bf16));
        if (v_attn && v_full) memcpy(v_attn->data, v_full, v_attn->size * sizeof(bf16));

        float scale = 1.0f / sqrtf((float)head_dim);
        /* For incremental mode, disable causal mask since we're only processing
         * one token that should attend to all cached tokens */
        int causal_mask = (seq_len > 1) ? 1 : 0;
        if (q_attn && k_attn && v_attn && attn_out) {
            gqa_forward(q_attn, k_attn, v_attn, attn_out, num_heads, num_kv_heads, scale, causal_mask);
        }

        /* Flatten attn_out para [seq_len, q_out] (seq_len=1, q_out=num_heads*head_dim) */
        int attn_out_size = seq_len * num_heads * head_dim;  /* 1 * 16 * 128 = 2048 */
        bf16* attn_flat = (bf16*)calloc(attn_out_size, sizeof(bf16));
        if (attn_flat && attn_out) {
            memcpy(attn_flat, attn_out->data, attn_out_size * sizeof(bf16));
        }

        free(k_full);
        free(v_full);
        tensor_free(q_attn);
        tensor_free(k_attn);
        tensor_free(v_attn);
        tensor_free(attn_out);

        /* Continue with O projection using attn_flat */
        /* attn_flat is [1, num_heads * head_dim] = [1, 2048] */
        Tensor attn_flat_t;
        attn_flat_t.data = attn_flat;
        attn_flat_t.shape = (int[]){seq_len, num_heads * head_dim};
        attn_flat_t.ndim = 2;
        attn_flat_t.size = attn_out_size;
        attn_flat_t.owns_data = 0;
        attn_flat_t.strides = NULL;

        Tensor* o_proj_out = tensor_create(2, (int[]){seq_len, hs});
        if (o_proj_out) linear_forward(layer->o_proj, &attn_flat_t, o_proj_out);

        /* Residual 1: out = hidden_states + o_proj */
        for (size_t i = 0; i < (size_t)seq_len * hs; i++) {
            out->data[i] = o_proj_out ? bf16_add(hidden_states->data[i], o_proj_out->data[i])
                                       : hidden_states->data[i];
        }

        /* Continue with MLP... */
        bf16* normed2 = (bf16*)calloc((size_t)seq_len * hs, sizeof(bf16));
        if (!normed2) {
            free(normed); free(attn_flat);
            tensor_free(q); tensor_free(k); tensor_free(v);
            tensor_free(q_3d_t); tensor_free(k_3d_t); tensor_free(v_3d_t);
            tensor_free(o_proj_out);
            return;
        }
        rmsnorm_batch(normed2, out->data, layer->post_self_attn_layernorm_weight, seq_len, hs, eps);

        Tensor normed2_t;
        normed2_t.data = normed2;
        normed2_t.shape = (int[]){seq_len, hs};
        normed2_t.ndim = 2;
        normed2_t.size = (size_t)seq_len * hs;
        normed2_t.owns_data = 0;
        normed2_t.strides = NULL;

        Tensor* gate_up = tensor_create(2, (int[]){seq_len, isz * 2});
        if (gate_up) linear_forward(layer->gate_up_proj, &normed2_t, gate_up);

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

        if (gate) bf16_silu_batch(gate, gate, (size_t)seq_len * isz);
        if (up && gate) bf16_mul_binary(up, gate, up, (size_t)seq_len * isz);

        Tensor up_t;
        up_t.data = up;
        up_t.shape = (int[]){seq_len, isz};
        up_t.ndim = 2;
        up_t.size = (size_t)seq_len * isz;
        up_t.owns_data = 0;
        up_t.strides = NULL;

        Tensor* mlp_out = tensor_create(2, (int[]){seq_len, hs});
        if (mlp_out) linear_forward(layer->down_proj, &up_t, mlp_out);

        for (size_t i = 0; i < (size_t)seq_len * hs; i++) {
            bf16 mlp_val = mlp_out ? mlp_out->data[i] : bf16_from_fp32(0.0f);
            out->data[i] = bf16_add(out->data[i], mlp_val);
        }

        /* Cleanup incremental path */
        free(normed); free(attn_flat); free(normed2); free(gate); free(up);
        tensor_free(q); tensor_free(k); tensor_free(v);
        tensor_free(q_3d_t); tensor_free(k_3d_t); tensor_free(v_3d_t);
        tensor_free(o_proj_out); tensor_free(gate_up); tensor_free(mlp_out);
        return;  /* Early return — incremental path complete */
    }

    /* === PREFILL PATH (kv_cache == NULL || !is_incremental) === */
    /* Original code unchanged below */

    /* 6. GQA: reshape para [1, heads, seq, head_dim] para attention */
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

    /* 7. Flatten attn_out para [seq_len, hs] */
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

    /* 8. O projection */
    Tensor* o_proj_out = tensor_create(2, (int[]){seq_len, hs});
    if (o_proj_out) linear_forward(layer->o_proj, &attn_flat_t, o_proj_out);

    /* 9. Residual 1: out = hidden_states + o_proj */
    for (size_t i = 0; i < (size_t)seq_len * hs; i++) {
        out->data[i] = o_proj_out ? bf16_add(hidden_states->data[i], o_proj_out->data[i])
                                   : hidden_states->data[i];
    }

    /* 10. RMSNorm (post_self_attn_layernorm) */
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

    /* 11. SwiGLU MLP: gate_up -> split -> SiLU(gate)*up -> down */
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

    /* 12. Residual 2: out = out + mlp_out */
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
