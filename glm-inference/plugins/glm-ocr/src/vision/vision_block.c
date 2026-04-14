#include "vision_block.h"
#include "../core/bfloat16.h"
#include "../math/layernorm.h"
#include "../math/softmax.h"
#include "../math/matmul.h"
#include "../math/elementwise.h"
#include "../nn/attention.h"
#include "../nn/rope.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

VisionBlock* vision_block_create(int hidden_size, int num_heads, int intermediate_size,
                                  int attention_bias, float rms_norm_eps) {
    VisionBlock* block = (VisionBlock*)calloc(1, sizeof(VisionBlock));
    if (!block) return NULL;

    block->hidden_size = hidden_size;
    block->num_heads = num_heads;
    block->head_dim = hidden_size / num_heads;
    block->intermediate_size = intermediate_size;
    block->rms_norm_eps = rms_norm_eps;
    block->attention_bias = attention_bias;

    block->qkv_fused = linear_create(hidden_size, hidden_size * 3, attention_bias);
    block->attn_proj = linear_create(hidden_size, hidden_size, attention_bias);
    block->mlp_gate = linear_create(hidden_size, intermediate_size, attention_bias);
    block->mlp_up = linear_create(hidden_size, intermediate_size, attention_bias);
    block->mlp_down = linear_create(intermediate_size, hidden_size, attention_bias);

    if (!block->qkv_fused || !block->attn_proj ||
        !block->mlp_gate || !block->mlp_up || !block->mlp_down) {
        vision_block_free(block);
        return NULL;
    }

    block->q_rmsnorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    block->k_rmsnorm_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    block->norm1_weight = (bf16*)calloc(hidden_size, sizeof(bf16));
    block->norm2_weight = (bf16*)calloc(hidden_size, sizeof(bf16));

    if (!block->q_rmsnorm_weight || !block->k_rmsnorm_weight ||
        !block->norm1_weight || !block->norm2_weight) {
        vision_block_free(block);
        return NULL;
    }

    for (int i = 0; i < hidden_size; i++) {
        block->q_rmsnorm_weight[i] = bf16_from_fp32(1.0f);
        block->k_rmsnorm_weight[i] = bf16_from_fp32(1.0f);
        block->norm1_weight[i] = bf16_from_fp32(1.0f);
        block->norm2_weight[i] = bf16_from_fp32(1.0f);
    }

    return block;
}

/* ===== Parallel task contexts (DRY) ===== */

typedef struct {
    const bf16* qkv_data;
    bf16* q_data;
    bf16* k_data;
    bf16* v_data;
    int num_heads;
    int head_dim;
    int hs;
} SplitCtx;

static void split_task(void* ctx, int i) {
    SplitCtx* sc = (SplitCtx*)ctx;
    int hd = sc->head_dim;
    int nh = sc->num_heads;
    int hs3 = sc->hs * 3;
    int hs = sc->hs;
    for (int h = 0; h < nh; h++) {
        int base_src = i * hs3;
        int base_dst = (i * nh + h) * hd;
        for (int d = 0; d < hd; d++) {
            sc->q_data[base_dst + d] = sc->qkv_data[base_src + h * hd + d];
            sc->k_data[base_dst + d] = sc->qkv_data[base_src + hs + h * hd + d];
            sc->v_data[base_dst + d] = sc->qkv_data[base_src + hs * 2 + h * hd + d];
        }
    }
}

typedef struct {
    bf16* q_data;
    bf16* k_data;
    const bf16* q_rms;
    const bf16* k_rms;
    int num_heads;
    int head_dim;
    float eps;
} NormCtx;

static void norm_task(void* ctx, int i) {
    NormCtx* nc = (NormCtx*)ctx;
    for (int h = 0; h < nc->num_heads; h++) {
        int offset = (i * nc->num_heads + h) * nc->head_dim;
        rmsnorm_inplace(&nc->q_data[offset], nc->q_rms, nc->head_dim, nc->eps);
        rmsnorm_inplace(&nc->k_data[offset], nc->k_rms, nc->head_dim, nc->eps);
    }
}

typedef struct {
    const bf16* x;
    const bf16* proj;
    bf16* out;
    int hs;
} ResCtx;

static void residual_task(void* ctx, int i) {
    ResCtx* rc = (ResCtx*)ctx;
    for (int j = 0; j < rc->hs; j++) {
        rc->out[i * rc->hs + j] = bf16_add(rc->x[i * rc->hs + j], rc->proj[i * rc->hs + j]);
    }
}

typedef struct {
    const bf16* gate;
    const bf16* up;
    bf16* hidden;
    int isz;
} SwiGLUCtx;

static void swiglu_task(void* ctx, int i) {
    SwiGLUCtx* sc = (SwiGLUCtx*)ctx;
    for (int j = 0; j < sc->isz; j++) {
        bf16 g = sc->gate[i * sc->isz + j];
        float gf = bf16_to_fp32(g);
        float sig = 1.0f / (1.0f + expf(-gf));
        bf16 sil = bf16_from_fp32(gf * sig);
        sc->hidden[i * sc->isz + j] = bf16_mul(sil, sc->up[i * sc->isz + j]);
    }
}

typedef struct {
    const bf16* residual;
    const bf16* mlp;
    bf16* out;
    int hs;
} FinalCtx;

static void final_task(void* ctx, int i) {
    FinalCtx* fc = (FinalCtx*)ctx;
    for (int j = 0; j < fc->hs; j++) {
        fc->out[i * fc->hs + j] = bf16_add(fc->residual[i * fc->hs + j], fc->mlp[i * fc->hs + j]);
    }
}

void vision_block_forward(const VisionBlock* block, const Tensor* x,
                          const float* pos_ids, int seq_len, Tensor* out) {
    int hs = block->hidden_size;
    int num_heads = block->num_heads;
    int head_dim = block->head_dim;
    int isz = block->intermediate_size;
    float eps = block->rms_norm_eps;
    size_t total = (size_t)seq_len * hs;

    /* 1. RMSNorm → QKV */
    bf16* normed = (bf16*)calloc(total, sizeof(bf16));
    rmsnorm_batch(normed, x->data, block->norm1_weight, seq_len, hs, eps);

    Tensor* qkv = tensor_create(2, (int[]){seq_len, hs * 3});
    linear_forward(block->qkv_fused, x, qkv);

    /* 2. Split Q,K,V — PARALLEL */
    Tensor* q = tensor_create(3, (int[]){seq_len, num_heads, head_dim});
    Tensor* k = tensor_create(3, (int[]){seq_len, num_heads, head_dim});
    Tensor* v = tensor_create(3, (int[]){seq_len, num_heads, head_dim});

    SplitCtx sctx = { qkv->data, q->data, k->data, v->data, num_heads, head_dim, hs };
    for (int i = 0; i < seq_len; i++) split_task(&sctx, i);
    /* parallel_for_each(0, seq_len, split_task, &sctx); */

    /* 2b. Apply 2D RoPE to Q and K (Vision Encoder uses 2D spatial RoPE) */
    if (pos_ids != NULL && head_dim >= 2) {
        rope_2d_apply(q->data, k->data, pos_ids, seq_len, num_heads, head_dim,
                      head_dim, 10000.0f);  /* dim_rope=head_dim, theta=10000 */
    }

    /* 3. Per-head Q/K RMSNorm */
    NormCtx nctx = { q->data, k->data, block->q_rmsnorm_weight, block->k_rmsnorm_weight,
                     num_heads, head_dim, eps };
    for (int i = 0; i < seq_len; i++) norm_task(&nctx, i);
    /* parallel_for_each(0, seq_len, norm_task, &nctx); */

    /* 4. Multi-head attention */
    Tensor* q_attn = tensor_create(4, (int[]){1, num_heads, seq_len, head_dim});
    Tensor* k_attn = tensor_create(4, (int[]){1, num_heads, seq_len, head_dim});
    Tensor* v_attn = tensor_create(4, (int[]){1, num_heads, seq_len, head_dim});
    Tensor* attn_out = tensor_create(4, (int[]){1, num_heads, seq_len, head_dim});

    memcpy(q_attn->data, q->data, q->size * sizeof(bf16));
    memcpy(k_attn->data, k->data, k->size * sizeof(bf16));
    memcpy(v_attn->data, v->data, v->size * sizeof(bf16));

    float scale = 1.0f / sqrtf((float)head_dim);
    attention_forward(q_attn, k_attn, v_attn, attn_out, scale, 0);

    /* 5. Project + residual */
    bf16* attn_flat = (bf16*)calloc(total, sizeof(bf16));
    if (!attn_flat) {
        tensor_free(qkv); tensor_free(q); tensor_free(k); tensor_free(v);
        tensor_free(q_attn); tensor_free(k_attn); tensor_free(v_attn); tensor_free(attn_out);
        return;
    }
    memcpy(attn_flat, attn_out->data, total * sizeof(bf16));

    Tensor* attn_tensor = tensor_create(2, (int[]){seq_len, hs});
    memcpy(attn_tensor->data, attn_flat, total * sizeof(bf16));
    Tensor* projected = tensor_create(2, (int[]){seq_len, hs});
    linear_forward(block->attn_proj, attn_tensor, projected);
    tensor_free(attn_tensor);
    free(attn_flat);

    /* Residual: out = x + projected */
    for (size_t i = 0; i < total; i++) {
        out->data[i] = bf16_add(x->data[i], projected->data[i]);
    }
    tensor_free(projected);

    /* 6. MLP SwiGLU */
    bf16* normed2 = (bf16*)calloc(total, sizeof(bf16));
    if (!normed2) {
        tensor_free(qkv); tensor_free(q); tensor_free(k); tensor_free(v);
        tensor_free(q_attn); tensor_free(k_attn); tensor_free(v_attn); tensor_free(attn_out);
        free(normed); free(attn_flat); return;
    }
    rmsnorm_batch(normed2, out->data, block->norm2_weight, seq_len, hs, eps);

    Tensor* normed2_tensor = tensor_create(2, (int[]){seq_len, hs});
    if (!normed2_tensor) {
        free(normed2);
        tensor_free(qkv); tensor_free(q); tensor_free(k); tensor_free(v);
        tensor_free(q_attn); tensor_free(k_attn); tensor_free(v_attn); tensor_free(attn_out);
        free(normed); free(attn_flat); return;
    }
    memcpy(normed2_tensor->data, normed2, total * sizeof(bf16));
    free(normed2);

    Tensor* gate = tensor_create(2, (int[]){seq_len, isz});
    Tensor* up = tensor_create(2, (int[]){seq_len, isz});
    linear_forward(block->mlp_gate, normed2_tensor, gate);
    linear_forward(block->mlp_up, normed2_tensor, up);
    tensor_free(normed2_tensor);

    /* SiLU(gate) * up -> hidden (intermediate result) */
    Tensor* hidden = tensor_create(2, (int[]){seq_len, isz});
    for (size_t i = 0; i < gate->size; i++) {
        float gf = bf16_to_fp32(gate->data[i]);
        float sig = 1.0f / (1.0f + expf(-gf));
        bf16 sil = bf16_from_fp32(gf * sig);
        hidden->data[i] = bf16_mul(sil, up->data[i]);
    }
    tensor_free(gate);
    tensor_free(up);

    /* 7. Down proj + final residual */
    Tensor* mlp_out = tensor_create(2, (int[]){seq_len, hs});
    linear_forward(block->mlp_down, hidden, mlp_out);
    tensor_free(hidden);

    /* out = out + mlp_out */
    for (size_t i = 0; i < total; i++) {
        out->data[i] = bf16_add(out->data[i], mlp_out->data[i]);
    }
    tensor_free(mlp_out);

    /* Cleanup */
    free(normed);
    tensor_free(qkv);
    tensor_free(q); tensor_free(k); tensor_free(v);
    tensor_free(q_attn); tensor_free(k_attn); tensor_free(v_attn); tensor_free(attn_out);
}

void vision_block_load_weights(VisionBlock* block,
                                const bf16* qkv_w, const bf16* qkv_b,
                                const bf16* proj_w, const bf16* proj_b,
                                const bf16* q_rms, const bf16* k_rms,
                                const bf16* norm1, const bf16* norm2,
                                const bf16* mlp_gate_w, const bf16* mlp_gate_b,
                                const bf16* mlp_up_w, const bf16* mlp_up_b,
                                const bf16* mlp_down_w, const bf16* mlp_down_b) {
    if (!block) return;
    linear_load_weights(block->qkv_fused, qkv_w, qkv_b);
    linear_load_weights(block->attn_proj, proj_w, proj_b);
    linear_load_weights(block->mlp_gate, mlp_gate_w, mlp_gate_b);
    linear_load_weights(block->mlp_up, mlp_up_w, mlp_up_b);
    linear_load_weights(block->mlp_down, mlp_down_w, mlp_down_b);
    if (q_rms) memcpy(block->q_rmsnorm_weight, q_rms, block->hidden_size * sizeof(bf16));
    if (k_rms) memcpy(block->k_rmsnorm_weight, k_rms, block->hidden_size * sizeof(bf16));
    if (norm1) memcpy(block->norm1_weight, norm1, block->hidden_size * sizeof(bf16));
    if (norm2) memcpy(block->norm2_weight, norm2, block->hidden_size * sizeof(bf16));
}

void vision_block_free(VisionBlock* block) {
    if (!block) return;
    linear_free(block->qkv_fused);
    linear_free(block->attn_proj);
    linear_free(block->mlp_gate);
    linear_free(block->mlp_up);
    linear_free(block->mlp_down);
    free(block->q_rmsnorm_weight);
    free(block->k_rmsnorm_weight);
    free(block->norm1_weight);
    free(block->norm2_weight);
    free(block);
}
