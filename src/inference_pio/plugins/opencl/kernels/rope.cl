/*
=============================================================================
OPENCL KERNELS - ROPE (Rotary Position Embedding)
=============================================================================

Kernels OpenCL para Rotary Position Embedding (RoPE).
Implementa RoPE para transformers com atenção posicional rotacional.

100% código próprio - ZERO dependências externas.
=============================================================================
*/

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

/* =============================================================================
   KERNEL 1: ROPE BASIC
   Aplica RoPE a query e key.
   ============================================================================= */

__kernel void rope_basic(__global float* Q,
                         __global float* K,
                         __global const float* cos,
                         __global const float* sin,
                         const int batch,
                         const int seq_len,
                         const int num_heads,
                         const int head_dim) {
    int b = get_global_id(0);
    int s = get_global_id(1);
    int h = get_global_id(2);
    int tid = get_local_id(0);
    
    if (b >= batch || s >= seq_len || h >= num_heads) return;

    int offset_q = ((b * seq_len + s) * num_heads + h) * head_dim;
    int offset_k = ((b * seq_len + s) * num_heads + h) * head_dim;
    int offset_pos = s * (head_dim / 2);

    // Aplicar RoPE para cada par (i, i + head_dim/2)
    for (int i = tid; i < head_dim / 2; i += get_local_size(0)) {
        float q0 = Q[offset_q + i];
        float q1 = Q[offset_q + i + head_dim / 2];
        float k0 = K[offset_k + i];
        float k1 = K[offset_k + i + head_dim / 2];

        float c = cos[offset_pos + i];
        float s_val = sin[offset_pos + i];

        // RoPE rotation
        Q[offset_q + i] = q0 * c - q1 * s_val;
        Q[offset_q + i + head_dim / 2] = q0 * s_val + q1 * c;

        K[offset_k + i] = k0 * c - k1 * s_val;
        K[offset_k + i + head_dim / 2] = k0 * s_val + k1 * c;
    }
}

/* =============================================================================
   KERNEL 2: ROPE FUSED (com cos/sin precomputed)
   Versão otimizada com lookup table.
   ============================================================================= */

__kernel void rope_fused(__global float* Q,
                         __global float* K,
                         __global const float* freqs_cos,
                         __global const float* freqs_sin,
                         const int total_tokens,
                         const int num_heads,
                         const int head_dim) {
    int token = get_global_id(0);
    int head = get_global_id(1);
    int tid = get_local_id(0);
    
    if (token >= total_tokens || head >= num_heads) return;

    int offset_q = (token * num_heads + head) * head_dim;
    int offset_k = (token * num_heads + head) * head_dim;
    int offset_freq = token * (head_dim / 2);

    // Processar pares
    for (int i = tid; i < head_dim / 2; i += get_local_size(0)) {
        float q0 = Q[offset_q + i];
        float q1 = Q[offset_q + i + head_dim / 2];
        float k0 = K[offset_k + i];
        float k1 = K[offset_k + i + head_dim / 2];

        float c = freqs_cos[offset_freq + i];
        float s_val = freqs_sin[offset_freq + i];

        // RoPE
        float q0_new = q0 * c - q1 * s_val;
        float q1_new = q0 * s_val + q1 * c;
        float k0_new = k0 * c - k1 * s_val;
        float k1_new = k0 * s_val + k1 * c;

        Q[offset_q + i] = q0_new;
        Q[offset_q + i + head_dim / 2] = q1_new;
        K[offset_k + i] = k0_new;
        K[offset_k + i + head_dim / 2] = k1_new;
    }
}

/* =============================================================================
   KERNEL 3: ROPE INTERLEAVED (para Interleaved RoPE do Qwen3)
   Suporta frequency allocation [t, h, w] para visão+texto.
   ============================================================================= */

__kernel void rope_interleaved(__global float* Q,
                               __global float* K,
                               __global const float* cos,
                               __global const float* sin,
                               const int total_tokens,
                               const int num_heads,
                               const int head_dim,
                               const int mrope_section_t,
                               const int mrope_section_h,
                               const int mrope_section_w) {
    int token = get_global_id(0);
    int head = get_global_id(1);
    int tid = get_local_id(0);
    
    if (token >= total_tokens || head >= num_heads) return;

    int offset_q = (token * num_heads + head) * head_dim;
    int offset_k = (token * num_heads + head) * head_dim;

    // Seções do MRoPE
    int section_t_start = 0;
    int section_h_start = mrope_section_t;
    int section_w_start = mrope_section_t + mrope_section_h;

    // Processar cada seção
    for (int i = tid; i < head_dim / 2; i += get_local_size(0)) {
        float q0 = Q[offset_q + i];
        float q1 = Q[offset_q + i + head_dim / 2];
        float k0 = K[offset_k + i];
        float k1 = K[offset_k + i + head_dim / 2];

        // Selecionar frequência baseada na seção
        int freq_idx;
        if (i < mrope_section_t / 2) {
            freq_idx = token * (mrope_section_t / 2) + i;
        } else if (i < (mrope_section_t + mrope_section_h) / 2) {
            freq_idx = token * (mrope_section_h / 2) + (i - mrope_section_t / 2);
        } else {
            freq_idx = token * (mrope_section_w / 2) + (i - (mrope_section_t + mrope_section_h) / 2);
        }

        float c = cos[freq_idx];
        float s_val = sin[freq_idx];

        // RoPE
        Q[offset_q + i] = q0 * c - q1 * s_val;
        Q[offset_q + i + head_dim / 2] = q0 * s_val + q1 * c;
        K[offset_k + i] = k0 * c - k1 * s_val;
        K[offset_k + i + head_dim / 2] = k0 * s_val + k1 * c;
    }
}

/* =============================================================================
   KERNEL 4: PRECOMPUTE FREQUENCIES
   Calcula cos/sin das frequências para RoPE.
   ============================================================================= */

__kernel void precompute_freqs_cis(__global float* cos_out,
                                   __global float* sin_out,
                                   const int max_seq_len,
                                   const int head_dim,
                                   const float theta) {
    int s = get_global_id(0);
    int i = get_global_id(1);
    
    if (s >= max_seq_len || i >= head_dim / 2) return;

    // Calcular frequência
    float freq = 1.0f / pow(theta, (2.0f * i) / head_dim);
    float freq_val = s * freq;

    cos_out[s * (head_dim / 2) + i] = cos(freq_val);
    sin_out[s * (head_dim / 2) + i] = sin(freq_val);
}

/* =============================================================================
   KERNEL 5: ROPE VISION (para visão encoder)
   RoPE específico para visão com grid_THW.
   ============================================================================= */

__kernel void rope_vision(__global float* Q,
                          __global float* K,
                          __global const float* cos,
                          __global const float* sin,
                          const int total_tokens,
                          const int num_heads,
                          const int head_dim,
                          __global const int* grid_th,
                          __global const int* grid_hw) {
    int token = get_global_id(0);
    int head = get_global_id(1);
    int tid = get_local_id(0);
    
    if (token >= total_tokens || head >= num_heads) return;

    int offset_q = (token * num_heads + head) * head_dim;
    int offset_k = (token * num_heads + head) * head_dim;

    // Obter posição do grid
    int th = grid_th[token];
    int hw = grid_hw[token];

    for (int i = tid; i < head_dim / 2; i += get_local_size(0)) {
        float q0 = Q[offset_q + i];
        float q1 = Q[offset_q + i + head_dim / 2];
        float k0 = K[offset_k + i];
        float k1 = K[offset_k + i + head_dim / 2];

        // Usar posição do grid para índice de frequência
        int freq_idx = (th * hw) * (head_dim / 2) + i;
        float c = cos[freq_idx];
        float s_val = sin[freq_idx];

        // RoPE
        Q[offset_q + i] = q0 * c - q1 * s_val;
        Q[offset_q + i + head_dim / 2] = q0 * s_val + q1 * c;
        K[offset_k + i] = k0 * c - k1 * s_val;
        K[offset_k + i + head_dim / 2] = k0 * s_val + k1 * c;
    }
}
