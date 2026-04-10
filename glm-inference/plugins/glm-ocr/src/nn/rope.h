#ifndef ROPE_H
#define ROPE_H

#include "../core/bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Precompute RoPE frequency tables.
 *
 * freqs[i] = theta^(i/dim) for i in [0, dim)
 * where theta is the base frequency (typically 10000)
 *
 * @param dim Dimension of rotary embedding
 * @param max_seq_len Maximum sequence length
 * @param theta Base frequency (e.g., 10000)
 * @param cos_out Output cos table [max_seq_len, dim/2]
 * @param sin_out Output sin table [max_seq_len, dim/2]
 */
void rope_precompute_freqs(int dim, int max_seq_len, float theta,
                           float* cos_out, float* sin_out);

/**
 * Apply 2D RoPE to query and key tensors (for Vision Encoder).
 *
 * RoPE preserves magnitude: |RoPE(x)| = |x|
 *
 * @param q Query tensor [seq_len, num_heads, head_dim] (modified in-place)
 * @param k Key tensor [seq_len, num_heads, head_dim] (modified in-place)
 * @param pos_ids Position IDs [seq_len, 2] (height, width positions)
 * @param seq_len Sequence length
 * @param num_heads Number of attention heads
 * @param head_dim Dimension per head
 * @param dim_rope Number of rotary dimensions (usually head_dim)
 * @param theta Base frequency
 */
void rope_2d_apply(bf16* q, bf16* k, const float* pos_ids,
                   int seq_len, int num_heads, int head_dim, int dim_rope, float theta);

/**
 * Apply 3D M-RoPE to query and key tensors (for Text Decoder).
 *
 * M-RoPE splits rotary dimensions into 3 groups:
 * - mrope_section[0] dims use temporal positions
 * - mrope_section[1] dims use height positions
 * - mrope_section[2] dims use width positions
 *
 * @param q Query tensor [seq_len, num_heads, head_dim] (modified in-place)
 * @param k Key tensor [seq_len, num_heads, head_dim] (modified in-place)
 * @param position_ids Position IDs [seq_len, 3] (temporal, height, width)
 * @param seq_len Sequence length
 * @param num_heads Number of attention heads
 * @param head_dim Dimension per head
 * @param mrope_section Section sizes [temporal, height, width]
 * @param num_sections Number of sections (always 3 for M-RoPE)
 * @param theta Base frequency
 */
void mrope_apply(bf16* q, bf16* k, const int* position_ids,
                 int seq_len, int num_heads, int head_dim,
                 const int* mrope_section, int num_sections, float theta);

#ifdef __cplusplus
}
#endif

#endif // ROPE_H
