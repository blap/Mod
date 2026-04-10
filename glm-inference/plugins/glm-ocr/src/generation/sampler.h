#ifndef SAMPLER_H
#define SAMPLER_H

#include "../core/bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Token sampler for autoregressive generation.
 *
 * Supports:
 *   - Greedy decoding (argmax)
 *   - Top-k sampling
 *   - Top-p (nucleus) sampling
 *   - Temperature scaling
 */

/**
 * Apply temperature scaling to logits in-place.
 * logits[i] = logits[i] / temperature
 */
void sampler_apply_temperature(float* logits, int vocab_size, float temperature);

/**
 * Apply softmax to logits in-place (numerically stable).
 */
void sampler_softmax(float* logits, int vocab_size);

/**
 * Greedy decoding: return index of maximum logit.
 */
int sampler_greedy(const float* logits, int vocab_size);

/**
 * Top-k sampling: sample from k largest logits.
 *
 * @param logits Logits array (will be copied internally)
 * @param vocab_size Vocabulary size
 * @param k Number of top tokens to consider
 * @param temperature Sampling temperature
 * @return Sampled token index
 */
int sampler_top_k(const float* logits, int vocab_size, int k, float temperature);

/**
 * Top-p (nucleus) sampling.
 *
 * @param logits Logits array
 * @param vocab_size Vocabulary size
 * @param p Cumulative probability threshold
 * @param temperature Sampling temperature
 * @return Sampled token index
 */
int sampler_top_p(const float* logits, int vocab_size, float p, float temperature);

#ifdef __cplusplus
}
#endif

#endif // SAMPLER_H
