/**
 * Qwen3-VL-2B Sampling - C API
 *
 * Sampling strategies for token selection during generation.
 *
 * Strategies:
 * - Greedy (argmax)
 * - Temperature scaling
 * - Top-K sampling
 * - Top-P (nucleus) sampling
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libsampling.dll sampling.cpp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libsampling.so sampling.cpp -std=c++17
 */

#ifndef SAMPLING_H
#define SAMPLING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Sampling Functions
// ============================================================================

/**
 * Apply softmax to logits with temperature.
 *
 * @param logits Input/output logits array
 * @param size Number of elements
 * @param temperature Temperature (> 0)
 */
void softmax(float* logits, size_t size, float temperature);

/**
 * Greedy sampling (argmax).
 *
 * @param logits Logits array
 * @param vocab_size Vocabulary size
 * @return Token ID with highest logit
 */
int32_t greedy_sampling(const float* logits, size_t vocab_size);

/**
 * Temperature sampling.
 *
 * @param logits Logits array (will be modified)
 * @param vocab_size Vocabulary size
 * @param temperature Temperature (> 0)
 * @param rng_state Random state (can be NULL)
 * @return Sampled token ID
 */
int32_t temperature_sampling(
    float* logits,
    size_t vocab_size,
    float temperature,
    void* rng_state
);

/**
 * Top-K sampling.
 *
 * @param logits Logits array (will be modified)
 * @param vocab_size Vocabulary size
 * @param k Number of top tokens to consider (-1 = all)
 * @param rng_state Random state (can be NULL)
 * @return Sampled token ID
 */
int32_t top_k_sampling(
    float* logits,
    size_t vocab_size,
    int32_t k,
    void* rng_state
);

/**
 * Top-P (nucleus) sampling.
 *
 * @param logits Logits array (will be modified)
 * @param vocab_size Vocabulary size
 * @param p Cumulative probability threshold (0.0-1.0)
 * @param rng_state Random state (can be NULL)
 * @return Sampled token ID
 */
int32_t top_p_sampling(
    float* logits,
    size_t vocab_size,
    float p,
    void* rng_state
);

/**
 * Apply repetition penalty to logits.
 *
 * @param logits Logits array (modified in place)
 * @param vocab_size Vocabulary size
 * @param generated_ids Array of generated token IDs
 * @param generated_len Number of generated tokens
 * @param penalty Penalty factor (> 1.0 = penalize, < 1.0 = encourage)
 */
void apply_repetition_penalty(
    float* logits,
    size_t vocab_size,
    const int32_t* generated_ids,
    size_t generated_len,
    float penalty
);

/**
 * Sample from logits using specified strategy.
 *
 * @param logits Logits array (will be modified)
 * @param vocab_size Vocabulary size
 * @param temperature Temperature
 * @param top_k Top-K (-1 = disabled)
 * @param top_p Top-P (0.0 = disabled)
 * @param do_sample 1 = sampling, 0 = greedy
 * @param rng_state Random state
 * @return Sampled token ID
 */
int32_t sample_logits(
    float* logits,
    size_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    int do_sample,
    void* rng_state
);

// ============================================================================
// RNG (Random Number Generator)
// ============================================================================

/**
 * Initialize RNG state.
 *
 * @param seed Random seed
 * @return RNG state (caller must free with rng_free())
 */
void* rng_init(int32_t seed);

/**
 * Free RNG state.
 *
 * @param state RNG state
 */
void rng_free(void* state);

/**
 * Generate random float [0, 1).
 *
 * @param state RNG state
 * @return Random float
 */
float rng_random(void* state);

/**
 * Generate random integer [0, max).
 *
 * @param state RNG state
 * @param max Maximum value (exclusive)
 * @return Random integer
 */
int32_t rng_randint(void* state, int32_t max);

#ifdef __cplusplus
}
#endif

#endif // SAMPLING_H
