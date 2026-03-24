/**
 * Qwen3-VL-2B Sampling - C++ Implementation
 *
 * Sampling strategies for token selection during generation.
 */

#include "sampling.h"
#include "exports.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

// ============================================================================
// RNG Implementation
// ============================================================================

typedef struct {
    unsigned int state;
} RNGState;

void* rng_init(int32_t seed) {
    RNGState* rng = (RNGState*)malloc(sizeof(RNGState));
    if (rng) {
        rng->state = (unsigned int)seed;
    }
    return rng;
}

void rng_free(void* state) {
    if (state) free(state);
}

// Linear congruential generator
float rng_random(void* state) {
    if (!state) return 0.5f;
    
    RNGState* rng = (RNGState*)state;
    rng->state = rng->state * 1103515245 + 12345;
    return (float)(rng->state >> 16) / 32768.0f;
}

int32_t rng_randint(void* state, int32_t max) {
    if (!state || max <= 0) return 0;
    return (int32_t)(rng_random(state) * max);
}

// ============================================================================
// Softmax
// ============================================================================

void softmax(float* logits, size_t size, float temperature) {
    if (!logits || size == 0) return;
    
    // Find max for numerical stability
    float max_val = logits[0];
    for (size_t i = 1; i < size; i++) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    
    // Compute exp and sum
    float sum = 0.0f;
    float inv_temp = 1.0f / temperature;
    
    for (size_t i = 0; i < size; i++) {
        logits[i] = expf((logits[i] - max_val) * inv_temp);
        sum += logits[i];
    }
    
    // Normalize
    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (size_t i = 0; i < size; i++) {
            logits[i] *= inv_sum;
        }
    }
}

// ============================================================================
// Greedy Sampling
// ============================================================================

int32_t greedy_sampling(const float* logits, size_t vocab_size) {
    if (!logits || vocab_size == 0) return 0;
    
    int32_t best = 0;
    float best_score = logits[0];
    
    for (size_t i = 1; i < vocab_size; i++) {
        if (logits[i] > best_score) {
            best_score = logits[i];
            best = (int32_t)i;
        }
    }
    
    return best;
}

// ============================================================================
// Temperature Sampling
// ============================================================================

int32_t temperature_sampling(
    float* logits,
    size_t vocab_size,
    float temperature,
    void* rng_state
) {
    if (!logits || vocab_size == 0) return 0;
    
    // Apply softmax
    softmax(logits, vocab_size, temperature);
    
    // Sample from distribution
    float r = rng_state ? rng_random(rng_state) : 0.5f;
    float cumsum = 0.0f;
    
    for (size_t i = 0; i < vocab_size; i++) {
        cumsum += logits[i];
        if (r <= cumsum) {
            return (int32_t)i;
        }
    }
    
    return (int32_t)(vocab_size - 1);
}

// ============================================================================
// Top-K Sampling
// ============================================================================

int32_t top_k_sampling(
    float* logits,
    size_t vocab_size,
    int32_t k,
    void* rng_state
) {
    if (!logits || vocab_size == 0) return 0;
    
    // If k <= 0 or k >= vocab_size, use temperature sampling
    if (k <= 0 || (size_t)k >= vocab_size) {
        return temperature_sampling(logits, vocab_size, 1.0f, rng_state);
    }
    
    // Allocate indices array
    int32_t* indices = (int32_t*)malloc(vocab_size * sizeof(int32_t));
    if (!indices) return greedy_sampling(logits, vocab_size);
    
    // Initialize indices
    for (size_t i = 0; i < vocab_size; i++) {
        indices[i] = (int32_t)i;
    }
    
    // Partial sort to get top-k (simple bubble sort for top-k)
    for (int32_t i = 0; i < k; i++) {
        int32_t max_idx = i;
        for (int32_t j = i + 1; j < (int32_t)vocab_size; j++) {
            if (logits[indices[j]] > logits[indices[max_idx]]) {
                max_idx = j;
            }
        }
        // Swap
        if (max_idx != i) {
            int32_t tmp = indices[i];
            indices[i] = indices[max_idx];
            indices[max_idx] = tmp;
        }
    }
    
    // Apply softmax to top-k
    float sum = 0.0f;
    for (int32_t i = 0; i < k; i++) {
        logits[indices[i]] = expf(logits[indices[i]]);
        sum += logits[indices[i]];
    }
    
    // Normalize
    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (int32_t i = 0; i < k; i++) {
            logits[indices[i]] *= inv_sum;
        }
    }
    
    // Sample from top-k
    float r = rng_state ? rng_random(rng_state) : 0.5f;
    float cumsum = 0.0f;
    int32_t chosen = indices[0];
    
    for (int32_t i = 0; i < k; i++) {
        cumsum += logits[indices[i]];
        if (r <= cumsum) {
            chosen = indices[i];
            break;
        }
    }
    
    free(indices);
    return chosen;
}

// ============================================================================
// Top-P (Nucleus) Sampling
// ============================================================================

int32_t top_p_sampling(
    float* logits,
    size_t vocab_size,
    float p,
    void* rng_state
) {
    if (!logits || vocab_size == 0) return 0;
    if (p <= 0.0f) return greedy_sampling(logits, vocab_size);
    if (p >= 1.0f) return temperature_sampling(logits, vocab_size, 1.0f, rng_state);
    
    // Allocate indices array
    int32_t* indices = (int32_t*)malloc(vocab_size * sizeof(int32_t));
    if (!indices) return greedy_sampling(logits, vocab_size);
    
    // Initialize indices
    for (size_t i = 0; i < vocab_size; i++) {
        indices[i] = (int32_t)i;
    }
    
    // Sort indices by logits (descending) - simple bubble sort
    for (size_t i = 0; i < vocab_size - 1; i++) {
        for (size_t j = i + 1; j < vocab_size; j++) {
            if (logits[indices[j]] > logits[indices[i]]) {
                int32_t tmp = indices[i];
                indices[i] = indices[j];
                indices[j] = tmp;
            }
        }
    }
    
    // Apply softmax
    softmax(logits, vocab_size, 1.0f);
    
    // Find cutoff where cumulative probability >= p
    float cumsum = 0.0f;
    size_t cutoff = vocab_size;
    
    for (size_t i = 0; i < vocab_size; i++) {
        cumsum += logits[indices[i]];
        if (cumsum >= p) {
            cutoff = i + 1;
            break;
        }
    }
    
    // Renormalize top-p tokens
    float sum = 0.0f;
    for (size_t i = 0; i < cutoff; i++) {
        sum += logits[indices[i]];
    }
    
    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (size_t i = 0; i < cutoff; i++) {
            logits[indices[i]] *= inv_sum;
        }
    }
    
    // Sample from nucleus
    float r = rng_state ? rng_random(rng_state) : 0.5f;
    cumsum = 0.0f;
    int32_t chosen = indices[0];
    
    for (size_t i = 0; i < cutoff; i++) {
        cumsum += logits[indices[i]];
        if (r <= cumsum) {
            chosen = indices[i];
            break;
        }
    }
    
    free(indices);
    return chosen;
}

// ============================================================================
// Repetition Penalty
// ============================================================================

void apply_repetition_penalty(
    float* logits,
    size_t vocab_size,
    const int32_t* generated_ids,
    size_t generated_len,
    float penalty
) {
    if (!logits || !generated_ids || vocab_size == 0 || generated_len == 0) {
        return;
    }
    
    if (penalty == 1.0f) return;  // No penalty
    
    for (size_t i = 0; i < generated_len; i++) {
        int32_t token_id = generated_ids[i];
        
        if (token_id >= 0 && (size_t)token_id < vocab_size) {
            if (logits[token_id] > 0.0f) {
                logits[token_id] /= penalty;
            } else {
                logits[token_id] *= penalty;
            }
        }
    }
}

// ============================================================================
// Unified Sampling
// ============================================================================

int32_t sample_logits(
    float* logits,
    size_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    int do_sample,
    void* rng_state
) {
    if (!logits || vocab_size == 0) return 0;
    
    // Greedy if not sampling or temperature is 0
    if (!do_sample || temperature == 0.0f) {
        return greedy_sampling(logits, vocab_size);
    }
    
    // Apply top-k first if specified
    if (top_k > 0 && (size_t)top_k < vocab_size) {
        return top_k_sampling(logits, vocab_size, top_k, rng_state);
    }
    
    // Apply top-p if specified
    if (top_p > 0.0f && top_p < 1.0f) {
        return top_p_sampling(logits, vocab_size, top_p, rng_state);
    }
    
    // Default: temperature sampling
    return temperature_sampling(logits, vocab_size, temperature, rng_state);
}
