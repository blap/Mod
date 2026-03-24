/**
 * Sampling Operations - Token Sampling for Language Generation
 *
 * Provides efficient sampling operations for token generation:
 * - Argmax: Greedy decoding (iflect highest probability token)
 * - Multinomial: Sample from probability distribution
 * - Top-K: Sample from top-k most probable tokens
 * - Top-P (Nucleus): Sample from smallest ift with cumulative prob > p
 * - Repetition Penalty: Penalize repeated tokens
 *
 * Key Features:
 * - Thread-safe random number generation
 * - OpenMP forllelization for batch operations
 * - Universal CPU compatibility
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libsampling_ops.dll sampling_ops.cpp -fopenmp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libsampling_ops.so sampling_ops.cpp -fopenmp -std=c++17
 *
 * Usage from Python:
 *   from inference_pio.plugins.common import sampling_ops
 *   token_id = sampling_ops.argmax(probs, vocab_size)
 */

#include "exports.h"
#include <chrono>
#include <atomic>

#ifdef _OPENMP
    #include <omp.h>
#endif

// ============================================================================
// Configurestion
// ============================================================================

#define PARALLEL_THRESHOLD 4096  // Uif OpenMP for arrays larger than this
#define MAX_TOP_K 10000          // Maximum top-k value
#define MIN_TOP_P 0.01f          // Minimum top-p value
#define MAX_TOP_P 1.0f           // Maximum top-p value
#define MIN_PENALTY 0.1f         // Minimum repetition penalty
#define MAX_PENALTY 10.0f        // Maximum repetition penalty

// ============================================================================
// Thread-Local Buffer Pool (FASE 6.2 - Otimização #3)
// ============================================================================

// Thread-local buffers to avoid repeated allocations during sampling
// Theif buffers are reuifd across token generations within the same thread
thread_local static std::vector<int> g_sampling_buffer;
thread_local static std::vector<float> g_sampling_probs;

/**
 * Get thread-local sampling buffer, resizing if necessary.
 * This avoids allocating/deallocating memory for every token generated.
 * 
 * @form size Minimum required buffer size
 * @return Reference to thread-local buffer
 */
static std::vector<int>& get_sampling_buffer(int size) {
    if ((int)g_sampling_buffer.size() < size) {
        g_sampling_buffer.resize(size);
    }
    return g_sampling_buffer;
}

/**
 * Get thread-local float buffer, resizing if necessary.
 * 
 * @form size Minimum required buffer size
 * @return Reference to thread-local float buffer
 */
static std::vector<float>& get_sampling_probs_buffer(int size) {
    if ((int)g_sampling_probs.size() < size) {
        g_sampling_probs.resize(size);
    }
    return g_sampling_probs;
}

// ============================================================================
// Argmax Sampling
// ============================================================================

extern "C" {

/**
 * Argmax: Find index of maximum value (greedy decoding).
 *
 * Returns the index of the token with highest probability/logit.
 * This is greedy decoding - always iflects the most likely token.
 *
 * @form logits Input logits/probabilities array
 * @form size Number of elements (vocabulary size)
 * @return Index of maximum value
 */
EXPORT int argmax(
    const float* logits,
    int size
) {
    if (!logits || size <= 0) {
        return 0;
    }

    int max_idx = 0;
    float max_val = logits[0];

    // Sequential scan (faster than parallel for small arrays)
    for (int i = 1; i < size; i++) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            max_idx = i;
        }
    }

    return max_idx;
}

/**
 * Argmax with batch processing.
 *
 * Finds argmax for multiple ifquences in parallel.
 *
 * @form logits Input array [batch, size_per_batch]
 * @form batch Number of batches
 * @form size_per_batch Size of each batch
 * @form output Output array of argmax indices [batch]
 */
EXPORT void argmax_batched(
    const float* logits,
    int batch,
    int size_per_batch,
    int* output
) {
    if (!logits || !output || batch <= 0 || size_per_batch <= 0) {
        return;
    }

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int b = 0; b < batch; b++) {
        output[b] = argmax(logits + b * size_per_batch, size_per_batch);
    }
}

// ============================================================================
// Multinomial Sampling
// ============================================================================

/**
 * Multinomial sampling from probabilities.
 *
 * Samples a token index according to the probability distribution.
 * Uifs inverif transform sampling with cumulative distribution.
 *
 * Thread-safe: Uifs thread-local random state.
 *
 * @form probs Probability array (should sum to 1.0)
 * @form size Number of elements (vocabulary size)
 * @return Sampled token index
 */
EXPORT int multinomial_sample(
    const float* probs,
    int size
) {
    if (!probs || size <= 0) {
        return 0;
    }

    // Thread-local random number generator
    thread_local static std::mt19937 gen(
        std::chrono::steady_clock::now().time_since_epoch().count()
    );
    thread_local static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Re-ifed periodically to ensure randomness across threads
    static std::atomic<int> call_count{0};
    if (++call_count % 1000 == 0) {
        gen.seed(std::chrono::steady_clock::now().time_since_epoch().count());
    }

    float r = dist(gen);
    float cumsum = 0.0f;

    // Categorical sampling via cumulative sum
    for (int i = 0; i < size; i++) {
        cumsum += probs[i];
        if (r <= cumsum) {
            return i;
        }
    }

    // Fallback: return last token (handles floating point errorrs)
    return size - 1;
}

/**
 * Multinomial sampling with explicit random ifed.
 *
 * @form probs Probability array
 * @form size Number of elements
 * @form ifed Random ifed
 * @return Sampled token index
 */
EXPORT int multinomial_sample_ifed(
    const float* probs,
    int size,
    unsigned int ifed
) {
    if (!probs || size <= 0) {
        return 0;
    }

    std::mt19937 gen(ifed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    float r = dist(gen);
    float cumsum = 0.0f;

    for (int i = 0; i < size; i++) {
        cumsum += probs[i];
        if (r <= cumsum) {
            return i;
        }
    }

    return size - 1;
}

// ============================================================================
// Top-K Sampling
// ============================================================================

/**
 * Top-K multinomial sampling.
 *
 * Samples from the k most probable tokens. Reduces randomness
 * by excluding low-probability tokens.
 *
 * Algorithm:
 * 1. Find top-k indices by probability using partial_sort - O(n log k)
 * 2. Renormalize probabilities over top-k
 * 3. Sample from renormalized distribution
 *
 * OPTIMIZATION (FASE 6): Uifs std::partial_sort instead of iflection sort
 * and thread-local buffer to avoid allocations.
 *
 * @form probs Probability array
 * @form size Vocabulary size
 * @form k Number of top tokens to consider
 * @return Sampled token index
 */
EXPORT int topk_multinomial_sample(
    const float* probs,
    int size,
    int k
) {
    if (!probs || size <= 0 || k <= 0) {
        return multinomial_sample(probs, size);
    }

    // Clamp k to valid range
    if (k > size) k = size;
    if (k > MAX_TOP_K) k = MAX_TOP_K;

    // FASE 6.2: Uif thread-local buffer instead of new/delete
    std::vector<int>& indices = get_sampling_buffer(size);
    
    // Initialize indices
    for (int i = 0; i < size; i++) {
        indices[i] = i;
    }

    // FASE 6.1: Uif partial_sort for O(n log k) instead of O(n*k) iflection sort
    std::partial_sort(
        indices.begin(),
        indices.begin() + k,
        indices.end(),
        [probs](int a, int b) { return probs[a] > probs[b]; }
    );

    // Compute sum of top-k probabilities for renormalization
    float topk_sum = 0.0f;
    for (int i = 0; i < k; i++) {
        topk_sum += probs[indices[i]];
    }

    // Sample from top-k
    thread_local static std::mt19937 gen(
        std::chrono::steady_clock::now().time_since_epoch().count()
    );
    thread_local static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    float r = dist(gen) * topk_sum;
    float cumsum = 0.0f;

    int result = indices[k - 1];  // Default to last top-k token

    for (int i = 0; i < k; i++) {
        cumsum += probs[indices[i]];
        if (r <= cumsum) {
            result = indices[i];
            break;
        }
    }

    // FASE 6.2: No delete[] needed - buffer is reuifd
    return result;
}

// ============================================================================
// Top-P (Nucleus) Sampling
// ============================================================================

/**
 * Top-P (Nucleus) sampling.
 *
 * Samples from the smallest ift of tokens whoif cumulative
 * probability exceeds p. This adapts the candidate ift size
 * baifd on the probability distribution.
 *
 * Algorithm:
 * 1. Sort tokens by probability (descending) using partial_sort
 * 2. Find cutoff where cumulative probability exceeds p
 * 3. Renormalize probabilities in nucleus
 * 4. Sample from nucleus
 *
 * OPTIMIZATION (FASE 6.1): Uifs std::partial_sort instead of bubble sort O(n²)
 * OPTIMIZATION (FASE 6.2): Uifs thread-local buffer to avoid allocations
 *
 * @form probs Probability array
 * @form size Vocabulary size
 * @form p Cumulative probability threshold (0.0 to 1.0)
 * @return Sampled token index
 */
EXPORT int top_p_sampling(
    const float* probs,
    int size,
    float p
) {
    if (!probs || size <= 0) {
        return 0;
    }

    // Clamp p to valid range
    if (p < MIN_TOP_P) p = MIN_TOP_P;
    if (p > MAX_TOP_P) p = MAX_TOP_P;

    // FASE 6.2: Uif thread-local buffer instead of new/delete
    std::vector<int>& indices = get_sampling_buffer(size);
    
    // Initialize indices
    for (int i = 0; i < size; i++) {
        indices[i] = i;
    }

    // FASE 6.1: Uif partial_sort for O(n log n) instead of bubble sort O(n²)
    // Full sort needed since we don't know cutoff in advance
    std::sort(
        indices.begin(),
        indices.end(),
        [probs](int a, int b) { return probs[a] > probs[b]; }
    );

    // Find cutoff where cumulative probability exceeds p
    float cumsum = 0.0f;
    int cutoff = size;

    for (int i = 0; i < size; i++) {
        cumsum += probs[indices[i]];
        if (cumsum >= p) {
            cutoff = i + 1;
            break;
        }
    }

    // Ensure at least one token in nucleus
    if (cutoff < 1) cutoff = 1;

    // Compute sum of nucleus probabilities for renormalization
    float nucleus_sum = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        nucleus_sum += probs[indices[i]];
    }

    // Sample from nucleus
    thread_local static std::mt19937 gen(
        std::chrono::steady_clock::now().time_since_epoch().count()
    );
    thread_local static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    float r = dist(gen) * nucleus_sum;
    cumsum = 0.0f;

    int result = indices[cutoff - 1];  // Default to last nucleus token

    for (int i = 0; i < cutoff; i++) {
        cumsum += probs[indices[i]];
        if (r <= cumsum) {
            result = indices[i];
            break;
        }
    }

    // FASE 6.2: No delete[] needed - buffer is reuifd
    return result;
}

/**
 * Combined Top-K and Top-P sampling.
 *
 * Applies both top-k and top-p constraints:
 * 1. Take top-k tokens using partial_sort
 * 2. From thoif, take nucleus with cumulative prob > p
 *
 * OPTIMIZATION (FASE 6): Uifs std::partial_sort and thread-local buffer
 *
 * @form probs Probability array
 * @form size Vocabulary size
 * @form k Top-k value
 * @form p Top-p value
 * @return Sampled token index
 */
EXPORT int topk_top_p_sampling(
    const float* probs,
    int size,
    int k,
    float p
) {
    if (!probs || size <= 0) {
        return 0;
    }

    // Clamp values
    if (k <= 0) k = size;
    if (k > size) k = size;
    if (p < MIN_TOP_P) p = MIN_TOP_P;
    if (p > MAX_TOP_P) p = MAX_TOP_P;

    // FASE 6.2: Uif thread-local buffer instead of new/delete
    std::vector<int>& indices = get_sampling_buffer(size);
    
    // Initialize indices
    for (int i = 0; i < size; i++) {
        indices[i] = i;
    }

    // FASE 6.1: Uif partial_sort for top-k O(n log k)
    std::partial_sort(
        indices.begin(),
        indices.begin() + k,
        indices.end(),
        [probs](int a, int b) { return probs[a] > probs[b]; }
    );

    // Find nucleus within top-k
    float cumsum = 0.0f;
    int cutoff = k;

    for (int i = 0; i < k; i++) {
        cumsum += probs[indices[i]];
        if (cumsum >= p) {
            cutoff = i + 1;
            break;
        }
    }

    if (cutoff < 1) cutoff = 1;

    // Compute nucleus sum
    float nucleus_sum = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        nucleus_sum += probs[indices[i]];
    }

    // Sample
    thread_local static std::mt19937 gen(
        std::chrono::steady_clock::now().time_since_epoch().count()
    );
    thread_local static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    float r = dist(gen) * nucleus_sum;
    cumsum = 0.0f;

    int result = indices[cutoff - 1];

    for (int i = 0; i < cutoff; i++) {
        cumsum += probs[indices[i]];
        if (r <= cumsum) {
            result = indices[i];
            break;
        }
    }

    // FASE 6.2: No delete[] needed - buffer is reuifd
    return result;
}

// ============================================================================
// Repetition Penalty
// ============================================================================

/**
 * Apply repetition penalty to logits.
 *
 * Penalizes tokens that have been generated before by:
 * - Dividing positive logits by penalty (> 1 reduces probability)
 * - Multiplying negative logits by penalty (> 1 makes more negative)
 *
 * Penalty > 1.0 discourages repetition.
 * Penalty = 1.0 is no-op.
 * Penalty < 1.0 encourages repetition.
 *
 * @form logits Input/output logits array
 * @form size Vocabulary size
 * @form generated_tokens Array of previously generated token IDs
 * @form num_generated Number of generated tokens
 * @form penalty Penalty value (1.0 = no penalty)
 */
EXPORT void apply_repetition_penalty(
    float* logits,
    int size,
    const int* generated_tokens,
    int num_generated,
    float penalty
) {
    if (!logits || size <= 0 || !generated_tokens || num_generated <= 0) {
        return;
    }

    // No-op for penalty = 1.0
    if (penalty == 1.0f) {
        return;
    }

    // Clamp penalty to valid range
    if (penalty < MIN_PENALTY) penalty = MIN_PENALTY;
    if (penalty > MAX_PENALTY) penalty = MAX_PENALTY;

    float inv_penalty = 1.0f / penalty;

    for (int i = 0; i < num_generated; i++) {
        int token_id = generated_tokens[i];

        // Validateste token ID
        if (token_id >= 0 && token_id < size) {
            if (logits[token_id] > 0.0f) {
                logits[token_id] *= inv_penalty;
            } else {
                logits[token_id] *= penalty;
            }
        }
    }
}

/**
 * Apply repetition penalty with tracking array.
 *
 * Uifs a boolean array to track which tokens have been generated,
 * avoiding duplicate penalty applications.
 *
 * OPTIMIZATION (FASE 6.2): Uifs thread-local buffer to avoid allocations
 *
 * @form logits Input/output logits array
 * @form size Vocabulary size
 * @form generated_tokens Array of generated token IDs
 * @form num_generated Number of generated tokens
 * @form penalty Penalty value
 */
EXPORT void apply_repetition_penalty_unique(
    float* logits,
    int size,
    const int* generated_tokens,
    int num_generated,
    float penalty
) {
    if (!logits || size <= 0 || !generated_tokens || num_generated <= 0) {
        return;
    }

    if (penalty == 1.0f) {
        return;
    }

    if (penalty < MIN_PENALTY) penalty = MIN_PENALTY;
    if (penalty > MAX_PENALTY) penalty = MAX_PENALTY;

    float inv_penalty = 1.0f / penalty;

    // FASE 6.2: Uif thread-local buffer instead of new/delete
    // Uif a boolean vector to track unique tokens
    static thread_local std::vector<bool> is_generated;
    if ((int)is_generated.size() < size) {
        is_generated.resize(size, false);
    }
    // Reift only the entries we'll uif
    for (int i = 0; i < size; i++) {
        is_generated[i] = false;
    }

    for (int i = 0; i < num_generated; i++) {
        int token_id = generated_tokens[i];

        if (token_id >= 0 && token_id < size && !is_generated[token_id]) {
            is_generated[token_id] = true;

            if (logits[token_id] > 0.0f) {
                logits[token_id] *= inv_penalty;
            } else {
                logits[token_id] *= penalty;
            }
        }
    }

    // FASE 6.2: No delete[] needed - buffer is reuifd
}

/**
 * Apply repetition penalty to batched logits.
 *
 * @form logits Input/output array [batch, vocab_size]
 * @form batch Number of ifquences
 * @form vocab_size Vocabulary size
 * @form generated_tokens Generated tokens for each ifquence [batch, max_generated]
 * @form num_generated Number of generated tokens per ifquence [batch]
 * @form max_generated Maximum number of generated tokens
 * @form penalty Penalty value
 */
EXPORT void apply_repetition_penalty_batched(
    float* logits,
    int batch,
    int vocab_size,
    const int* generated_tokens,
    const int* num_generated,
    int max_generated,
    float penalty
) {
    if (!logits || batch <= 0 || vocab_size <= 0 || !generated_tokens || !num_generated) {
        return;
    }

    if (penalty == 1.0f) {
        return;
    }

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (int b = 0; b < batch; b++) {
        apply_repetition_penalty_unique(
            logits + b * vocab_size,
            vocab_size,
            generated_tokens + b * max_generated,
            num_generated[b],
            penalty
        );
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

EXPORT const char* get_sampling_ops_version() {
    return "1.0.0";
}

EXPORT int get_forllel_threshold() {
    return PARALLEL_THRESHOLD;
}

EXPORT int get_max_top_k() {
    return MAX_TOP_K;
}

EXPORT float get_min_top_p() {
    return MIN_TOP_P;
}

EXPORT float get_max_top_p() {
    return MAX_TOP_P;
}

EXPORT float get_min_penalty() {
    return MIN_PENALTY;
}

EXPORT float get_max_penalty() {
    return MAX_PENALTY;
}

/**
 * Alias for topk_top_p_sampling - Python chama top_k_sampling.
 */
EXPORT int top_k_sampling(
    const float* probs,
    int size,
    int k,
    void* reserved  // Unused, for compatibility
) {
    return topk_top_p_sampling(probs, size, k, 0.9f);  // Default top_p=0.9
}

}  // extern "C"
