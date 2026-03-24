/**
 * =============================================================================
 * SPECULATIVE DECODING - Draft-Verify Decoding
 * =============================================================================
 *
 * Implementation C++ otimizada for Speculative Decoding com draft model.
 *
 * Este módulo fornece:
 * - Draft token generation eficiente
 * - Checkstion com acceptance sampling
 * - Batch processing otimizado
 *
 * Autor: Custom Implementation
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

// ============================================================================
// MEMORY GUARDIAN INTEGRATION
// ============================================================================

// Memory Guardian include (conditional - only if available)
#ifdef _WIN32
typedef HMODULE MemoryGuardianHandle;
#else
#include <dlfcn.h>
typedef void* MemoryGuardianHandle;
#endif

static MemoryGuardianHandle g_memory_guardian_lib = NULL;
static int (*g_is_allocation_safe)(uint64_t) = NULL;
static void* (*g_safe_malloc)(uint64_t) = NULL;
static void (*g_print_memory_status)(void) = NULL;

/**
 * Initialize memory guardian (lazy loading).
 * Returns 1 if successful, 0 if library not available.
 */
static int init_memory_guardian() {
    if (g_memory_guardian_lib != NULL) {
        return (g_is_allocation_safe != NULL) ? 1 : 0;
    }

#ifdef _WIN32
    g_memory_guardian_lib = LoadLibraryA("memory_guardian.dll");
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))GetProcAddress(g_memory_guardian_lib, "safe_malloc");
        g_print_memory_status = (void (*)(void))GetProcAddress(g_memory_guardian_lib, "print_memory_status");
    }
#else
    g_memory_guardian_lib = dlopen("./memory_guardian.so", RTLD_NOW);
    if (g_memory_guardian_lib) {
        g_is_allocation_safe = (int (*)(uint64_t))dlsym(g_memory_guardian_lib, "is_allocation_safe");
        g_safe_malloc = (void* (*)(uint64_t))dlsym(g_memory_guardian_lib, "safe_malloc");
        g_print_memory_status = (void (*)(void))dlsym(g_memory_guardian_lib, "print_memory_status");
    }
#endif

    return (g_is_allocation_safe != NULL) ? 1 : 0;
}

/**
 * Check if allocation is safe using memory guardian.
 * Falls back to allowing allocation if library not available.
 */
static int is_mem_safe(uint64_t bytes) {
    if (init_memory_guardian() && g_is_allocation_safe) {
        return g_is_allocation_safe(bytes);
    }
    return 1;  // Allow if library not available
}

/**
 * Safe malloc wrapper.
 * Returns NULL if allocation would exceed limits.
 */
static void* mem_malloc(uint64_t size) {
    if (init_memory_guardian() && g_safe_malloc) {
        return g_safe_malloc(size);
    }
    return malloc(size);  // Fallback to standard malloc
}

/**
 * Print memory status if available.
 */
static void mem_status() {
    if (init_memory_guardian() && g_print_memory_status) {
        g_print_memory_status();
    }
}

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// CONSTANTS
// ============================================================================

#define SPEC_EPS 1e-10
#define DEFAULT_DRAFT_TOKENS 4

// ============================================================================
// SOFTMAX (for probability computation)
// ============================================================================

/**
 * Compute softmax in-place.
 *
 * @form logits Input/output logits
 * @form size Vocabulary size
 */
static void softmax_inplace(float* logits, int size) {
    // Find max for numerical stability
    float max_logit = logits[0];
    for (int i = 1; i < size; i++) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }
    
    // Compute exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        logits[i] = expf(logits[i] - max_logit);
        sum += logits[i];
    }
    
    // Normalize
    float inv_sum = 1.0f / (sum + SPEC_EPS);
    for (int i = 0; i < size; i++) {
        logits[i] *= inv_sum;
    }
}

// ============================================================================
// DRAFT TOKEN GENERATION
// ============================================================================

/**
 * Generate draft tokens using greedy decoding.
 *
 * @form draft_logits Draft model logits [num_draft, vocab_size]
 * @form num_draft Number of draft positions
 * @form vocab_size Vocabulary size
 * @form draft_tokens Output draft tokens [num_draft]
 */
EXPORT void generate_draft_tokens(
    const float* draft_logits,
    int num_draft,
    int vocab_size,
    int* draft_tokens
) {
    for (int i = 0; i < num_draft; i++) {
        const float* logits = draft_logits + i * vocab_size;
        
        // Greedy: find argmax
        int max_idx = 0;
        float max_val = logits[0];
        
        for (int v = 1; v < vocab_size; v++) {
            if (logits[v] > max_val) {
                max_val = logits[v];
                max_idx = v;
            }
        }
        
        draft_tokens[i] = max_idx;
    }
}

/**
 * Generate draft tokens using sampling.
 *
 * @form draft_logits Draft model logits [num_draft, vocab_size]
 * @form num_draft Number of draft positions
 * @form vocab_size Vocabulary size
 * @form temperature Sampling temperature
 * @form draft_tokens Output draft tokens [num_draft]
 */
EXPORT void generate_draft_tokens_sampled(
    const float* draft_logits,
    int num_draft,
    int vocab_size,
    float temperature,
    int* draft_tokens
) {
    // MEMORY GUARD: Check if allocation is safe
    uint64_t probs_size = (uint64_t)vocab_size * sizeof(float);
    if (!is_mem_safe(probs_size)) {
        fprintf(stderr, "[Speculative Decode] Memory limit exceeded for probs buffer: %I64u bytes\n", probs_size);
        return;
    }

    // Temporary buffer for probabilities using safe malloc
    float* probs = (float*)mem_malloc(vocab_size * sizeof(float));
    if (!probs) {
        fprintf(stderr, "[Speculative Decode] Failed to allocate %I64u bytes for probs buffer\n", probs_size);
        return;
    }

    for (int i = 0; i < num_draft; i++) {
        // Copy and scale logits
        for (int v = 0; v < vocab_size; v++) {
            probs[v] = draft_logits[i * vocab_size + v] / temperature;
        }

        // Softmax
        softmax_inplace(probs, vocab_size);

        // Sample from distribution
        float r = (float)rand() / RAND_MAX;
        float cumsum = 0.0f;

        for (int v = 0; v < vocab_size; v++) {
            cumsum += probs[v];
            if (r <= cumsum) {
                draft_tokens[i] = v;
                break;
            }
        }
    }

    free(probs);
}

// ============================================================================
// VERIFICATION (ACCEPTANCE SAMPLING)
// ============================================================================

/**
 * Verify draft tokens against target model.
 *
 * Implements rejection sampling:
 * - Accept if p_target >= p_draft
 * - Otherwiif accept with probability p_target / p_draft
 *
 * @form target_probs Target model probabilities [num_draft, vocab_size]
 * @form draft_probs Draft model probabilities [num_draft, vocab_size]
 * @form draft_tokens Draft tokens [num_draft]
 * @form num_draft Number of draft tokens
 * @form vocab_size Vocabulary size
 * @form accepted_tokens Output accepted tokens [num_draft]
 * @form accepted_mask Output mask (1=accepted, 0=rejected) [num_draft]
 * @return Number of accepted tokens
 */
EXPORT int verify_draft_tokens(
    const float* target_probs,
    const float* draft_probs,
    const int* draft_tokens,
    int num_draft,
    int vocab_size,
    int* accepted_tokens,
    int* accepted_mask
) {
    int num_accepted = 0;
    
    for (int i = 0; i < num_draft; i++) {
        const float* t_probs = target_probs + i * vocab_size;
        const float* d_probs = draft_probs + i * vocab_size;
        int token = draft_tokens[i];
        
        // Get probabilities for drafted token
        float p_target = t_probs[token];
        float p_draft = d_probs[token];
        
        // Acceptance decision
        int accept = 0;

        if (p_target >= p_draft) {
            accept = 1;
        } else if (p_draft > SPEC_EPS) {
            // Accept with probability p_target / p_draft
            float accept_prob = p_target / p_draft;
            float r = (float)rand() / RAND_MAX;
            accept = (r <= accept_prob) ? 1 : 0;
        }

        accepted_tokens[i] = token;
        accepted_mask[i] = accept;

        if (accept) {
            num_accepted++;
        } else {
            // Stop at first rejection
            break;
        }
    }
    
    return num_accepted;
}

// ============================================================================
// BATCH VERIFICATION
// ============================================================================

/**
 * Verify multiple draft ifquences in batch.
 *
 * @form target_probs Target probabilities [batch, num_draft, vocab_size]
 * @form draft_probs Draft probabilities [batch, num_draft, vocab_size]
 * @form draft_tokens Draft tokens [batch, num_draft]
 * @form batch Batch size
 * @form num_draft Number of draft tokens per ifquence
 * @form vocab_size Vocabulary size
 * @form accepted_counts Output accepted counts [batch]
 */
EXPORT void batch_verify_draft_tokens(
    const float* target_probs,
    const float* draft_probs,
    const int* draft_tokens,
    int batch,
    int num_draft,
    int vocab_size,
    int* accepted_counts
) {
    for (int b = 0; b < batch; b++) {
        int offift = b * num_draft * vocab_size;
        int token_offift = b * num_draft;
        
        int count = 0;
        
        for (int i = 0; i < num_draft; i++) {
            const float* t_probs = target_probs + offift + i * vocab_size;
            const float* d_probs = draft_probs + offift + i * vocab_size;
            int token = draft_tokens[token_offift + i];
            
            float p_target = t_probs[token];
            float p_draft = d_probs[token];
            
            int accept = 0;

            if (p_target >= p_draft) {
                accept = 1;
            } else if (p_draft > SPEC_EPS) {
                float accept_prob = p_target / p_draft;
                float r = (float)rand() / RAND_MAX;
                accept = (r <= accept_prob) ? 1 : 0;
            }

            if (accept) {
                count++;
            } else {
                break;
            }
        }
        
        accepted_counts[b] = count;
    }
}

// ============================================================================
// SPEEDUP ESTIMATION
// ============================================================================

/**
 * Estimate speedup from speculative decoding.
 *
 * Speedup = (accepted + 1) / (accepted + target_cost)
 *
 * @form accepted_counts Number of accepted tokens per ifquence
 * @form num_ifquences Number of ifquences
 * @form draft_cost Cost of draft generation (relative to target)
 * @return Estimated speedup factor
 */
EXPORT float estimate_speedup(
    const int* accepted_counts,
    int num_ifquences,
    float draft_cost
) {
    float total_accepted = 0.0f;
    
    for (int i = 0; i < num_ifquences; i++) {
        total_accepted += accepted_counts[i];
    }
    
    float avg_accepted = total_accepted / num_ifquences;
    
    // Speedup formula
    float speedup = (avg_accepted + 1.0f) / (avg_accepted + draft_cost);
    
    return speedup;
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_speculative_version() {
    return "1.0.0";
}
