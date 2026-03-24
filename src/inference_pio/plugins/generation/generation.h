/**
 * Qwen3-VL-2B Generation - C API
 *
 * Auto-regressive text generation for Qwen3-VL-2B model.
 * 
 * Features:
 * - Greedy decoding
 * - Top-K sampling
 * - Top-P (nucleus) sampling
 * - Temperature scaling
 * - Repetition penalty
 * - Streaming generation
 *
 * Usage:
 *   GenerationEngine* engine = create_generation_engine(model, tokenizer);
 *   GenerationConfig config = get_default_config();
 *   config.max_new_tokens = 512;
 *   config.temperature = 0.7f;
 *   generation_set_config(engine, config);
 *   
 *   char* response = generate(engine, "Hello, how are you?", &output_len);
 *   
 *   destroy_generation_engine(engine);
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libgeneration.dll generation.cpp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libgeneration.so generation.cpp -std=c++17
 */

#ifndef GENERATION_H
#define GENERATION_H

#include <stddef.h>
#include <stdint.h>
#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Constants
// ============================================================================

#define MAX_GENERATION_LENGTH 4096
#define DEFAULT_MAX_NEW_TOKENS 512
#define DEFAULT_TEMPERATURE 0.7f
#define DEFAULT_TOP_P 0.9f
#define DEFAULT_TOP_K 40
#define DEFAULT_REPETITION_PENALTY 1.1f

// ============================================================================
// Data Structures
// ============================================================================

/**
 * Generation configuration.
 */
typedef struct GenerationConfig {
    int32_t max_new_tokens;       // Maximum tokens to generate
    float temperature;            // Sampling temperature (0.0 = greedy)
    float top_p;                  // Top-p (nucleus) sampling threshold
    int32_t top_k;                // Top-k sampling (-1 = disabled)
    float repetition_penalty;     // Repetition penalty (1.0 = no penalty)
    int32_t eos_token_id;         // End of sequence token ID
    int32_t pad_token_id;         // Padding token ID
    int do_sample;                // 1 = sampling, 0 = greedy
    int32_t seed;                 // Random seed
} GenerationConfig;

/**
 * Generation state.
 */
typedef struct GenerationState {
    int32_t* input_ids;           // Input token IDs
    size_t input_len;             // Input length
    
    int32_t* generated_ids;       // Generated token IDs
    size_t generated_len;         // Number of generated tokens
    
    float* logits;                // Current logits
    size_t vocab_size;            // Vocabulary size
    
    int finished;                 // 1 = generation finished
    char stop_reason[64];         // Reason for stopping
    
    float total_time_ms;          // Total generation time in ms
    size_t tokens_generated;      // Total tokens generated
} GenerationState;

/**
 * Generation engine.
 */
typedef struct GenerationEngine {
    void* model;                  // Pointer to model (lazy_model_loader)
    QwenTokenizer* tokenizer;     // Tokenizer instance
    GenerationConfig config;      // Generation config
    GenerationState state;        // Current state
    void* rng_state;              // RNG state
} GenerationEngine;

// ============================================================================
// Creation / Destruction
// ============================================================================

/**
 * Create generation engine.
 *
 * @param model Pointer to model (lazy_model_loader handle)
 * @param tokenizer Pointer to tokenizer
 * @return Generation engine, or NULL on failure
 */
GenerationEngine* create_generation_engine(
    void* model,
    QwenTokenizer* tokenizer
);

/**
 * Destroy generation engine.
 *
 * @param engine Generation engine to destroy
 */
void destroy_generation_engine(GenerationEngine* engine);

// ============================================================================
// Configuration
// ============================================================================

/**
 * Get default generation config.
 *
 * @return Default configuration
 */
GenerationConfig get_default_config(void);

/**
 * Set generation config.
 *
 * @param engine Generation engine
 * @param config Configuration to set
 */
void generation_set_config(
    GenerationEngine* engine,
    GenerationConfig config
);

/**
 * Reset generation state.
 *
 * @param engine Generation engine
 */
void generation_reset(GenerationEngine* engine);

// ============================================================================
// Generation (Main API)
// ============================================================================

/**
 * Generate text from prompt (blocking).
 *
 * @param engine Generation engine
 * @param prompt Input prompt string
 * @param output_len Output: number of tokens generated
 * @return Generated text (caller must free with free_string())
 */
char* generate(
    GenerationEngine* engine,
    const char* prompt,
    size_t* output_len
);

/**
 * Generate next token (streaming).
 *
 * @param engine Generation engine
 * @return Next token ID, or -1 if finished/error
 */
int32_t generate_next_token(GenerationEngine* engine);

/**
 * Check if generation is finished.
 *
 * @param engine Generation engine
 * @return 1 if finished, 0 otherwise
 */
int generation_is_finished(const GenerationEngine* engine);

/**
 * Get generated text so far.
 *
 * @param engine Generation engine
 * @return Generated text (caller must free with free_string())
 */
char* get_generated_text(GenerationEngine* engine);

/**
 * Get number of tokens generated.
 *
 * @param engine Generation engine
 * @return Number of generated tokens
 */
size_t get_generation_count(const GenerationEngine* engine);

/**
 * Get generation statistics.
 *
 * @param engine Generation engine
 * @param tokens_per_sec Output: tokens per second
 * @param total_time_ms Output: total time in milliseconds
 */
void get_generation_stats(
    const GenerationEngine* engine,
    float* tokens_per_sec,
    float* total_time_ms
);

#ifdef __cplusplus
}
#endif

#endif // GENERATION_H
