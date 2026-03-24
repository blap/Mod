/**
 * Qwen3-VL-2B Generation - C++ Implementation
 *
 * Auto-regressive text generation for Qwen3-VL-2B model.
 */

#include "generation.h"
#include "sampling.h"
#include "exports.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

// Forward declarations from lazy_model_loader
// Note: These functions are called via Python wrapper, not directly linked
#ifdef __cplusplus
extern "C" {
#endif

// From lazy_model_loader.h
typedef void* LazyModelLoader;
typedef struct Tensor {
    float* data;
    int* shape;
    int ndim;
    size_t size;
} Tensor;

// Model forward functions (declared as extern, linked at runtime via Python)
extern Tensor* forward_embedding(void* loader, const int32_t* input_ids, size_t batch_size, size_t seq_len);
extern Tensor* forward_layer(void* loader, int layer_idx, Tensor* hidden);
extern Tensor* forward_lm_head(void* loader, Tensor* hidden);
extern void free_tensor(Tensor* tensor);

#ifdef __cplusplus
}
#endif

// ============================================================================
// Helper Functions
// ============================================================================

static GenerationConfig get_default_config_internal(void) {
    GenerationConfig config;
    config.max_new_tokens = DEFAULT_MAX_NEW_TOKENS;
    config.temperature = DEFAULT_TEMPERATURE;
    config.top_p = DEFAULT_TOP_P;
    config.top_k = DEFAULT_TOP_K;
    config.repetition_penalty = DEFAULT_REPETITION_PENALTY;
    config.eos_token_id = QWEN_EOS_TOKEN;
    config.pad_token_id = QWEN_PAD_TOKEN;
    config.do_sample = 1;
    config.seed = 42;
    return config;
}

// ============================================================================
// Creation / Destruction
// ============================================================================

GenerationEngine* create_generation_engine(
    void* model,
    QwenTokenizer* tokenizer
) {
    if (!model || !tokenizer) {
        fprintf(stderr, "[Generation] ERROR: model or tokenizer is NULL\n");
        return NULL;
    }
    
    GenerationEngine* engine = (GenerationEngine*)calloc(1, sizeof(GenerationEngine));
    if (!engine) {
        fprintf(stderr, "[Generation] ERROR: Failed to allocate engine\n");
        return NULL;
    }
    
    engine->model = model;
    engine->tokenizer = tokenizer;
    engine->config = get_default_config_internal();
    
    // Initialize RNG
    engine->rng_state = rng_init(engine->config.seed);
    
    // Initialize state
    engine->state.input_ids = NULL;
    engine->state.input_len = 0;
    engine->state.generated_ids = NULL;
    engine->state.generated_len = 0;
    engine->state.logits = NULL;
    engine->state.vocab_size = tokenizer_get_vocab_size(tokenizer);
    engine->state.finished = 0;
    engine->state.stop_reason[0] = '\0';
    engine->state.total_time_ms = 0;
    engine->state.tokens_generated = 0;
    
    printf("[Generation] Engine created (vocab_size=%zu)\n", engine->state.vocab_size);
    return engine;
}

void destroy_generation_engine(GenerationEngine* engine) {
    if (!engine) return;
    
    // Free state
    if (engine->state.input_ids) {
        free_int_array(engine->state.input_ids);
    }
    if (engine->state.generated_ids) {
        free_int_array(engine->state.generated_ids);
    }
    if (engine->state.logits) {
        free(engine->state.logits);
    }
    
    // Free RNG
    if (engine->rng_state) {
        rng_free(engine->rng_state);
    }
    
    free(engine);
}

// ============================================================================
// Configuration
// ============================================================================

GenerationConfig get_default_config(void) {
    return get_default_config_internal();
}

void generation_set_config(
    GenerationEngine* engine,
    GenerationConfig config
) {
    if (!engine) return;
    
    engine->config = config;
    
    // Update special tokens from tokenizer
    if (engine->tokenizer) {
        engine->config.eos_token_id = tokenizer_get_eos(engine->tokenizer);
        engine->config.pad_token_id = tokenizer_get_pad(engine->tokenizer);
    }
}

void generation_reset(GenerationEngine* engine) {
    if (!engine) return;
    
    // Free input_ids
    if (engine->state.input_ids) {
        free_int_array(engine->state.input_ids);
        engine->state.input_ids = NULL;
    }
    engine->state.input_len = 0;
    
    // Free generated_ids
    if (engine->state.generated_ids) {
        free_int_array(engine->state.generated_ids);
        engine->state.generated_ids = NULL;
    }
    engine->state.generated_len = 0;
    
    // Free logits
    if (engine->state.logits) {
        free(engine->state.logits);
        engine->state.logits = NULL;
    }
    
    engine->state.finished = 0;
    engine->state.stop_reason[0] = '\0';
    engine->state.total_time_ms = 0;
    engine->state.tokens_generated = 0;
}

// ============================================================================
// Generate Next Token
// ============================================================================

int32_t generate_next_token(GenerationEngine* engine) {
    if (!engine || engine->state.finished) {
        return -1;
    }
    
    // Note: Forward pass is now handled by Python wrapper
    // This function expects engine->state.logits to be pre-filled
    
    clock_t start_time = clock();
    
    // 1. Extract logits for last token (already computed by Python wrapper)
    size_t vocab_size = engine->state.vocab_size;
    
    // Reallocate logits buffer if needed
    if (!engine->state.logits || engine->state.vocab_size != vocab_size) {
        engine->state.logits = (float*)realloc(engine->state.logits, vocab_size * sizeof(float));
        engine->state.vocab_size = vocab_size;
    }
    
    // 2. Apply repetition penalty
    if (engine->config.repetition_penalty != 1.0f && engine->state.generated_len > 0) {
        apply_repetition_penalty(
            engine->state.logits,
            vocab_size,
            engine->state.generated_ids,
            engine->state.generated_len,
            engine->config.repetition_penalty
        );
    }
    
    // 3. Sampling
    int32_t next_token;
    
    if (engine->config.do_sample) {
        if (engine->config.top_k > 0) {
            next_token = top_k_sampling(
                engine->state.logits,
                vocab_size,
                engine->config.top_k,
                engine->rng_state
            );
        } else if (engine->config.top_p > 0.0f && engine->config.top_p < 1.0f) {
            next_token = top_p_sampling(
                engine->state.logits,
                vocab_size,
                engine->config.top_p,
                engine->rng_state
            );
        } else {
            next_token = temperature_sampling(
                engine->state.logits,
                vocab_size,
                engine->config.temperature,
                engine->rng_state
            );
        }
    } else {
        // Greedy
        next_token = greedy_sampling(engine->state.logits, vocab_size);
    }
    
    // 4. Append generated token
    engine->state.generated_ids = (int32_t*)realloc(
        engine->state.generated_ids,
        (engine->state.generated_len + 1) * sizeof(int32_t)
    );
    engine->state.generated_ids[engine->state.generated_len] = next_token;
    engine->state.generated_len++;
    engine->state.tokens_generated++;
    
    // 5. Append to input_ids for next iteration
    engine->state.input_ids = (int32_t*)realloc(
        engine->state.input_ids,
        (engine->state.input_len + 1) * sizeof(int32_t)
    );
    engine->state.input_ids[engine->state.input_len] = next_token;
    engine->state.input_len++;
    
    // 6. Check stop conditions
    if (next_token == engine->config.eos_token_id) {
        engine->state.finished = 1;
        strcpy(engine->state.stop_reason, "eos_token");
    } else if (engine->state.generated_len >= (size_t)engine->config.max_new_tokens) {
        engine->state.finished = 1;
        strcpy(engine->state.stop_reason, "max_length");
    }
    
    // Calculate time
    clock_t end_time = clock();
    float elapsed_ms = (float)(end_time - start_time) * 1000.0f / CLOCKS_PER_SEC;
    engine->state.total_time_ms += elapsed_ms;
    
    return next_token;
}

// ============================================================================
// Generate (Blocking)
// ============================================================================

char* generate(
    GenerationEngine* engine,
    const char* prompt,
    size_t* output_len
) {
    if (!engine || !prompt) {
        if (output_len) *output_len = 0;
        return NULL;
    }
    
    printf("[Generation] Starting generation for: \"%s\"\n", prompt);
    
    // 1. Tokenize prompt
    size_t num_tokens;
    int32_t* prompt_tokens = encode(
        engine->tokenizer,
        prompt,
        &num_tokens,
        1,  // add_bos
        0   // add_eos
    );
    
    if (!prompt_tokens || num_tokens == 0) {
        fprintf(stderr, "[Generation] ERROR: Tokenization failed\n");
        if (output_len) *output_len = 0;
        return NULL;
    }
    
    printf("[Generation] Prompt tokens: %zu\n", num_tokens);
    
    // 2. Reset state
    generation_reset(engine);
    engine->state.input_ids = prompt_tokens;
    engine->state.input_len = num_tokens;
    
    // 3. Generate tokens
    clock_t start_time = clock();
    
    int32_t token;
    int progress_counter = 0;
    
    while ((token = generate_next_token(engine)) != -1) {
        progress_counter++;
        
        // Print progress every 10 tokens
        if (progress_counter % 10 == 0) {
            printf("  Generated: %zu tokens...\n", engine->state.generated_len);
        }
    }
    
    clock_t end_time = clock();
    float total_time = (float)(end_time - start_time) / CLOCKS_PER_SEC;
    
    printf("[Generation] Completed: %zu tokens in %.2fs (%.2f tokens/sec)\n",
           engine->state.generated_len,
           total_time,
           total_time > 0 ? engine->state.generated_len / total_time : 0);
    printf("[Generation] Stop reason: %s\n", engine->state.stop_reason);
    
    // 4. Decode generated text
    char* output = decode(
        engine->tokenizer,
        engine->state.generated_ids,
        engine->state.generated_len
    );
    
    if (output_len) {
        *output_len = engine->state.generated_len;
    }
    
    return output;
}

// ============================================================================
// Status / Info
// ============================================================================

int generation_is_finished(const GenerationEngine* engine) {
    return engine ? engine->state.finished : 1;
}

char* get_generated_text(GenerationEngine* engine) {
    if (!engine || engine->state.generated_len == 0) {
        return NULL;
    }
    
    return decode(
        engine->tokenizer,
        engine->state.generated_ids,
        engine->state.generated_len
    );
}

size_t get_generation_count(const GenerationEngine* engine) {
    return engine ? engine->state.generated_len : 0;
}

void get_generation_stats(
    const GenerationEngine* engine,
    float* tokens_per_sec,
    float* total_time_ms
) {
    if (!engine) {
        if (tokens_per_sec) *tokens_per_sec = 0;
        if (total_time_ms) *total_time_ms = 0;
        return;
    }
    
    if (total_time_ms) {
        *total_time_ms = engine->state.total_time_ms;
    }
    
    if (tokens_per_sec) {
        if (engine->state.total_time_ms > 0) {
            *tokens_per_sec = (float)engine->state.tokens_generated / 
                              (engine->state.total_time_ms / 1000.0f);
        } else {
            *tokens_per_sec = 0;
        }
    }
}
