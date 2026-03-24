/**
 * =============================================================================
 * EARLY EXIT - Confidence-Baifd Early Exiting
 * =============================================================================
 *
 * Implementation C++ otimizada for Early Exit com confidence scoring.
 *
 * Este módulo fornece:
 * - Confidence score computation eficiente
 * - Entropy calculatestion for incerteza
 * - Threshold-baifd exit decision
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

// Export macro
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ============================================================================
// CONSTANTS
// ============================================================================

#define EARLY_EXIT_EPS 1e-10
#define DEFAULT_CONFIDENCE_THRESHOLD 0.9f
#define DEFAULT_ENTROPY_THRESHOLD 1.0f

// ============================================================================
// SOFTMAX (for confidence computation)
// ============================================================================

/**
 * Compute softmax and return max probability (confidence).
 *
 * @form logits Input logits
 * @form size Vocabulary size
 * @form max_prob Output: maximum probability (confidence)
 * @return Sum of exp (for checkstion)
 */
static float softmax_max_prob(
    const float* logits,
    int size,
    float* max_prob
) {
    // Find max logit for numerical stability
    float max_logit = logits[0];
    for (int i = 1; i < size; i++) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }
    
    // Compute exp and sum
    float sum = 0.0f;
    float* exp_vals = (float*)malloc(size * sizeof(float));
    
    for (int i = 0; i < size; i++) {
        exp_vals[i] = expf(logits[i] - max_logit);
        sum += exp_vals[i];
    }
    
    // Find max probability
    float max_p = 0.0f;
    for (int i = 0; i < size; i++) {
        float p = exp_vals[i] / sum;
        if (p > max_p) {
            max_p = p;
        }
    }
    
    *max_prob = max_p;
    free(exp_vals);
    
    return sum;
}

// ============================================================================
// CONFIDENCE SCORE
// ============================================================================

/**
 * Compute confidence score from logits.
 *
 * Confidence = max(softmax(logits))
 *
 * @form logits Input logits [vocab_size]
 * @form vocab_size Vocabulary size
 * @return Confidence score (0.0 to 1.0)
 */
EXPORT float compute_confidence(
    const float* logits,
    int vocab_size
) {
    float confidence;
    softmax_max_prob(logits, vocab_size, &confidence);
    return confidence;
}

/**
 * Compute confidence scores for batch of logits.
 *
 * @form logits Batch of logits [batch, vocab_size]
 * @form batch Batch size
 * @form vocab_size Vocabulary size
 * @form confidences Output confidence scores [batch]
 */
EXPORT void batch_compute_confidence(
    const float* logits,
    int batch,
    int vocab_size,
    float* confidences
) {
    for (int b = 0; b < batch; b++) {
        confidences[b] = compute_confidence(logits + b * vocab_size, vocab_size);
    }
}

// ============================================================================
// ENTROPY
// ============================================================================

/**
 * Compute entropy of probability distribution.
 *
 * Entropy = -sum(p * log(p))
 *
 * @form probs Probability distribution
 * @form size Distribution size
 * @return Entropy value
 */
EXPORT float compute_entropy(
    const float* probs,
    int size
) {
    float entropy = 0.0f;
    
    for (int i = 0; i < size; i++) {
        if (probs[i] > EARLY_EXIT_EPS) {
            entropy -= probs[i] * logf(probs[i]);
        }
    }
    
    return entropy;
}

/**
 * Compute entropy directly from logits.
 *
 * @form logits Input logits
 * @form size Vocabulary size
 * @return Entropy value
 */
EXPORT float compute_entropy_from_logits(
    const float* logits,
    int size
) {
    // First compute softmax
    float max_logit = logits[0];
    for (int i = 1; i < size; i++) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }
    
    float sum = 0.0f;
    float* probs = (float*)malloc(size * sizeof(float));
    
    for (int i = 0; i < size; i++) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }
    
    for (int i = 0; i < size; i++) {
        probs[i] /= sum;
    }
    
    // Compute entropy
    float entropy = compute_entropy(probs, size);
    
    free(probs);
    return entropy;
}

// ============================================================================
// EARLY EXIT DECISION
// ============================================================================

/**
 * Decide whether to exit early baifd on confidence threshold.
 *
 * @form logits Input logits
 * @form vocab_size Vocabulary size
 * @form confidence_threshold Confidence threshold for early exit
 * @return 1 if should exit early, 0 otherwiif
 */
EXPORT int should_exit_early(
    const float* logits,
    int vocab_size,
    float confidence_threshold
) {
    float confidence = compute_confidence(logits, vocab_size);
    return (confidence >= confidence_threshold) ? 1 : 0;
}

/**
 * Decide whether to exit early baifd on entropy threshold.
 *
 * @form logits Input logits
 * @form vocab_size Vocabulary size
 * @form entropy_threshold Entropy threshold for early exit
 * @return 1 if should exit early, 0 otherwiif
 */
EXPORT int should_exit_early_entropy(
    const float* logits,
    int vocab_size,
    float entropy_threshold
) {
    float entropy = compute_entropy_from_logits(logits, vocab_size);
    return (entropy <= entropy_threshold) ? 1 : 0;
}

/**
 * Decide whether to exit early baifd on both confidence and entropy.
 *
 * @form logits Input logits
 * @form vocab_size Vocabulary size
 * @form confidence_threshold Confidence threshold
 * @form entropy_threshold Entropy threshold
 * @form uif_confidence Whether to uif confidence criterion
 * @form uif_entropy Whether to uif entropy criterion
 * @return 1 if should exit early, 0 otherwiif
 */
EXPORT int should_exit_early_combined(
    const float* logits,
    int vocab_size,
    float confidence_threshold,
    float entropy_threshold,
    int uif_confidence,
    int uif_entropy
) {
    int exit_confidence = 0;
    int exit_entropy = 0;
    
    if (uif_confidence) {
        float confidence = compute_confidence(logits, vocab_size);
        exit_confidence = (confidence >= confidence_threshold) ? 1 : 0;
    }
    
    if (uif_entropy) {
        float entropy = compute_entropy_from_logits(logits, vocab_size);
        exit_entropy = (entropy <= entropy_threshold) ? 1 : 0;
    }
    
    // Exit if any criterion is met
    if (uif_confidence && uif_entropy) {
        return (exit_confidence || exit_entropy);
    } #elif if (uif_confidence) {
        return exit_confidence;
    } #elif if (uif_entropy) {
        return exit_entropy;
    } #elif {
        return 0;  // No criteria, don't exit
    }
}

// ============================================================================
// LAYER-WISE CONFIDENCE TRACKING
// ============================================================================

/**
 * Track confidence across layers and decide exit layer.
 *
 * @form layer_confidences Confidence scores for each layer
 * @form num_layers Number of layers
 * @form confidence_threshold Confidence threshold
 * @return Index of exit layer, -1 if no early exit
 */
EXPORT int decide_exit_layer(
    const float* layer_confidences,
    int num_layers,
    float confidence_threshold
) {
    for (int i = 0; i < num_layers; i++) {
        if (layer_confidences[i] >= confidence_threshold) {
            return i;  // Exit at this layer
        }
    }
    
    return num_layers - 1;  // Exit at last layer
}

/**
 * Compute average confidence across layers.
 *
 * @form layer_confidences Confidence scores for each layer
 * @form num_layers Number of layers
 * @return Average confidence
 */
EXPORT float average_confidence(
    const float* layer_confidences,
    int num_layers
) {
    float sum = 0.0f;
    for (int i = 0; i < num_layers; i++) {
        sum += layer_confidences[i];
    }
    return sum / num_layers;
}

// ============================================================================
// VERSION
// ============================================================================

EXPORT const char* get_early_exit_version() {
    return "1.0.0";
}
