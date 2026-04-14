#include "sampler.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

/* Simple LCG PRNG for sampling (deterministic, no external deps) */
static unsigned int g_seed = 42;
static void seed_prng(unsigned int s) { g_seed = s; }
static float rand_float(void) {
    g_seed = (1103515245u * g_seed + 12345u) & 0x7FFFFFFFu;
    return (float)g_seed / (float)0x7FFFFFFF;
}

void sampler_apply_temperature(float* logits, int vocab_size, float temperature) {
    if (temperature <= 0.0f) temperature = 1.0f;
    for (int i = 0; i < vocab_size; i++) {
        logits[i] /= temperature;
    }
}

void sampler_softmax(float* logits, int vocab_size) {
    if (vocab_size <= 0) return;

    float max_val = -FLT_MAX;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }

    if (sum > 0.0f) {
        for (int i = 0; i < vocab_size; i++) {
            logits[i] /= sum;
        }
    }
}

int sampler_greedy(const float* logits, int vocab_size) {
    int best_idx = 0;
    float best_val = -FLT_MAX;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return best_idx;
}

/* Comparison function for qsort (descending by logit value) */
typedef struct { float val; int idx; } LogitEntry;
static int cmp_logit_desc(const void* a, const void* b) {
    float va = ((const LogitEntry*)a)->val;
    float vb = ((const LogitEntry*)b)->val;
    return (va < vb) - (va > vb);
}

int sampler_top_k(const float* logits, int vocab_size, int k, float temperature) {
    if (k <= 0) k = 1;
    if (k > vocab_size) k = vocab_size;

    /* Copy and apply temperature */
    float* probs = (float*)malloc(vocab_size * sizeof(float));
    LogitEntry* entries = (LogitEntry*)malloc(vocab_size * sizeof(LogitEntry));
    if (!probs || !entries) {
        free(probs); free(entries);
        return sampler_greedy(logits, vocab_size);
    }

    memcpy(probs, logits, vocab_size * sizeof(float));
    if (temperature > 0.0f) sampler_apply_temperature(probs, vocab_size, temperature);
    sampler_softmax(probs, vocab_size);

    for (int i = 0; i < vocab_size; i++) {
        entries[i].val = probs[i];
        entries[i].idx = i;
    }

    qsort(entries, vocab_size, sizeof(LogitEntry), cmp_logit_desc);

    /* Sample from top-k */
    float cum = 0.0f;
    float r = rand_float();
    int selected = entries[0].idx;
    for (int i = 0; i < k && i < vocab_size; i++) {
        cum += entries[i].val;
        if (r <= cum) {
            selected = entries[i].idx;
            break;
        }
    }

    free(probs);
    free(entries);
    return selected;
}

int sampler_top_p(const float* logits, int vocab_size, float p, float temperature) {
    if (p <= 0.0f || p >= 1.0f) p = 0.9f;

    float* probs = (float*)malloc(vocab_size * sizeof(float));
    LogitEntry* entries = (LogitEntry*)malloc(vocab_size * sizeof(LogitEntry));
    if (!probs || !entries) {
        free(probs); free(entries);
        return sampler_greedy(logits, vocab_size);
    }

    memcpy(probs, logits, vocab_size * sizeof(float));
    if (temperature > 0.0f) sampler_apply_temperature(probs, vocab_size, temperature);
    sampler_softmax(probs, vocab_size);

    for (int i = 0; i < vocab_size; i++) {
        entries[i].val = probs[i];
        entries[i].idx = i;
    }

    qsort(entries, vocab_size, sizeof(LogitEntry), cmp_logit_desc);

    /* Cumulative probability threshold */
    float cum = 0.0f;
    float r = rand_float();
    int selected = entries[0].idx;
    for (int i = 0; i < vocab_size; i++) {
        cum += entries[i].val;
        if (cum >= p || r <= cum) {
            selected = entries[i].idx;
            break;
        }
    }

    free(probs);
    free(entries);
    return selected;
}
