#ifndef LM_HEAD_H
#define LM_HEAD_H

#include "../core/tensor.h"
#include "../nn/linear.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Language Model Head: projects hidden states to vocabulary logits.
 *
 * Input:  [batch, seq_len, hidden_size]
 * Output: [batch, seq_len, vocab_size]
 */
typedef struct {
    LinearLayer* linear;  /* hidden_size -> vocab_size */
    int hidden_size;
    int vocab_size;
} LMHead;

/**
 * Create an LMHead.
 */
LMHead* lm_head_create(int hidden_size, int vocab_size);

/**
 * Forward pass: hidden states -> logits.
 */
void lm_head_forward(const LMHead* head, const Tensor* hidden_states, Tensor* logits);

/**
 * Free LMHead.
 */
void lm_head_free(LMHead* head);

#ifdef __cplusplus
}
#endif

#endif // LM_HEAD_H
