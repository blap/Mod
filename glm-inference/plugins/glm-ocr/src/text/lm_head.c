#include "lm_head.h"
#include <stdlib.h>

LMHead* lm_head_create(int hidden_size, int vocab_size) {
    LMHead* head = (LMHead*)calloc(1, sizeof(LMHead));
    if (!head) return NULL;

    head->hidden_size = hidden_size;
    head->vocab_size = vocab_size;
    head->linear = linear_create(hidden_size, vocab_size, 0);
    if (!head->linear) {
        free(head);
        return NULL;
    }

    return head;
}

void lm_head_forward(const LMHead* head, const Tensor* hidden_states, Tensor* logits) {
    if (!head || !hidden_states || !logits) return;
    linear_forward(head->linear, hidden_states, logits);
}

void lm_head_free(LMHead* head) {
    if (!head) return;
    linear_free(head->linear);
    free(head);
}
