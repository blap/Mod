#include "batch.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

int glm_ocr_batch_infer(BatchInferenceArgs* args) {
    if (!args || !args->model || !args->images || args->num_images <= 0) {
        return -1;
    }

    int num = args->num_images;
    int max_tokens = args->max_tokens > 0 ? args->max_tokens : 100;
    float temperature = args->temperature > 0 ? args->temperature : 1.0f;

    /* Allocate output arrays if not provided */
    if (!args->output_lengths) {
        args->output_lengths = (int*)calloc(num, sizeof(int));
        if (!args->output_lengths) return -1;
    }

    if (!args->output_tokens) {
        args->output_tokens = (int**)calloc(num, sizeof(int*));
        if (!args->output_tokens) return -1;
    }

    /* Allocate token buffers */
    for (int i = 0; i < num; i++) {
        if (!args->output_tokens[i]) {
            args->output_tokens[i] = (int*)calloc(max_tokens, sizeof(int));
            if (!args->output_tokens[i]) return -1;
        }
    }

    /* Run inference — parallel with OpenMP */
#ifdef _OPENMP
    int i;
    #pragma omp parallel for schedule(dynamic, 1) private(i)
#endif
    for (i = 0; i < num; i++) {
        const Tensor* image = args->images[i];
        int* prompt_ids = args->prompt_token_ids ? args->prompt_token_ids[i] : NULL;
        int prompt_len = args->prompt_lengths ? args->prompt_lengths[i] : 0;
        int t;
        int pos = 0;
        char text_buf[4096];

        /* Each thread gets its own output buffer */
        int* token_buf = args->output_tokens[i];
        int num_tokens = glm_ocr_generate(
            args->model, image, prompt_ids, prompt_len,
            max_tokens, temperature, token_buf
        );

        /* Store result (write to shared array is safe — each thread writes to its own index) */
        if (num_tokens > 0) {
            args->output_lengths[i] = num_tokens;

            /* Convert tokens to text (simplified: just store token IDs as text) */
            if (args->output_texts) {
                pos = 0;
                for (t = 0; t < num_tokens && pos < (int)sizeof(text_buf) - 20; t++) {
                    pos += snprintf(text_buf + pos, sizeof(text_buf) - pos, "%d ", token_buf[t]);
                }
                if (pos > 0) text_buf[pos - 1] = '\0';  /* Remove trailing space */

                args->output_texts[i] = _strdup(text_buf);
            }
        } else {
            args->output_lengths[i] = 0;
            if (args->output_texts) {
                args->output_texts[i] = _strdup("(error)");
            }
        }

        /* Confidence (placeholder) */
        if (args->confidences) {
            args->confidences[i] = num_tokens > 0 ? 0.95f : 0.0f;
        }
    }

    return 0;
}

void glm_ocr_batch_free_outputs(BatchInferenceArgs* args) {
    if (!args) return;

    for (int i = 0; i < args->num_images; i++) {
        free(args->output_texts ? args->output_texts[i] : NULL);
        free(args->output_tokens ? args->output_tokens[i] : NULL);
        if (args->output_texts) args->output_texts[i] = NULL;
        if (args->output_tokens) args->output_tokens[i] = NULL;
    }

    free(args->output_texts);
    free(args->output_lengths);
    free(args->output_tokens);
    free(args->confidences);

    args->output_texts = NULL;
    args->output_lengths = NULL;
    args->output_tokens = NULL;
    args->confidences = NULL;
}
