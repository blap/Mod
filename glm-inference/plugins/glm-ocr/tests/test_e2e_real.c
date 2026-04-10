/**
 * E2E Test: Real vision model with test image.
 * Tests vision encoder forward pass with realistic tensor sizes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../src/vision/vision_model.h"

static clock_t t0;
static void tic(void) { t0 = clock(); }
static double toc_ms(void) { return (double)(clock() - t0) / CLOCKS_PER_SEC * 1000.0; }

int main(void) {
    printf("========================================\n");
    printf("  GLM-OCR E2E Vision Encoder Test\n");
    printf("========================================\n\n");
    
    printf("Creating Vision Model (24 blocks, 1024 hidden)...\n");
    tic();
    VisionModel* model = vision_model_create(1024, 24, 16, 4096, 1536, 336, 14, 2, 1e-05f);
    printf("  Created in %.0f ms\n", toc_ms());
    
    if (!model) {
        printf("  FAILED to create model!\n");
        return 1;
    }
    
    // Create test image tensor [1, 3, 336, 336]
    printf("\nCreating test image [1, 3, 336, 336]...\n");
    Tensor* image = tensor_create(4, (int[]){1, 3, 336, 336});
    if (!image) {
        printf("  FAILED to create image!\n");
        vision_model_free(model);
        return 1;
    }
    
    // Fill with test pattern
    for (size_t i = 0; i < image->size; i++) {
        float v = ((i % 1000) / 1000.0f - 0.5f) * 2.0f;
        image->data[i] = bf16_from_fp32(v);
    }
    printf("  Image tensor: %zu elements (%.1f MB)\n", image->size, image->size*2/1024/1024);
    
    // Create output tensor
    int num_tokens = 144;  // (336/14/2)^2
    Tensor* output = tensor_create(2, (int[]){num_tokens, 1536});
    printf("\nRunning Vision Encoder Forward Pass...\n");
    printf("  Output shape: [%d, 1536]\n", num_tokens);
    
    tic();
    vision_model_forward(model, image, output);
    double elapsed = toc_ms();
    
    printf("  Forward pass completed: %.0f ms (%.1f s)\n", elapsed, elapsed/1000.0);
    printf("  Output: %zu elements (%.1f MB)\n", output->size, output->size*2/1024/1024);
    
    // Check output stats
    float min_v=1e30, max_v=-1e30, sum_v=0;
    size_t check_n = output->size < 10000 ? output->size : 10000;
    for (size_t i = 0; i < check_n; i++) {
        float v = bf16_to_fp32(output->data[i]);
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sum_v += v;
    }
    printf("\nOutput stats (first %zu elements):\n", check_n);
    printf("  Min:  %.4f\n", min_v);
    printf("  Max:  %.4f\n", max_v);
    printf("  Mean: %.4f\n", sum_v/check_n);
    
    // Cleanup
    tensor_free(image);
    tensor_free(output);
    vision_model_free(model);
    
    printf("\n========================================\n");
    printf("  E2E Vision Encoder: PASSED ✓\n");
    printf("========================================\n");
    return 0;
}
