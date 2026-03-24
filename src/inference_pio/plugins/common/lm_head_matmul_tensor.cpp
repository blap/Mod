// lm_head_matmul_tensor.cpp
// Tensor direct version - no Python list conversion!

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

#ifdef _OPENMP
    #include <omp.h>
#endif

/**
 * LM Head MatMul with direct tensor pointers (NO PYTHON LIST CONVERSION!)
 * 
 * Compute logits = hidden @ embed_tokens.T
 * 
 * @param hidden_ptr Pointer to hidden states [B, S, H]
 * @param weight_ptr Pointer to embedding weights [V, H]
 * @param logits_ptr Pointer to output logits [B, S, V]
 * @param B Batch size
 * @param S Sequence length
 * @param H Hidden dimension
 * @param V Vocabulary size
 */
EXPORT void lm_head_matmul_tensor(
    const float* hidden_ptr,
    const float* weight_ptr,
    float* logits_ptr,
    int B, int S, int H, int V
) {
    if (!hidden_ptr || !weight_ptr || !logits_ptr ||
        B <= 0 || S <= 0 || H <= 0 || V <= 0) {
        printf("[LM_HEAD] ERROR: Invalid parameters!\n");
        return;
    }
    
    printf("[LM_HEAD] Starting lm_head_matmul_tensor: B=%d, S=%d, H=%d, V=%d\n", B, S, H, V);
    
    int total_tokens = B * S;
    int total_ops = total_tokens * V;
    
    printf("[LM_HEAD] Total tokens: %d, Total ops: %d\n", total_tokens, total_ops);
    
    // Compute logits = hidden @ embed_tokens.T
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(total_ops > 1000000)
    #endif
    for (int t = 0; t < total_tokens; t++) {
        for (int v = 0; v < V; v++) {
            float sum = 0.0f;
            int hidden_idx = t * H;
            int weight_idx = v * H;
            
            // Dot product: hidden[t,:] @ embed_weights[v,:]
            #ifdef _OPENMP
            // SIMD auto-vectorized
            #endif
            for (int h = 0; h < H; h++) {
                sum += hidden_ptr[hidden_idx + h] * weight_ptr[weight_idx + h];
            }
            
            logits_ptr[t * V + v] = sum;
        }
        
        // Debug print every 100 tokens
        if (t % 100 == 0) {
            printf("[LM_HEAD] Token %d/%d done\n", t, total_tokens);
        }
    }
    
    printf("[LM_HEAD] lm_head_matmul_tensor COMPLETE\n");
}

/**
 * Get version string
 */
EXPORT const char* get_lm_head_matmul_tensor_version() {
    return "1.0.0 (tensor direct)";
}
