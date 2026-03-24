// swiglu_tensor_direct_debug.cpp
// Versão com prints de debug para identificar onde trava

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

/**
 * Qwen3 SwiGLU MLP forward pass com debug prints
 */
EXPORT void qwen3_swiglu_mlp_forward_tensor(
    const float* hidden_ptr,
    const float* gate_w_ptr,
    const float* gate_b_ptr,
    const float* up_w_ptr,
    const float* up_b_ptr,
    const float* down_w_ptr,
    const float* down_b_ptr,
    float* output_ptr,
    int B, int S, int D,
    int intermediate_size
) {
    // DEBUG: Print parâmetros
    printf("[DEBUG] qwen3_swiglu_mlp_forward_tensor START\n");
    printf("[DEBUG] B=%d, S=%d, D=%d, intermediate=%d\n", B, S, D, intermediate_size);
    printf("[DEBUG] hidden_ptr=%p, gate_w_ptr=%p, output_ptr=%p\n", 
           (void*)hidden_ptr, (void*)gate_w_ptr, (void*)output_ptr);
    
    // Temporary buffers
    int total_tokens = B * S;
    int gate_size = total_tokens * intermediate_size;
    
    printf("[DEBUG] Allocating buffers: gate_size=%d\n", gate_size);
    
    float* gate_out = (float*)malloc(gate_size * sizeof(float));
    float* up_out = (float*)malloc(gate_size * sizeof(float));
    float* swiglu_out = (float*)malloc(gate_size * sizeof(float));
    
    if (!gate_out || !up_out || !swiglu_out) {
        printf("[DEBUG] ERROR: malloc failed!\n");
        if (gate_out) free(gate_out);
        if (up_out) free(up_out);
        if (swiglu_out) free(swiglu_out);
        return;
    }
    
    printf("[DEBUG] Buffers allocated OK\n");
    
    // Step 1: Gate projection + SiLU
    printf("[DEBUG] Step 1: Gate projection (total_tokens=%d, D=%d, intermediate=%d)\n", 
           total_tokens, D, intermediate_size);
    
    for (int t = 0; t < total_tokens; t++) {
        const float* hidden_t = hidden_ptr + t * D;
        float* gate_t = gate_out + t * intermediate_size;
        
        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            const float* gate_w_i = gate_w_ptr + i * D;
            
            for (int j = 0; j < D; j++) {
                sum += hidden_t[j] * gate_w_i[j];
            }
            
            if (gate_b_ptr) sum += gate_b_ptr[i];
            
            // SiLU activation
            if (sum < -500.0f) {
                gate_t[i] = 0.0f;
            } else if (sum > 500.0f) {
                gate_t[i] = sum;
            } else {
                float sigmoid = 1.0f / (1.0f + expf(-sum));
                gate_t[i] = sum * sigmoid;
            }
        }
        
        // DEBUG: Print a cada token
        if (t % 100 == 0) {
            printf("[DEBUG] Gate token %d/%d done\n", t, total_tokens);
        }
    }
    
    printf("[DEBUG] Gate projection DONE\n");
    
    // Step 2: Up projection
    printf("[DEBUG] Step 2: Up projection\n");
    
    for (int t = 0; t < total_tokens; t++) {
        const float* hidden_t = hidden_ptr + t * D;
        float* up_t = up_out + t * intermediate_size;
        
        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            const float* up_w_i = up_w_ptr + i * D;
            
            for (int j = 0; j < D; j++) {
                sum += hidden_t[j] * up_w_i[j];
            }
            
            if (up_b_ptr) sum += up_b_ptr[i];
            up_t[i] = sum;
        }
        
        if (t % 100 == 0) {
            printf("[DEBUG] Up token %d/%d done\n", t, total_tokens);
        }
    }
    
    printf("[DEBUG] Up projection DONE\n");
    
    // Step 3: SwiGLU (element-wise multiply)
    printf("[DEBUG] Step 3: SwiGLU multiply (size=%d)\n", gate_size);
    
    for (int i = 0; i < gate_size; i++) {
        swiglu_out[i] = gate_out[i] * up_out[i];
        
        if (i % 10000 == 0) {
            printf("[DEBUG] SwiGLU %d/%d done\n", i, gate_size);
        }
    }
    
    printf("[DEBUG] SwiGLU DONE\n");
    
    // Step 4: Down projection
    printf("[DEBUG] Step 4: Down projection\n");
    
    for (int t = 0; t < total_tokens; t++) {
        const float* swiglu_t = swiglu_out + t * intermediate_size;
        float* output_t = output_ptr + t * D;
        
        for (int i = 0; i < D; i++) {
            float sum = 0.0f;
            const float* down_w_i = down_w_ptr + i * intermediate_size;
            
            for (int j = 0; j < intermediate_size; j++) {
                sum += swiglu_t[j] * down_w_i[j];
            }
            
            if (down_b_ptr) sum += down_b_ptr[i];
            output_t[i] = sum;
        }
        
        if (t % 100 == 0) {
            printf("[DEBUG] Down token %d/%d done\n", t, total_tokens);
        }
    }
    
    printf("[DEBUG] Down projection DONE\n");
    
    // Free buffers
    free(gate_out);
    free(up_out);
    free(swiglu_out);
    
    printf("[DEBUG] Buffers freed. FUNCTION COMPLETE\n");
}
