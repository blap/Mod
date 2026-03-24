// swiglu_tensor_direct.cpp
// Compilar junto com swiglu_mlp.cpp

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

/**
 * Qwen3 SwiGLU MLP forward pass com tensores diretos (SEM CONVERSÃO PYTHON!)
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
    // Temporary buffers
    float* gate_out = (float*)malloc(B * S * intermediate_size * sizeof(float));
    float* up_out = (float*)malloc(B * S * intermediate_size * sizeof(float));
    float* swiglu_out = (float*)malloc(B * S * intermediate_size * sizeof(float));
    
    const int total_tokens = B * S;
    
    // Step 1: Gate projection + SiLU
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
    }
    
    // Step 2: Up projection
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
    }
    
    // Step 3: SwiGLU (element-wise multiply)
    for (int i = 0; i < total_tokens * intermediate_size; i++) {
        swiglu_out[i] = gate_out[i] * up_out[i];
    }
    
    // Step 4: Down projection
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
    }
    
    // Free buffers
    free(gate_out);
    free(up_out);
    free(swiglu_out);
}

/**
 * Get version
 */
EXPORT const char* get_swiglu_tensor_direct_version() {
    return "1.0.0 (tensor direct, no fallback)";
}
