/**
 * Adicionar ao final de swiglu_mlp.cpp (após linha 407)
 * 
 * Função que aceita ponteiros de tensor diretamente (SEM CONVERSÃO PYTHON!)
 */

// ============================================================================
// TENSOR DIRECT FORWARD (SEM CONVERSÃO PYTHON!)
// ============================================================================

/**
 * Qwen3 SwiGLU MLP forward pass com tensores diretos.
 * 
 * Esta função aceita ponteiros de dados diretamente, evitando
 * a conversão lenta Python list → C++ array.
 * 
 * @param hidden_ptr Ponteiro para hidden_states [B, S, D]
 * @param gate_w_ptr Ponteiro para gate_weight [intermediate, D]
 * @param gate_b_ptr Ponteiro para gate_bias [intermediate]
 * @param up_w_ptr Ponteiro para up_weight [intermediate, D]
 * @param up_b_ptr Ponteiro para up_bias [intermediate]
 * @param down_w_ptr Ponteiro para down_weight [D, intermediate]
 * @param down_b_ptr Ponteiro para down_bias [D]
 * @param output_ptr Ponteiro para output [B, S, D]
 * @param B, S, D Dimensões do tensor
 * @param intermediate_size MLP intermediate dimension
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
    // Temporary buffers (alocados uma vez)
    float* gate_out = (float*)malloc(B * S * intermediate_size * sizeof(float));
    float* up_out = (float*)malloc(B * S * intermediate_size * sizeof(float));
    float* swiglu_out = (float*)malloc(B * S * intermediate_size * sizeof(float));
    
    const int total_tokens = B * S;
    
    // Step 1: Gate projection + SiLU
    // gate_out = hidden @ gate_weight.T + gate_bias
    #pragma omp parallel for
    for (int t = 0; t < total_tokens; t++) {
        const float* hidden_t = hidden_ptr + t * D;
        float* gate_t = gate_out + t * intermediate_size;
        
        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            const float* gate_w_i = gate_w_ptr + i * D;
            
            // Dot product: hidden @ gate_weight.T
            #pragma omp simd reduction(+:sum)
            for (int j = 0; j < D; j++) {
                sum += hidden_t[j] * gate_w_i[j];
            }
            
            // Add bias
            if (gate_b_ptr) sum += gate_b_ptr[i];
            
            // SiLU activation: x * sigmoid(x)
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
    
    // Step 2: Up projection (no activation)
    // up_out = hidden @ up_weight.T + up_bias
    #pragma omp parallel for
    for (int t = 0; t < total_tokens; t++) {
        const float* hidden_t = hidden_ptr + t * D;
        float* up_t = up_out + t * intermediate_size;
        
        for (int i = 0; i < intermediate_size; i++) {
            float sum = 0.0f;
            const float* up_w_i = up_w_ptr + i * D;
            
            #pragma omp simd reduction(+:sum)
            for (int j = 0; j < D; j++) {
                sum += hidden_t[j] * up_w_i[j];
            }
            
            if (up_b_ptr) sum += up_b_ptr[i];
            up_t[i] = sum;
        }
    }
    
    // Step 3: SwiGLU (element-wise multiply)
    // swiglu_out = gate_out * up_out
    #pragma omp parallel for
    for (int i = 0; i < total_tokens * intermediate_size; i++) {
        swiglu_out[i] = gate_out[i] * up_out[i];
    }
    
    // Step 4: Down projection
    // output = swiglu_out @ down_weight.T + down_bias
    #pragma omp parallel for
    for (int t = 0; t < total_tokens; t++) {
        const float* swiglu_t = swiglu_out + t * intermediate_size;
        float* output_t = output_ptr + t * D;
        
        for (int i = 0; i < D; i++) {
            float sum = 0.0f;
            const float* down_w_i = down_w_ptr + i * intermediate_size;
            
            #pragma omp simd reduction(+:sum)
            for (int j = 0; j < intermediate_size; j++) {
                sum += swiglu_t[j] * down_w_i[j];
            }
            
            if (down_b_ptr) sum += down_b_ptr[i];
            output_t[i] = sum;
        }
    }
    
    // Free temporary buffers
    free(gate_out);
    free(up_out);
    free(swiglu_out);
}

/**
 * Get function pointer for Python ctypes
 */
EXPORT const char* get_swiglu_mlp_version() {
    return "2.0.0 (tensor direct support)";
}
