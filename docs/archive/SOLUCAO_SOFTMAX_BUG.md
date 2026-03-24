================================================================================
SOLUÇÃO FINAL: BUG SOFTMAX COLS < 256
================================================================================

PROBLEMA RAIZ IDENTIFICADO
-------------------------------------------------------------------------------
A redução tree ASSUME que todos os threads têm dados válidos.
Quando cols < blockDimx, threads extras escrevem 0.0f, MAS a redução
ainda inclui esses zeros, resultando em soma incorreta.

SOLUÇÃO: Usar atomicAdd para soma global
-------------------------------------------------------------------------------
Em vez de redução tree, usar atomicAdd para acumular soma global.
Mais lento, mas CORRETO para qualquer cols.

IMPLEMENTAÇÃO RECOMENDADA
-------------------------------------------------------------------------------
__global__ void softmax_kernel_atomic(float* input, float* out, int rows, int cols) {
    int row = blockIdx.x;
    
    // Single thread per row computes softmax
    if (threadIdx.x == 0) {
        // Pass 1: find max
        float max_val = -1e20f;
        for (int i = 0; i < cols; i++) {
            float val = input[row * cols + i];
            if (!isnan(val) && !isinf(val) && val > max_val) {
                max_val = val;
            }
        }
        
        // Pass 2: compute sum
        float sum_val = 0.0f;
        for (int i = 0; i < cols; i++) {
            float val = input[row * cols + i];
            if (!isnan(val) && !isinf(val)) {
                sum_val += expf(val - max_val);
            }
        }
        
        float inv_sum = (sum_val > 1e-6f) ? (1.0f / sum_val) : 0.0f;
        
        // Pass 3: normalize
        for (int i = 0; i < cols; i++) {
            float val = input[row * cols + i];
            if (isnan(val) || isinf(val)) {
                out[row * cols + i] = 0.0f;
            } else {
                out[row * cols + i] = expf(val - max_val) * inv_sum;
            }
        }
    }
}

VANTAGENS:
- Funciona para QUALQUER cols
- Código mais simples
- Mais fácil de debugar

DESVANTAGENS:
- Mais lento para cols grandes (sem paralelismo)
- Não usa shared memory

SOLUÇÃO HÍBRIDA RECOMENDADA
-------------------------------------------------------------------------------
Usar redução tree para cols >= 256 (power-of-2)
Usar atomic/simple para cols < 256

================================================================================
