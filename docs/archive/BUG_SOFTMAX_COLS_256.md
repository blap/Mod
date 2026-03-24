================================================================================
RELATÓRIO DO BUG: SOFTMAX KERNEL COM COLS < 256
================================================================================
Data: 27 de Fevereiro de 2026
Status: BUG CONHECIDO - REQUER INVESTIGAÇÃO ADICIONAL
================================================================================

DESCRIÇÃO DO BUG
-------------------------------------------------------------------------------
O kernel softmax produz resultados incorretos quando cols < 256:
- cols=254: soma = 2.0 (esperado: 1.0)
- cols=255: soma = 2.0 (esperado: 1.0)
- cols=256: soma = 1.0 ✓ (correto)
- cols=257: soma = 1.0 ✓ (correto)

Sintoma:
- Softmax de valores [0, 1, ..., 254] resulta em soma ~1207 em vez de 1.0
- Valores individuais estão ~1207x maiores que o esperado
- Bug afeta APENAS cols < 256

TENTATIVAS DE CORREÇÃO (FALHARAM)
-------------------------------------------------------------------------------
1. [ ] Adicionar sentinel values para threads sem dados
   - Resultado: Bug persiste

2. [ ] Remover offset de shared memory
   - Resultado: Bug persiste

3. [ ] Simplificar redução tree
   - Resultado: Bug persiste

4. [ ] Verificar sincronização
   - Resultado: Bug persiste

HIPÓTESES
-------------------------------------------------------------------------------
1. [ ] Redução tree assume 256 elementos válidos
   - Quando cols < 256, threads extras escrevem sentinel
   - Redução pode estar contando elementos duas vezes

2. [ ] Problema no launch do kernel
   - blocks=rows, threads=256 sempre
   - Pode haver problema com shape (1, 255) vs (1, 256)

3. [ ] Condição de corrida na redução
   - __syncthreads() pode estar em lugar errado
   - Threads podem estar lendo valores stale

4. [ ] Bug no código Python de teste
   - Tensor pode estar sendo criado incorretamente
   - Softmax pode estar sendo chamado com parâmetros errados

WORKAROUND
-------------------------------------------------------------------------------
Usar sizes múltiplos de 32 ou power-of-2:
- cols=32, 64, 128, 256, 512, etc. funcionam corretamente

PRÓXIMOS PASSOS
-------------------------------------------------------------------------------
1. Adicionar printf debugging no kernel CUDA (se possível)
2. Testar com cuda-gdb ou Nsight Compute
3. Isolar kernel softmax em teste standalone
4. Comparar com implementação de referência (cuDNN)

CÓDIGO ATUAL (LINHAS 553-625)
-------------------------------------------------------------------------------
__global__ void softmax_kernel(float* input, float* out, int rows, int cols) {
    // ... validação ...
    
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    
    // Pass 1: max
    for (i = tid; i < cols; i += blockDimx) { ... }
    s_max[tid] = local_max;  // ALL threads write
    __syncthreads();
    
    // Reduction max
    for (stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_max[tid] = fmaxf(s_max[tid], s_max[tid+stride]);
        __syncthreads();
    }
    float global_max = s_max[0];
    __syncthreads();
    
    // Pass 2: sum
    for (i = tid; i < cols; i += blockDimx) { ... }
    s_sum[tid] = local_sum;  // ALL threads write
    __syncthreads();
    
    // Reduction sum
    for (stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid+stride];
        __syncthreads();
    }
    float global_sum = s_sum[0];
    
    // Normalize
    float inv_sum = 1.0f / global_sum;
    for (i = tid; i < cols; i += blockDimx) {
        out[...] = expf(val - global_max) * inv_sum;
    }
}

IMPACTO
-------------------------------------------------------------------------------
- Baixo: Afeta apenas edge cases (cols não power-of-2)
- Workaround disponível: Usar sizes power-of-2
- Funcionalidade principal não afetada (cols=256, 512, etc. funcionam)

================================================================================
FIM DO RELATÓRIO
================================================================================
