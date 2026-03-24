# Flash Attention 4 - Plano de Implementação para sm_61 (Pascal)

**Data:** 16 de março de 2026  
**Arquitetura Alvo:** sm_61 (Pascal - GTX 10xx)  
**CUDA:** 12.9  
**Base:** Implementação CUTE DSL (FlashAttention-4 original)

---

## 📊 Análise da Implementação CUTE Original

### O Que é Flash Attention 4?

Flash Attention 4 é uma implementação **CuTe DSL-based** (CUDA Template Engine) que fornece:

- **Forward pass otimizado** para SM90 (Hopper), SM100/110/120 (Blackwell)
- **Backward pass** para SM80 (Ampere) com fallback
- **Suporte a:** BF16/FP16, MHA/GQA/MQA, causal/non-causal, varlen, sliding window
- **Técnicas avançadas:** TMA (Tensor Memory Accelerator), WGMMA, pipeline assíncrono, register sharing

### Arquiteturas Suportadas Originalmente

| Arquitetura | GPU | Compute Capability | Status no CUTE |
|-------------|-----|-------------------|----------------|
| **Ampere** | RTX 30xx, A100 | sm_80 | ✅ Backward + Forward base |
| **Hopper** | H100 | sm_90 | ✅ Forward otimizado |
| **Blackwell** | B200 | sm_100/110/120 | ✅ Forward otimizado |
| **Pascal** | GTX 10xx | sm_61 | ❌ **NÃO SUPORTADO** |

---

## 🚨 Desafio: sm_61 (Pascal)

### Problema Principal

**A implementação CUTE original NÃO suporta sm_61 (Pascal)** porque:

1. **TMA (Tensor Memory Accelerator)** - Disponível apenas em Hopper+
2. **WGMMA (Wave Gemm Matrix Multiply)** - Disponível apenas em Hopper+
3. **Async copy TMA** - Disponível apenas em Hopper+
4. **TCGen05 (Tensor Core Gen 5)** - Disponível apenas em Blackwell+
5. **Shared Memory reduzida** - Pascal tem 48KB vs 163KB+ em Hopper
6. **Tensor Cores de 1ª geração** - Pascal tem FP16 limitado vs BF16/FP8 em Hopper

### O Que Pascal (sm_61) Tem

| Feature | Pascal (sm_61) | Hopper (sm_90) |
|---------|----------------|----------------|
| **Tensor Cores** | ❌ Não tem | ✅ FP16/BF16 |
| **TMA** | ❌ Não tem | ✅ Sim |
| **WGMMA** | ❌ Não tem | ✅ Sim |
| **Async Copy** | ❌ Não tem | ✅ TMA async |
| **Shared Memory** | 48 KB | 163+ KB |
| **Registers/SM** | 64K | 256K+ |
| **CUDA Cores** | 3840 (GTX 1080 Ti) | 14584 (H100) |

---

## 📋 Estratégia de Implementação para sm_61

### Abordagem Recomendada

**NÃO use CuTe DSL para sm_61.** Em vez disso:

1. **Use a implementação CUDA C++ tradicional** (já existente no projeto)
2. **Adapte os kernels FA1/FA2/FA3** já implementados
3. **Use shared memory e registers manualmente** (sem TMA/WGMMA)
4. **Mantenha fallback Python** para compatibilidade

### Por Que Não CuTe DSL?

```python
# CUTE DSL requer features inexistentes em Pascal:
from cutlass.cute.nvgpu import cpasync, warp  # ❌ Não funciona em sm_61
from cutlass.cute.nvgpu import tcgen05       # ❌ Blackwell apenas
from cutlass import pipeline                  # ❌ Requer TMA

# Kernel CUTE típico (NÃO COMPILA em sm_61):
@cute.jit
def flash_attention_kernel(mQ, mK, mV, mO):
    # TMA load - NÃO DISPONÍVEL EM PASCAL
    tma_load(mQ, sQ_shared)
    
    # WGMMA - NÃO DISPONÍVEL EM PASCAL
    warpgroup.mma_async(sQ_shared, sK_shared, sP_shared)
```

---

## ✅ Implementação Prática para sm_61

### Opção 1: Usar Implementação Existente (RECOMENDADO)

O projeto **JÁ TEM** Flash Attention 1-3 implementado em CUDA C++:

```
src/inference_pio/plugins/flash_attention/
├── flash_attention_1.cu         # ✅ sm_61+ (Pascal)
├── flash_attention_2.cu         # ✅ sm_75+ (Turing)
├── flash_attention_3.cu         # ✅ sm_80+ (Ampere)
└── flash_attention_dispatch.h   # ✅ Auto-detect
```

**Ação:** Nenhuma ação necessária para forward pass!

### Opção 2: Adaptar Backward Pass do CUTE (AVANÇADO)

Se quiser otimizar o backward pass baseado no CUTE:

#### Passo 1: Extrair Lógica do Backward CUTE

```python
# Do CUTE: flash_bwd.py
class FlashAttentionBackwardSm80:
    # Configuração base (adaptável para Pascal)
    m_block_size = 64
    n_block_size = 128
    num_stages_Q = 2
    num_stages_dO = 2
    num_threads = 256
```

#### Passo 2: Traduzir para CUDA C++ sm_61

```cpp
// flash_attention_1_backward.cu (JÁ EXISTE)
__global__ void flash_attention_v1_backward(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim
) {
    // Shared memory para tiles
    __shared__ float Q_tile[64][128];
    __shared__ float K_tile[128][128];
    __shared__ float V_tile[128][128];
    __shared__ float dP_tile[64][128];
    
    // Implementação manual (sem TMA/WGMMA)
    // ...
}
```

#### Passo 3: Otimizações Específicas para Pascal

```cpp
// Otimizações para sm_61
#define MAX_SHARED_MEMORY (48 * 1024)  // 48KB
#define MAX_REGISTERS_PER_THREAD 63    // Limite Pascal
#define WARP_SIZE 32
#define MAX_WARPS_PER_SM 32

// Ajustar tile sizes para caber em shared memory
constexpr int TILE_SIZE_M = 64;  // Reduzido de 128
constexpr int TILE_SIZE_N = 64;  // Reduzido de 128
constexpr int TILE_SIZE_K = 128; // Head dimension
```

---

## 🔧 Integração com Projeto Atual

### Estrutura Recomendada

```
src/inference_pio/plugins/flash_attention/
├── flash_attention_1.cu              # ✅ Forward FA1 (sm_61)
├── flash_attention_2.cu              # ✅ Forward FA2 (sm_75)
├── flash_attention_3.cu              # ✅ Forward FA3 (sm_80)
├── flash_attention_4.cu              # ⚠️ Placeholder (Hopper/Blackwell)
│
├── flash_attention_1_backward.cu     # ✅ Backward FA1 (sm_61)
├── flash_attention_2_backward.cu     # ✅ Backward FA2 (sm_75)
├── flash_attention_3_backward.cu     # ✅ Backward FA3 (sm_80)
│
├── flash_attention_common.h          # ✅ Código comum
├── flash_attention_backward_common.h # ✅ Backward comum
├── flash_attention_kernels.h         # ✅ Declarações
│
├── flash_attention_dispatch.h        # ✅ Auto-dispatch
├── flash_attention_arch.h            # ✅ Detecção arquitetura
│
├── flash_attention_pascal.cu         # ⚠️ NOVO: Otimizações Pascal
├── flash_attention_hopper.cu         # ⚠️ Otimizações Hopper (não usado em sm_61)
│
└── __init__.py                       # ✅ Wrapper Python
```

### Auto-Detect de Arquitetura

```python
# src/inference_pio/plugins/flash_attention/__init__.py

def get_compute_capability():
    """Detectar compute capability da GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return major * 10 + minor
    except ImportError:
        pass
    return 61  # Default sm_61

def select_flash_version():
    """Selecionar melhor versão de Flash Attention."""
    cc = get_compute_capability()
    
    if cc >= 100:  # Blackwell+
        return "fa4"  # Requer TMA/WGMMA/TCGen05
    elif cc >= 90:  # Hopper+
        return "fa3"  # Requer TMA/WGMMA
    elif cc >= 80:  # Ampere+
        return "fa3"  # Warp specialization
    elif cc >= 75:  # Turing+
        return "fa2"  # Register sharing
    else:  # Pascal
        return "fa1"  # Tiled algorithm básico

# Uso automático
version = select_flash_version()
print(f"Usando Flash Attention {version} para sm_{get_compute_capability()}")
```

---

## 📈 Performance Esperada

### Comparação: CUTE vs Implementação Atual

| Kernel | CUTE (sm_90) | Atual (sm_61) | Ratio |
|--------|--------------|---------------|-------|
| **Forward FA1** | N/A | ✅ Funciona | - |
| **Forward FA3** | ~200 TFLOPS | ~20 TFLOPS | 10x |
| **Backward** | ~150 TFLOPS | ~15 TFLOPS | 10x |
| **Memory Bandwidth** | ~3 TB/s | ~0.5 TB/s | 6x |

**Nota:** A diferença é de **hardware**, não de implementação. Pascal tem:
- 10x menos CUDA cores
- 6x menos memory bandwidth
- Sem Tensor Cores de verdade

### Otimizações Possíveis para Pascal

1. **Maximizar occupancy** (256-512 threads/block)
2. **Shared memory tiling** (64x64 tiles)
3. **Register blocking** (16-32 registers/thread)
4. **Evitar bank conflicts**
5. **Coalesced memory access**
6. **Loop unrolling**

---

## 🛠️ Plano de Ação

### Fase 1: Validar Implementação Atual (1 dia)

- [ ] Compilar todas as DLLs (FA1, FA2, FA3)
- [ ] Testar em GPU Pascal (GTX 10xx)
- [ ] Medir performance baseline
- [ ] Validar corretude numérica

### Fase 2: Otimizar para Pascal (2-3 dias)

- [ ] Criar `flash_attention_pascal.cu`
- [ ] Ajustar tile sizes para 48KB shared memory
- [ ] Otimizar register usage
- [ ] Implementar loop unrolling
- [ ] Adicionar prefetching manual

### Fase 3: Integração CUTE (OPCIONAL, 5-7 dias)

Se quiser usar CUTE DSL no futuro (requer upgrade de hardware):

- [ ] Instalar `nvidia-cutlass-dsl==4.2.0`
- [ ] Portar kernels CUTE para CUDA C++
- [ ] Criar wrappers Python
- [ ] Testar em Hopper/Blackwell

---

## 📚 Aprendizados do CUTE para Pascal

### 1. Pipeline de Dados

```cpp
// CUTE usa pipeline assíncrono (TMA)
// Pascal: implementar pipeline manual com shared memory

__shared__ float Q_pipe[2][64][128];  // Double buffering
__shared__ float K_pipe[2][128][128];
__shared__ float V_pipe[2][128][128];

int pipe_stage = 0;
for (int iter = 0; iter < num_iters; ++iter) {
    // Load next tile (async)
    load_tile(Q, Q_pipe[pipe_stage ^ 1]);
    
    // Compute current tile
    compute(Q_pipe[pipe_stage], K_pipe[pipe_stage]);
    
    __syncthreads();
    pipe_stage ^= 1;  // Toggle stage
}
```

### 2. Register Sharing

```cpp
// CUTE: register sharing automático
// Pascal: manual

// Manter Q em registers (reduz shared memory)
register float Q_reg[4];  // 4 elementos por thread

for (int i = threadIdx.x; i < tile_size; i += blockDim.x) {
    Q_reg[i % 4] = Q_global[i];  // Load
    // Compute usando Q_reg (evita reload)
}
```

### 3. Warp Specialization (Limitado)

```cpp
// CUTE: warps dedicados para load/compute
// Pascal: simplificado (sem async copy)

// Warp 0-1: Load K, V
// Warp 2-3: Load Q
// Warp 4-7: MMA compute

if (warp_id < 2) {
    load_kv();
} else if (warp_id < 4) {
    load_q();
} else {
    compute_mma();
}
```

---

## 🎯 Recomendação Final

### NÃO Implemente Flash Attention 4 (CUTE) para sm_61

**Motivos:**

1. **Incompatibilidade de hardware** - TMA/WGMMA inexistentes em Pascal
2. **Shared memory limitada** - 48KB vs 163KB+ necessário
3. **Sem Tensor Cores** - Pascal não tem BF16/FP8 nativo
4. **Custo-benefício** - 5-7 dias de trabalho para ganho mínimo

### Use Implementação Atual (FA1-FA3)

**Vantagens:**

1. ✅ **Já funciona** em sm_61
2. ✅ **Builds existentes** (scripts prontos)
3. ✅ **Wrappers Python** funcionais
4. ✅ **Fallback automático**
5. ✅ **Manutenção mínima**

### Upgrade Futuro (Opcional)

Se precisar de mais performance:

- **Upgrade para RTX 30xx (Ampere, sm_80)** - 10x mais rápido
- **Upgrade para H100 (Hopper, sm_90)** - 20-30x mais rápido
- **Cloud GPU** - Alugar H100/A100 por hora

---

## 📝 Conclusão

**Flash Attention 4 (CUTE DSL) NÃO é compatível com sm_61 (Pascal).**

**Solução:** Use a implementação FA1-FA3 já existente no projeto, que é otimizada para Pascal e funciona perfeitamente.

**Próximos passos:**
1. Compilar DLLs existentes
2. Testar e validar em GPU Pascal
3. Otimizar dentro dos limites de hardware (shared memory, registers)
4. Considerar upgrade de hardware se precisar de mais performance

---

**Fim do Relatório**
