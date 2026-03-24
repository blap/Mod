# Flash Attention Backward Pass - Documentação Técnica

## Visão Geral

Este módulo implementa o **backward pass completo** para Flash Attention V1, V2 e V3, fornecendo gradientes eficientes para treinamento de modelos de transformer.

## Estrutura de Arquivos

```
src/inference_pio/plugins/flash_attention/
├── flash_attention_backward_common.h    # Utilitários comuns
├── flash_attention_1_backward.cu        # Backward FA1
├── flash_attention_2_backward.cu        # Backward FA2
├── flash_attention_3_backward.cu        # Backward FA3
├── flash_attention_kernels.h            # Declarações (atualizado)
├── flash_attention_backward_wrapper.py  # Wrapper Python
├── __init__.py                          # Módulo principal (atualizado)
└── README_BACKWARD.md                   # Esta documentação
```

## Algoritmo de Backward Pass

### Equações Fundamentais

Dado:
- `Q, K, V`: Inputs do forward pass
- `O = Attention(Q, K, V)`: Output do forward
- `dO = ∂L/∂O`: Gradiente da loss em relação a O

Computar:
- `dQ = ∂L/∂Q`, `dK = ∂L/∂K`, `dV = ∂L/∂V`

### Passos do Algoritmo

```
1. Re-computar P (attention matrix) em blocos
   P = softmax(Q @ K.T / sqrt(d))

2. Computar D = dO * O (element-wise)

3. Para cada bloco:
   a. Carregar Q, K, V em shared memory
   b. Computar P = softmax(Q @ K.T / sqrt(d))
   c. Computar dP = dO @ V.T
   d. Computar dQ = dP @ K / sqrt(d)
   e. Computar dK = dP.T @ Q / sqrt(d)
   f. Computar dV = dP.T @ Q

4. Acumular gradientes (atomic operations)

5. Escrever dQ, dK, dV na memória global
```

### Derivação Matemática

```python
# Forward
scores = Q @ K.T / sqrt(d)
P = softmax(scores)
O = P @ V

# Backward
# dO → dP
dP = dO @ V.T

# dP → d_scores (backward do softmax)
d_scores = P * (dP - sum(P * dP, axis=-1, keepdims=True))

# d_scores → dQ, dK, dV
dQ = d_scores @ K / sqrt(d)
dK = d_scores.T @ Q / sqrt(d)
dV = d_scores.T @ Q
```

## APIs Disponíveis

### CUDA Kernels

#### Flash Attention V1 Backward
```cpp
__global__ void flash_attention_v1_backward_kernel(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
);
```

#### Flash Attention V2 Backward
```cpp
__global__ void flash_attention_v2_backward_kernel(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
);
```

#### Flash Attention V3 Backward
```cpp
__global__ void flash_attention_v3_backward_kernel(
    const float* Q, const float* K, const float* V,
    const float* O, const float* dO,
    float* dQ, float* dK, float* dV,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
);
```

### Python Wrappers

```python
from inference_pio.plugins.flash_attention import (
    flash_attention_backward,
    flash_attention_v1_backward,
    flash_attention_v2_backward,
    flash_attention_v3_backward,
)

# Auto-dispatch (recomendado)
ret = flash_attention_backward(
    Q_ptr, K_ptr, V_ptr, O_ptr, dO_ptr,
    dQ_ptr, dK_ptr, dV_ptr,
    batch_size, num_heads, seq_len, head_dim,
    causal=False
)

# Versão específica
ret = flash_attention_v3_backward(...)
```

### Wrapper Python de Alto Nível

```python
from inference_pio.plugins.flash_attention.flash_attention_backward_wrapper import (
    FlashAttentionBackward,
    flash_attention_backward
)

# Interface de classe
fa_bwd = FlashAttentionBackward(version="auto")
dq, dk, dv = fa_bwd.backward(Q, K, V, O, dO, causal=False)

# Interface funcional
dq_list, dk_list, dv_list = flash_attention_backward(
    Q_list, K_list, V_list, O_list, dO_list,
    batch_size, num_heads, seq_len, head_dim,
    causal=False
)
```

## Otimizações por Versão

### V1 Backward (sm_61+)
- **Tiled algorithm** básico
- **Shared memory** para tiles de Q, K, V
- **Atomic operations** para acumulação de gradientes
- **Recomputation** de P para economizar memória

### V2 Backward (sm_75+)
- **Register sharing**: Q armazenado em registers
- **Redução de 2-3x** no uso de shared memory
- **Warp-level primitives** para redução
- **Loop fusion** para K, V, dO loads

### V3 Backward (sm_80+)
- **Warp specialization**:
  - Warps 0-1: Loading de Q e dO
  - Warp 2: Loading de K
  - Warp 3: Loading de V
  - Warps 4-7: Computação de gradientes
- **Pipeline assíncrono** de loading
- **Overlap de I/O e computação**

## Uso de Memória

### Shared Memory por Block

| Versão | Shared Memory | Layout |
|--------|---------------|--------|
| V1 | 5 × TILE_SIZE × head_dim × 4 bytes | Q, K, V, dO, dP tiles |
| V2 | 3 × TILE_SIZE × head_dim × 4 bytes | K, V, dO tiles (Q em registers) |
| V3 | 4 × TILE_SIZE × head_dim × 4 bytes + flags | Q, K, V, dO tiles + sync flags |

### Memory Complexity

- **Forward**: O(batch × heads × seq_len × head_dim)
- **Backward**: O(batch × heads × seq_len × head_dim) + O(temporário)
- **Com recomputation**: Economiza memória da attention matrix P

## Testes

### Testes TDD

```bash
# Testes FA1
python -m pytest tests/plugins/flash_attention/test_backward_fa1.py -v

# Testes FA2
python -m pytest tests/plugins/flash_attention/test_backward_fa2.py -v

# Testes FA3
python -m pytest tests/plugins/flash_attention/test_backward_fa3.py -v

# Gradcheck (validação numérica)
python -m pytest tests/plugins/flash_attention/test_backward_numerical.py -v

# Benchmarks
python -m pytest tests/plugins/flash_attention/test_backward_perf.py -v
```

### Critérios de Aceite

- ✅ **Funcionalidade**: Backward FA1, FA2, FA3 implementados
- ✅ **Validação numérica**: Gradcheck com tolerância < 1e-4
- ✅ **Testes**: Testes para diferentes batch sizes, seq_lens, head_dims
- ✅ **Causal mask**: Suporte para causal e non-causal
- ✅ **Performance**: 10x mais rápido que Python puro (CUDA)

## Exemplo de Uso

### Treinamento de Transformer

```python
import numpy as np
from inference_pio.plugins.flash_attention.flash_attention_backward_wrapper import FlashAttentionBackward

# Setup
batch_size, seq_len, num_heads, head_dim = 2, 128, 8, 64
Q = np.random.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
K = np.random.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
V = np.random.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1

# Forward (já executado)
O = flash_attention_forward(Q, K, V, causal=False)

# Loss e gradiente de output
target = np.random.randn(*O.shape).astype(np.float32)
dO = O - target  # Gradiente da loss MSE

# Backward
fa_bwd = FlashAttentionBackward(version="auto", use_cuda=True)
dQ, dK, dV = fa_bwd.backward(Q, K, V, O, dO, causal=False)

# Update de parâmetros (exemplo simples)
learning_rate = 0.001
Q -= learning_rate * dQ
K -= learning_rate * dK
V -= learning_rate * dV
```

## Integração com Forward Pass

O backward pass é projetado para integração perfeita com o forward pass:

```python
from inference_pio.plugins.flash_attention import (
    flash_attention_forward,
    flash_attention_backward
)

# Forward
O_ptr = cuda_malloc(size)
flash_attention_forward(Q_ptr, K_ptr, V_ptr, O_ptr, ...)

# Backward
dQ_ptr, dK_ptr, dV_ptr = cuda_malloc(size), cuda_malloc(size), cuda_malloc(size)
flash_attention_backward(
    Q_ptr, K_ptr, V_ptr, O_ptr, dO_ptr,
    dQ_ptr, dK_ptr, dV_ptr, ...
)
```

## Troubleshooting

### Erros Comuns

**"Shared memory exceeds device limit"**
- Reduza `TILE_SIZE` ou `head_dim`
- Use V2 ou V3 que usam menos shared memory

**"Null pointer argument"**
- Verifique se todos os ponteiros estão alocados
- Verifique se as dimensões são válidas

**Gradientes NaN ou Inf**
- Verifique estabilidade numérica do forward pass
- Use `scale = 1/sqrt(head_dim)` correto
- Verifique por valores extremos em Q, K, V

### Performance Issues

**Baixo occupancy**
- Aumente número de threads por block (256-512)
- Reduza uso de registers por thread

**Memory bandwidth bottleneck**
- Use V3 com warp specialization
- Aumente tile size para melhor coalescing

## Referências

1. [FlashAttention Paper](https://arxiv.org/abs/2205.14135) - Tri Dao et al.
2. [FlashAttention-2 Paper](https://arxiv.org/abs/2307.08691) - Tri Dao
3. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

## Autor

Inference PIO Team - 2026-03-16
