# Flash Attention - Quick Reference

## Build Rápido

```batch
cd src/inference_pio/plugins/flash_attention

# Build todas as versões (release)
build_flash_attention.bat all

# Build apenas FA3
build_flash_attention.bat fa3

# Build debug
build_flash_attention.bat debug

# Clean e rebuild
build_flash_attention.bat clean all
```

---

## Uso em Python

### Auto-Dispatch (Recomendado)

```python
from inference_pio.plugins.flash_attention import flash_attention

# Uso básico
output = flash_attention(Q, K, V, batch, heads, seq_len, head_dim, causal=True)

# Com versão específica
output = flash_attention(Q, K, V, ..., version="v3")
```

### Versões Específicas

```python
from inference_pio.plugins.flash_attention import (
    flash_attention_v1_forward,
    flash_attention_v2_forward,
    flash_attention_v3_forward,
    flash_attention_v3_mqa_forward,
)

# FA1 - Básico
flash_attention_v1_forward(Q, K, V, O, batch, heads, seq_len, head_dim, stream)

# FA2 - Com causal mask
flash_attention_v2_forward(Q, K, V, O, batch, heads, seq_len, head_dim, causal=True, stream=stream)

# FA3 - Warp specialization
flash_attention_v3_forward(Q, K, V, O, batch, heads, seq_len, head_dim, causal=True, stream=stream)

# FA3 - GQA/MQA
flash_attention_v3_mqa_forward(Q, K, V, O, batch, num_heads_q=8, num_heads_kv=2, ...)
```

### Verificar Versões Disponíveis

```python
from inference_pio.plugins.flash_attention import get_version_info

info = get_version_info()
print(f"Disponíveis: {info['available']}")
print(f"Melhor versão: {info['best']}")
```

---

## Uso em C++

### Include

```cpp
#include "flash_attention_kernels.h"
// ou
#include "flash_attention_common.h"
```

### Auto-Dispatch

```cpp
// Inicializar
FlashAttentionContext ctx;
flash_attention_init(&ctx);

// Usar
flash_attention_forward(Q, K, V, O, batch, heads, seq_len, head_dim, causal, stream);

// Finalizar
flash_attention_shutdown(&ctx);
```

### Versões Específicas

```cpp
// FA1
flash_attention_v1_forward(Q, K, V, O, L, batch, heads, seq_len, head_dim, stream);

// FA2
flash_attention_v2_forward(Q, K, V, O, batch, heads, seq_len, head_dim, causal, stream);

// FA3
flash_attention_v3_forward(Q, K, V, O, batch, heads, seq_len, head_dim, causal, stream);

// FA3 - GQA/MQA
flash_attention_v3_mqa_forward(Q, K, V, O, batch, num_heads_q, num_heads_kv, ...);
```

---

## Seleção de Versão

| GPU | Arquitetura | Versão Recomendada |
|-----|-------------|-------------------|
| GTX 10xx | Pascal (sm_61) | FA1 |
| GTX 16xx | Turing (sm_75) | FA2 |
| RTX 20xx | Turing (sm_75) | FA2 |
| RTX 30xx | Ampere (sm_86) | FA3 |
| RTX 40xx | Ada (sm_89) | FA3 |
| A100 | Ampere (sm_80) | FA3 |
| H100 | Hopper (sm_90) | FA4 (futuro) |

---

## Constantes

```cpp
#define FA_TILE_SIZE 32             // Tamanho do tile
#define FA_WARP_SIZE 32             // Warp size
#define FA_BLOCK_SIZE 256           // Threads por block
#define FA_MAX_HEAD_DIM 128         // Head dimension máximo
#define FA_NEG_INF -1e20f           // Valor para masking
#define FA_EPSILON 1e-6f            // Estabilidade numérica
```

---

## Estrutura de Dados

```cpp
typedef struct {
    int batch_size;           // Número de samples
    int num_heads;            // Número de heads
    int num_heads_kv;         // Para GQA/MQA (0 = MHA)
    int seq_len;              // Comprimento da sequência
    int head_dim;             // Dimensão do head
    bool causal;              // Máscara causal
    float scale;              // 1/sqrt(head_dim)
    FlashAttentionVersion version;
} FlashAttentionConfig;
```

---

## Funções Utilitárias

### Online Softmax

```cpp
float m_i = FA_NEG_INF;
float d_i = 0.0f;

for (...) {
    float score = ...;
    float exp_score = fa_softmax_forward(score, &m_i, &d_i);
}
```

### Warp Reduction

```cpp
// Max reduction
float max_val = fa_warp_reduce_max(value);

// Sum reduction
float sum_val = fa_warp_reduce_sum(value);
```

### Load/Store Tiles

```cpp
// Load da global para shared
fa_load_tile_to_shared(dest, src, rows, cols, stride, row_off, col_off, tx, ty);

// Store da shared para global
fa_store_tile_from_shared(dest, src, rows, cols, stride, row_off, col_off, tx, ty);
```

---

## Memory Usage

| Versão | Shared Memory | Registers |
|--------|---------------|-----------|
| FA1 | `3 × TILE × dim` | Mínimo |
| FA2 | `2 × TILE × dim` | `TILE × dim` |
| FA3 | `3 × TILE × dim + sync` | `TILE × dim` |

---

## Troubleshooting

### DLL não carrega

```python
# Verificar se DLLs existem
from inference_pio.plugins.flash_attention import get_version_info
print(get_version_info())

# Rebuild
build_flash_attention.bat clean all
```

### Erro de shared memory

```cpp
// Reduzir head_dim ou usar FA2
// FA2 usa menos shared memory
flash_attention_v2_forward(...);
```

### Performance baixa

```python
# Verificar se está usando versão correta
# FA3 em RTX 30xx = melhor performance
# FA2 em RTX 20xx = melhor balanceamento
```

---

## Links Úteis

- [README.md](README.md) - Documentação completa
- [MIGRATION_REPORT.md](MIGRATION_REPORT.md) - Relatório de migração
- [flash_attention_common.h](flash_attention_common.h) - Código comum
- [flash_attention_kernels.h](flash_attention_kernels.h) - Declarações

---

**Versão:** 1.0.0  
**Data:** 2026-03-16
