# Flash Attention V3 - Documentação da API

## Visão Geral

Flash Attention V3 é uma implementação unificada e otimizada do algoritmo Flash Attention para CPUs, com suporte a:

- Detecção runtime de AVX2/AVX-512
- Fallback automático para CPUs sem AVX2
- Cache blocking/tiling otimizado
- OpenMP parallelization
- Suporte a causal mask e attention mask
- RAII para gerenciamento automático de memória

## Performance

Benchmark em CPU (sm_61, AVX2):

| Configuração | Tempo | Throughput |
|--------------|-------|------------|
| [1, 64, 512], 8 heads | 35.95ms | 3.48 MB/s |
| [1, 256, 768], 12 heads | 210.34ms | 3.57 MB/s |
| [1, 576, 1024], 16 heads | 628.34ms | 3.58 MB/s |

## API Python

### Import

```python
from inference_pio.plugins.cpu.cpp_src import flash_attention_wrapper as fa
```

### Funções

#### `flash_attention(Q, K, V, B, N, D, num_heads, causal=0, attention_mask=None)`

Executa Flash Attention V3 unificado.

**Parâmetros:**
- `Q`: Query tensor [B, N, D] (flattened)
- `K`: Key tensor [B, N, D] (flattened)
- `V`: Value tensor [B, N, D] (flattened)
- `B`: Batch size
- `N`: Number of patches/sequence length
- `D`: Hidden dimension
- `num_heads`: Number of attention heads
- `causal`: Causal mask flag (1=true, 0=false)
- `attention_mask`: Optional attention mask [N, N] or None

**Retorna:**
- Output tensor [B, N, D] (flattened)

**Exemplo:**
```python
B, N, D = 1, 576, 1024
num_heads = 16
Q = [0.5] * (B * N * D)
K = [0.5] * (B * N * D)
V = [0.5] * (B * N * D)

output = fa.flash_attention(Q, K, V, B, N, D, num_heads)
```

#### `flash_attention_with_qkv(hidden_states, qkv_weight, qkv_bias, out_weight, out_bias, B, N, D, num_heads, causal=0)`

Executa Flash Attention com projeção QKV integrada.

**Parâmetros:**
- `hidden_states`: Input tensor [B, N, D]
- `qkv_weight`: QKV projection weights [3*D, D]
- `qkv_bias`: QKV bias [3*D]
- `out_weight`: Output projection weights [D, D]
- `out_bias`: Output bias [D]
- `B, N, D, num_heads`: Dimensões
- `causal`: Causal mask flag

**Retorna:**
- Output tensor [B, N, D]

#### `get_version()`

Retorna a versão da biblioteca.

**Retorna:**
- String com versão (ex: "V3 Unified (RAII)")

#### `get_features()`

Retorna features disponíveis.

**Retorna:**
- String com features (ex: "AVX2, OpenMP, Tiling, Causal Mask, Attention Mask, RAII")

## API C++

### Header

```cpp
#include "flash_attention_unified.cpp"
```

### Funções Exportadas

```cpp
// Flash Attention V3 padrão
FA_EXPORT int flash_attention(
    const float* Q, const float* K, const float* V, float* O,
    int B, int N, int D, int num_heads, int head_dim,
    int causal, const float* attention_mask
);

// Flash Attention com QKV projection
FA_EXPORT int flash_attention_with_qkv(
    const float* hidden_states,
    const float* qkv_weight, const float* qkv_bias,
    const float* out_weight, const float* out_bias,
    float* output,
    int B, int N, int D, int num_heads,
    int causal
);

// Informações da biblioteca
FA_EXPORT const char* get_flash_attention_version(void);
FA_EXPORT const char* get_flash_attention_features(void);
```

## Mudanças na API (Changelog)

### V3 (2026-02-28) - Atual

**Mudanças:**
- Unificação de Flash Attention V1, V2, V3 em uma única função
- Adicionado RAII para gerenciamento de memória
- Adicionado suporte a tile_config via environment variables
- CPU features detection runtime

**API Antiga (removida):**
- `flash_attention_1()` - Removida
- `flash_attention_2()` - Removida
- `flash_attention_3()` - Removida

**Nova API:**
- `flash_attention()` - Única função para todas as variantes

### V2 (2026-02-20)

- Adicionado suporte a AVX-512
- Melhorado tiling

### V1 (2026-02-15)

- Implementação inicial AVX2

## Environment Variables

| Variável | Descrição | Valores | Default |
|----------|-----------|---------|---------|
| `INFERENCE_PIO_TILE_SIZE` | Tile size global | 16, 32, 64, 128 | 32 |
| `INFERENCE_PIO_ATTN_TILE` | Attention tile size | 32, 64, 128 | 64 |
| `INFERENCE_PIO_SOFTMAX_TILE` | Softmax tile size | 32, 64, 128, 256 | 32 |

## Troubleshooting

### DLL não carrega

**Problema:** `RuntimeError: Flash Attention C++ library not found`

**Solução:**
1. Verificar se `flash_attention.dll` existe em `src/inference_pio/plugins/cpu/cpp_src/`
2. No Windows, a DLL deve se chamar `flash_attention.dll` (sem prefixo `lib`)
3. Verificar dependências com `dumpbin /exports flash_attention.dll`

### Crash na execução

**Problema:** `RuntimeError: Flash Attention execution failed`

**Causas possíveis:**
1. Null pointer em Q, K, V, ou O
2. Dimensões inválidas (B, N, D, num_heads <= 0)
3. head_dim = D / num_heads não é inteiro

**Solução:**
- Validar parâmetros antes de chamar
- Verificar logs de erro em `stderr`

### Performance abaixo do esperado

**Problema:** Tempo de execução > 100ms para [1, 576, 1024]

**Causas possíveis:**
1. CPU sem AVX2 (usando fallback portable)
2. OpenMP não disponível
3. Tile size sub-ótimo

**Solução:**
- Verificar features: `fa.get_features()` deve incluir "AVX2"
- Ajustar tile size via environment variables
- Compilar com `-openmp`

## Referências

- [Flash Attention Paper](https://arxiv.org/abs/2205.14135)
- [Flash Attention 2 Paper](https://arxiv.org/abs/2307.08691)
