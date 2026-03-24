# Flash Attention - Otimizações 6-10

## Visão Geral

Implementação de 5 otimizações avançadas para Flash Attention V1/V2/V3 otimizadas para arquitetura Pascal (sm_61).

## Otimizações Implementadas

### 6. Learned Sparse Attention

**Conceito:** Em vez de atender todos os tokens KV, seleciona apenas um subconjunto aprendido (sparse pattern).

**Complexidade:** O(N×K) onde K << N

**Vantagens:**
- Reduz computação quadraticamente
- Pattern pode ser aprendido via treinamento
- Mantém qualidade com sparsity adequada

**API:**
```cuda
int flash_attention_learned_sparse_forward(
    const float* Q,           // Query [batch, heads, seq_len, head_dim]
    const float* K,           // Key [batch, heads, seq_len, head_dim]
    const float* V,           // Value [batch, heads, seq_len, head_dim]
    float* O,                 // Output [batch, heads, seq_len, head_dim]
    const int* selected_indices, // Índices selecionados [batch, heads, seq_len, num_selected]
    int num_selected,         // Tokens selecionados por query
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
);
```

**Exemplo de uso:**
```cuda
// Gera sparse pattern (25% sparsity)
int num_selected = seq_len * 0.25;
int* pattern = malloc(batch * heads * seq_len * num_selected * sizeof(int));
flash_attention_generate_sparse_pattern(pattern, batch, heads, seq_len, num_selected, 0.25f);

// Executa sparse attention
flash_attention_learned_sparse_forward(d_Q, d_K, d_V, d_O, d_pattern, num_selected, ...);
```

**Referências:**
- "Sparse Attention" (Child et al., 2019)
- "Longformer" (Beltagy et al., 2020)

---

### 7. Recurrent Attention (RWKV-style)

**Conceito:** Reformula atenção como um processo recorrente O(N) em vez de O(N²).

**Complexidade:** O(N)

**Vantagens:**
- Complexidade linear
- Memory footprint constante
- Ideal para sequências muito longas

**Fórmula:**
```
state_t = decay * state_{t-1} + K_t @ V_t
O_t = Q_t @ state_t
```

**API:**
```cuda
int flash_attention_recurrent_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* state,          // Estado recorrente (opcional)
    float decay,           // Fator de decaimento (0.5-0.999)
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,           // Ignorado - recurrent é sempre causal
    cudaStream_t stream
);
```

**Exemplo de uso:**
```cuda
// Executa com decay 0.95
flash_attention_recurrent_forward(d_Q, d_K, d_V, d_O, NULL, 0.95f, ...);
```

**Referências:**
- "RWKV: Reinventing RNNs for the Transformer Era" (Peng et al., 2023)
- "Linear Attention" (Katharopoulos et al., 2020)

---

### 8. Linear Attention (Performer-style)

**Conceito:** Usa kernel feature map para aproximar softmax attention de forma linear.

**Complexidade:** O(N)

**Vantagens:**
- Complexidade linear
- Feature map: exp(x) ou ReLU(x)
- Aproxima softmax com erro controlado

**Fórmula:**
```
φ(x) = exp(x) ou ReLU(x)
Q_feat = φ(Q), K_feat = φ(K)
O = (Q_feat @ K_feat^T) @ V
```

**API:**
```cuda
int flash_attention_linear_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    int feature_map_type,  // OPT_LINEAR_FEATURE_MAP_EXP ou RE LU
    bool causal,           // Ignorado - linear não suporta causal nativo
    cudaStream_t stream
);
```

**Exemplo de uso:**
```cuda
// Feature map exponencial
flash_attention_linear_forward(d_Q, d_K, d_V, d_O, ..., 
                                OPT_LINEAR_FEATURE_MAP_EXP, false, 0);

// Feature map ReLU
flash_attention_linear_forward(d_Q, d_K, d_V, d_O, ...,
                                OPT_LINEAR_FEATURE_MAP_RELU, false, 0);
```

**Referências:**
- "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"
- "Rethinking Attention with Performers" (Choromanski et al., 2020)

---

### 9. FlashAttention-2 (2-Pass Algorithm)

**Conceito:** FlashAttention V2 usa 2-pass para melhor paralelismo.

**Complexidade:** O(N²) mas com melhor ocupação de GPU

**Vantagens:**
- Melhor ocupação de GPU
- Reduz recomputação
- Mais eficiente em hardware moderno

**Implementação:**
- **Pass 1:** Kernel computa max score por query
- **Pass 2:** Kernel computa softmax usando max conhecido

**API:**
```cuda
int flash_attention_v2_two_pass_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
);
```

**Exemplo de uso:**
```cuda
// Executa 2-pass attention
flash_attention_v2_two_pass_forward(d_Q, d_K, d_V, d_O, ..., false, 0);
```

**Referências:**
- "FlashAttention-2: Attention is Not All You Need" (Dao et al., 2023)

---

### 10. MQA/GQA Nativo

**Conceito:** Multi-Query Attention (MQA) e Grouped-Query Attention (GQA) compartilham heads K/V.

**Complexidade:** O(N²) mas com menos memória de KV cache

**Vantagens:**
- Reduz memória de KV cache
- Acelera inference
- MQA: 1 KV head para todos Q heads
- GQA: 1 KV head para cada grupo de Q heads

**Mapeamento:**
```
num_q_per_kv = num_q_heads / num_kv_heads
kv_head_idx = q_head_idx / num_q_per_kv
```

**API:**
```cuda
int flash_attention_mqa_gqa_forward(
    const float* Q,           // [batch, num_q_heads, seq_len, head_dim]
    const float* K,           // [batch, num_kv_heads, seq_len, head_dim]
    const float* V,           // [batch, num_kv_heads, seq_len, head_dim]
    float* O,                 // [batch, num_q_heads, seq_len, head_dim]
    int batch_size,
    int num_q_heads,         // Número de Q heads
    int num_kv_heads,        // Número de KV heads
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
);
```

**Exemplo de uso:**
```cuda
// MQA: 1 KV head para todos Q heads
flash_attention_mqa_gqa_forward(d_Q, d_K, d_V, d_O, ..., num_q_heads, 1, ..., false, 0);

// GQA: 4 Q heads por KV head (ex: 8 Q heads, 2 KV heads)
flash_attention_mqa_gqa_forward(d_Q, d_K, d_V, d_O, ..., 8, 2, ..., false, 0);
```

**Referências:**
- "GQA: Training Generalized Multi-Query Transformer Models" (Ainslie et al., 2023)
- "Fast Transformer Decoding: One Write-Head is All You Need" (Shazeer, 2019)

---

## Build e Testes

### Requisitos

- CUDA Toolkit 12.9+
- NVCC compiler
- GPU sm_61 ou superior (Pascal+)
- Visual Studio Build Tools (Windows)

### Compilação

```bash
cd tests\test_flash_attention_all_versions
build_optimizations_6_10.bat
```

### Executa Testes

```bash
cd tests\test_flash_attention_all_versions\build
test_optimizations_6_10.exe
```

### Estrutura de Arquivos

```
src/inference_pio/plugins/flash_attention/
└── flash_attention_sparse_recurrent.cu    # Implementação otimizações 6-10

tests/test_flash_attention_all_versions/
├── test_optimizations_6_10.cu             # Testes TDD
├── build_optimizations_6_10.bat           # Script de build
└── build/
    ├── flash_attention_sparse_recurrent.obj
    ├── flash_attention_optimizations_6_10.lib
    └── test_optimizations_6_10.exe        # Executável de testes
```

---

## Configurações

### Learned Sparse Attention

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `OPT_SPARSE_MAX_SELECTED` | 64 | Máximo de tokens selecionados |
| `OPT_SPARSE_DEFAULT_RATIO` | 0.25f | Ratio padrão de sparsity (25%) |

### Recurrent Attention

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `OPT_RECURRENT_DEFAULT_DECAY` | 0.95f | Decay padrão |
| `OPT_RECURRENT_MIN_DECAY` | 0.5f | Decay mínimo |
| `OPT_RECURRENT_MAX_DECAY` | 0.999f | Decay máximo |

### Linear Attention

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `OPT_LINEAR_FEATURE_MAP_EXP` | 0 | Feature map: exp(x) |
| `OPT_LINEAR_FEATURE_MAP_RELU` | 1 | Feature map: ReLU(x) |

### FlashAttention-2

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `OPT_FA2_PASS1_BLOCK_SIZE` | 128 | Block size para pass 1 |
| `OPT_FA2_PASS2_BLOCK_SIZE` | 256 | Block size para pass 2 |

### MQA/GQA

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `OPT_MQA_DEFAULT_RATIO` | 1 | MQA: 1 KV head |
| `OPT_GQA_DEFAULT_RATIO` | 4 | GQA: 4 Q heads por KV head |
| `OPT_GQA_MAX_RATIO` | 8 | Ratio máximo suportado |

---

## Testes Implementados

### Learned Sparse Attention
- ✅ `test_sparse_pattern_generation` - Geração de sparse pattern
- ✅ `test_sparse_forward_basic` - Forward pass básico
- ✅ `test_sparse_causal` - Máscara causal

### Recurrent Attention
- ✅ `test_recurrent_forward_basic` - Forward básico
- ✅ `test_recurrent_decay_values` - Diferentes valores de decay

### Linear Attention
- ✅ `test_linear_exp_forward` - Feature map exponencial
- ✅ `test_linear_relu_forward` - Feature map ReLU

### FlashAttention-2
- ✅ `test_fa2_two_pass_basic` - Forward básico 2-pass
- ✅ `test_fa2_causal` - Máscara causal
- ✅ `test_fa2_correctness` - Equivalência numérica com referência

### MQA/GQA
- ✅ `test_mqa_forward` - MQA (1 KV head)
- ✅ `test_gqa_forward` - GQA (4:1 ratio)
- ✅ `test_mqa_gqa_causal` - Máscara causal
- ✅ `test_mqa_gqa_correctness` - Equivalência numérica

### Edge Cases
- ✅ `test_invalid_parameters` - Parâmetros inválidos
- ✅ `test_small_sequences` - Sequências pequenas

---

## Critérios de Sucesso

- ✅ 5 otimizações implementadas (6-10)
- ✅ Compila sem erro em sm_61
- ✅ Testes TDD passam
- ✅ Zero dependências externas
- ✅ Princípio DRY seguido
- ✅ Código production-ready

---

## Comparação de Otimizações

| Otimização | Complexidade | Memória | Velocidade | Qualidade |
|------------|--------------|---------|------------|-----------|
| **6. Sparse** | O(N×K) | Baixa | Alta | Boa (K adequado) |
| **7. Recurrent** | O(N) | Constante | Muito Alta | Boa (decay ajustado) |
| **8. Linear** | O(N) | Baixa | Muito Alta | Aproximada |
| **9. FA-2** | O(N²) | Média | Alta | Exata |
| **10. MQA/GQA** | O(N²) | Reduzida | Alta | Exata |

**Recomendações:**
- **Sequências longas (>1024):** Use Recurrent (7) ou Linear (8)
- **Inference em produção:** Use MQA/GQA (10) para reduzir KV cache
- **Treinamento:** Use FA-2 (9) para qualidade máxima
- **Memória limitada:** Use Sparse (6) ou Linear (8)

---

## Notas de Implementação

### Arquitetura sm_61 (Pascal)

Todas otimizações são otimizadas para sm_61:
- Tile size dinâmico: 16 (head_dim≤64) ou 8 (head_dim>64)
- Shared memory limitado a 48KB
- Warp size fixo em 32

### Princípios Seguidos

1. **SEM dependências externas:** Apenas CUDA Runtime
2. **DRY:** Reutiliza `flash_attention_common.h`
3. **TDD:** Testes escritos antes/durante implementação
4. **Production-ready:** Error handling, validações, documentação

---

## Changelog

### 2026-03-20
- ✅ Implementação inicial otimizações 6-10
- ✅ Testes TDD completos
- ✅ Script de build
- ✅ Documentação

---

## Autores

Inference PIO Team

## Licença

Apache License 2.0
