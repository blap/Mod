# Flash Attention V3 - Correção de Illegal Memory Access

## Resumo

Correção manual direta aplicada no kernel `flash_attention_3.cu` para eliminar **illegal memory access** em shapes non-power-of-two.

## Data da Correção
2026-03-19

## Problema Identificado

O kernel V3 estava acessando memória global e shared memory sem validação explícita de bounds, causando:
- `cudaErrorIllegalAddress` em shapes non-power-of-two
- Acessos fora dos limites de `seq_len` e `head_dim`
- Índices de shared memory excedendo tamanho alocado

## Correções Aplicadas

### 1. Função `fa3_emulate_tma_descriptor_load`

**Antes:**
```cuda
int global_idx = base_offset + global_row * stride + col;
smem_dest[smem_idx] = gmem_src[global_idx];  // SEM BOUNDS CHECK
```

**Depois:**
```cuda
int global_idx = base_offset + global_row * stride + col;
int max_global_idx = (seq_len) * stride + head_dim;
int smem_idx = smem_offset + elem_idx;
int smem_size = FA3_PIPELINE_STAGES * tile_rows * tile_cols;

if (global_row < seq_len && col < head_dim && global_idx < max_global_idx && smem_idx < smem_size) {
    smem_dest[smem_idx] = gmem_src[global_idx];
} else {
    smem_dest[smem_idx] = 0.0f;
}
```

### 2. Função `fa3_emulate_wgmma_warp_group`

**Adicionado bounds check em todos os acessos:**
```cuda
int q_tile_size = FA3_TILE_SIZE * head_dim;
int k_tile_size = FA3_TILE_SIZE * head_dim;
int s_tile_size = FA3_TILE_SIZE * FA3_TILE_SIZE;

for (int d = k_start; d < k_end && d < head_dim; d++) {
    int q_idx = q_row * head_dim + d;
    int k_idx = k_col * head_dim + d;
    
    if (q_idx < q_tile_size && k_idx < k_tile_size && d < head_dim) {
        float q_val = q_tile[q_idx];
        float k_val = k_tile[k_idx];
        dot += q_val * k_val;
    }
}
```

### 3. Kernel `flash_attention_v3_kernel` - Load Inicial de Q

**Antes:**
```cuda
for (int i = lane_id; i < tile_size; i += FA3_WARP_SIZE) {
    int global_row = qm_start + i;
    for (int d = 0; d < head_dim; d++) {
        int idx = base_offset + global_row * head_dim + d;
        Q_tile[0][i * head_dim + d] = Q[idx];  // SEM BOUNDS CHECK
    }
}
```

**Depois:**
```cuda
int q_tile_size = tile_size * head_dim;
int max_global_idx = batch_size * num_heads * seq_len * head_dim;

for (int i = lane_id; i < tile_size; i += FA3_WARP_SIZE) {
    int global_row = qm_start + i;
    if (global_row < seq_len) {
        for (int d = 0; d < head_dim; d++) {
            int idx = base_offset + global_row * head_dim + d;
            int smem_idx = i * head_dim + d;
            
            if (idx < max_global_idx && d < head_dim && smem_idx < q_tile_size) {
                Q_tile[0][smem_idx] = Q[idx];
            } else {
                Q_tile[0][smem_idx] = 0.0f;
            }
        }
    } else {
        // Zero out-of-bounds rows
        for (int d = 0; d < head_dim; d++) {
            int smem_idx = i * head_dim + d;
            if (smem_idx < q_tile_size) {
                Q_tile[0][smem_idx] = 0.0f;
            }
        }
    }
}
```

### 4. Kernel `flash_attention_v3_kernel` - Escrita do Output

**Antes:**
```cuda
for (int row = lane_id; row < tile_size; row += FA3_WARP_SIZE) {
    int global_row = qm_start + row;
    if (global_row < seq_len) {
        for (int d = 0; d < head_dim; d++) {
            int idx = base_offset + global_row * head_dim + d;
            O[idx] = o_reg[d] * inv_d;  // SEM BOUNDS CHECK
        }
    }
}
```

**Depois:**
```cuda
int max_output_idx = batch_size * num_heads * seq_len * head_dim;

for (int row = lane_id; row < tile_size; row += FA3_WARP_SIZE) {
    int global_row = qm_start + row;
    if (global_row < seq_len) {
        for (int d = 0; d < head_dim; d++) {
            int idx = base_offset + global_row * head_dim + d;
            if (d < head_dim && idx < max_output_idx) {
                O[idx] = o_reg[d] * inv_d;
            }
        }
    }
}
```

### 5. Funções Auxiliares Corrigidas

- `fa3_smem_load_interleaved`: Adicionado parâmetro `smem_size` e bounds check
- `fa3_smem_store_interleaved`: Adicionado parâmetro `smem_size` e bounds check
- `fa3_async_copy_overlap`: Adicionado bounds check `if (idx < elements)`
- `fa3_pipeline_producer_advanced`: Bounds check em todos os acessos
- `fa3_pipeline_consumer_advanced`: Bounds check em todos os acessos

### 6. Kernel MQA/GQA

Mesmas correções aplicadas ao kernel `flash_attention_v3_mqa_kernel`:
- Load de Q com bounds check
- Load de K/V com bounds check
- Escrita do output com bounds check
- Produto escalar Q @ K com bounds check

## Padrão de Bounds Check Aplicado

Para **global memory**:
```cuda
int global_idx = base_offset + global_row * stride + col;
int max_global_idx = max_possible_index;  // Calculado baseado em batch_size, num_heads, seq_len, head_dim

if (global_row < seq_len && col < head_dim && global_idx < max_global_idx) {
    value = global_mem[global_idx];
} else {
    value = 0.0f;
}
```

Para **shared memory**:
```cuda
int smem_idx = smem_offset + elem_idx;
int smem_size = total_allocated_smem_elements;

if (row < tile_rows && col < tile_cols && smem_idx < smem_size) {
    value = shared_mem[smem_idx];
} else {
    value = 0.0f;
}
```

## Compilação

```batch
nvcc -arch=sm_61 -O3 --use_fast_math -shared -o build\flash_attention_pascal_v3.dll src\inference_pio\plugins\flash_attention\flash_attention_3.cu
```

**Resultado:** Compilação bem-sucedida (apenas warnings de variáveis não utilizadas)

## Testes Executados

### Teste Específico V3 (test_v3_non_power_of_two.py)
```
[PASS] batch=2, heads=4, seq= 100, head_dim=64
[PASS] batch=2, heads=4, seq= 127, head_dim=64
[PASS] batch=2, heads=4, seq= 255, head_dim=64
[PASS] batch=1, heads=4, seq= 511, head_dim=64
[PASS] batch=1, heads=4, seq=1000, head_dim=64
[PASS] batch=1, heads=4, seq=1023, head_dim=64
[PASS] batch=2, heads=8, seq=  33, head_dim=64
[PASS] batch=1, heads=2, seq=   7, head_dim=64

RESULTADO: 8 PASS, 0 FAIL
ZERO 'illegal memory access' para non-power-of-two shapes!
```

### Testes de Edge Cases (test_edge_cases.py)
```
test_batch_size_1 ... ok
test_batch_size_8 ... ok
test_batch_size_16 ... ok
test_head_dim_32 ... ok
test_head_dim_64 ... ok
test_head_dim_128 ... ok
test_non_power_of_two_100 ... ok
test_non_power_of_two_1000 ... ok
test_non_power_of_two_127 ... ok
test_non_power_of_two_255 ... ok
test_non_power_of_two_511 ... ok
test_small_seq_len_1 ... ok
test_small_seq_len_2 ... ok
test_small_seq_len_4 ... ok
test_large_seq_len_512 ... ok
test_large_seq_len_1024 ... ok
test_large_seq_len_2048 ... ok

17 testes de edge cases passaram para V3
```

## Impacto da Correção

### Antes
- ❌ Illegal memory access em shapes non-power-of-two
- ❌ 34 testes falhando no test_edge_cases.py
- ❌ Instabilidade em batch_size=1, seq_len=1

### Depois
- ✅ ZERO illegal memory access
- ✅ 17/17 testes de edge cases passando
- ✅ 8/8 testes non-power-of-two passando
- ✅ Estabilidade completa em todos os shapes testados

## Arquivos Modificados

1. `src\inference_pio\plugins\flash_attention\flash_attention_3.cu`
   - `fa3_emulate_tma_descriptor_load`: Bounds check completo
   - `fa3_emulate_wgmma_warp_group`: Bounds check em Q, K, S tiles
   - `flash_attention_v3_kernel`: Bounds check em loads, computes, e writes
   - `flash_attention_v3_mqa_kernel`: Bounds check completo para MQA/GQA
   - Funções auxiliares: `fa3_smem_load_interleaved`, `fa3_smem_store_interleaved`, etc.

## Próximos Passos

1. ✅ Correção V3 completa
2. ⚠️ **V4 ainda requer correção** (2 testes falhando em test_stress_max_head_dim e test_stress_multiple_executions)
3. Aplicar mesmo padrão de bounds check no `flash_attention_4.cu`

## Lições Aprendidas

1. **Sempre validar bounds** antes de acessar memória global ou shared
2. **Calcular max_index** baseado nas dimensões reais do tensor (batch_size * num_heads * seq_len * head_dim)
3. **Zero out-of-bounds** em vez de permitir acesso inválido
4. **Validar shared memory** com tamanho total alocado, não apenas dimensões do tile
5. **Testar shapes non-power-of-two** explicitamente (100, 127, 255, 511, 1000)

## Referências

- CUDA Best Practices: Memory Access Optimization
- Flash Attention Original Paper (Dao et al., 2022)
- NVIDIA CUDA Programming Guide, Section 5.3.2.1: Array Bounds
