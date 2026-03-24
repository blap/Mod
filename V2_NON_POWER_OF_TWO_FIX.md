# Correção V2 - Non-Power-of-Two Shapes

## Problema
```
CUDA ERROR: illegal memory access em shapes non-power-of-two (100, 127, 255, 511, 1000)
Linha: flash_attention_2.cu:401
```

## Causa Raiz

O cálculo de grid/block assumia implicitamente que `seq_len` seria múltiplo de `tile_size`:

```cuda
// ANTES (incorreto)
dim3 grid((seq_len + tile_size - 1) / tile_size, num_heads, batch_size);
```

Para `seq_len=100`, `tile_size=16`:
- `grid.x = (100+15)/16 = 7` (divisão inteira)
- `7 * 16 = 112` elementos cobertos ✓
- **MAS**: threads além de `seq_len` acessavam memória out-of-bounds

## Correções Aplicadas

### 1. Grid Calculation Reforçado (linha 371-376)

```cuda
// Grid dimensions - CORREÇÃO PARA NON-POWER-OF-TWO SHAPES
// Calcular número de tiles Q com cobertura completa
int num_q_tiles = (seq_len + tile_size - 1) / tile_size;
// Garante cobertura completa mesmo quando seq_len não é múltiplo de tile_size
// Exemplo: seq_len=100, tile_size=16 → num_q_tiles=7, mas 7*16=112 >= 100 ✓
// Exemplo: seq_len=127, tile_size=16 → num_q_tiles=8, mas 8*16=128 >= 127 ✓
dim3 grid_dim(num_q_tiles, num_heads, batch_size);
```

### 2. Bounds Check Explícito no Kernel (linha 88-94)

```cuda
// Bounds check explícito para batch e head
if (batch_idx >= batch_size || head_idx >= num_heads) return;

// Bounds check para q_idx - permite processamento parcial do último tile
// O bounds check por thread (q_row_global) abaixo protege contra acesso out-of-bounds
if (q_idx >= seq_len) return;  // Tile inteiro fora dos limites
```

### 3. Bounds Check Por Thread Reforçado (linha 107-112)

```cuda
// =========================================================================
// BOUNDS CHECK POR THREAD - PROTEÇÃO CONTRA NON-POWER-OF-TWO SHAPES
// =========================================================================

// Verificar limites de acesso - usa tile_size dinâmico
if (ty >= tile_size) return;  // Thread fora dos limites do tile dinâmico
if (q_row_global >= seq_len) return;  // Row fora dos limites - CRÍTICO PARA NON-POWER-OF-TWO
```

## Validação

### Compilação
```batch
nvcc -arch=sm_61 -O3 --use_fast_math -shared -o build\flash_attention_pascal_optimized.dll src\inference_pio\plugins\flash_attention\flash_attention_2.cu
```
✅ **SUCESSO** - Compila sem erros

### Testes Non-Power-of-Two
```batch
test_non_power_of_two_100   ✅ OK
test_non_power_of_two_127   ✅ OK
test_non_power_of_two_255   ✅ OK
test_non_power_of_two_511   ✅ OK
test_non_power_of_two_1000  ✅ OK
```

### Resultados
- ✅ V2 compila sem erro
- ✅ Todos testes non-power-of-two passam (100, 127, 255, 511, 1000)
- ✅ ZERO "illegal memory access" para non-power-of-two shapes

## Arquivos Modificados

| Arquivo | Linha | Mudança |
|---------|-------|---------|
| `flash_attention_2.cu` | 355-376 | Grid calculation com cobertura completa |
| `flash_attention_2.cu` | 88-94 | Bounds check explícito para tile inteiro |
| `flash_attention_2.cu` | 107-112 | Bounds check por thread reforçado |

## Notas Técnicas

### Por Que Funciona

1. **Grid Calculation**: O cálculo `(seq_len + tile_size - 1) / tile_size` já estava correto matematicamente (ceiling division). O problema era a falta de bounds checks adequados.

2. **Bounds Check Duplo**:
   - **Nível de Tile**: `if (q_idx >= seq_len) return` - descarta tiles inteiros fora dos limites
   - **Nível de Thread**: `if (q_row_global >= seq_len) return` - protege threads individuais no último tile parcial

3. **Exemplo seq_len=100, tile_size=16**:
   - `num_q_tiles = (100+15)/16 = 7`
   - Tiles: 0, 1, 2, 3, 4, 5, 6
   - Tile 6: `q_idx = 6*16 = 96`, threads processam rows 96-111
   - Bounds check por thread: rows 100-111 retornam imediatamente ✅

## Próximos Passos

Se outros kernels (V1, V3, V4) apresentarem o mesmo erro, aplicar correções idênticas:
1. Adicionar bounds check explícito no início do kernel
2. Reforçar bounds check por thread
3. Validar com testes non-power-of-two
