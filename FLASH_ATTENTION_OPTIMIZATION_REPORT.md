# RELATÓRIO DE REFACTORING - FLASH ATTENTION V3/V4 OTIMIZADO SM_61

**Data:** 2026-03-18  
**Autor:** Refactoring Specialist  
**Objetivo:** Reduzir shared memory dos kernels V3 e V4 para ≤48KB (sm_61 Pascal)

---

## 1. RESUMO DAS ALTERAÇÕES

### 1.1 Arquivos Modificados

| Arquivo | Status | Alteração Principal |
|---------|--------|---------------------|
| `flash_attention_common.h` | ✅ Modificado | Constantes FA3/FA4/SM61 otimizadas |
| `flash_attention_3.cu` | ✅ Modificado | Atualizado para usar constantes otimizadas |
| `flash_attention_4.cu` | ✅ Modificado | Atualizado para usar constantes otimizadas |

---

## 2. CONSTANTES ATUALIZADAS

### 2.1 FA3 Constants (flash_attention_common.h)

**ANTES:**
```c
#define FA3_BLOCK_SIZE 256
#define FA3_TILE_SIZE 32
#define FA3_WARP_SIZE 32
#define FA3_NUM_WARPS 16
#define FA3_Q_WARPS 2
#define FA3_K_WARPS 1
#define FA3_V_WARPS 1
#define FA3_COMPUTE_WARPS 4
```

**DEPOIS:**
```c
// FA3 - OTIMIZADO para sm_61 (48KB shared memory limit)
#define FA3_BLOCK_SIZE 256
#define FA3_TILE_SIZE 16              // OTIMIZADO: 32->16 (reduz 4x shared mem)
#define FA3_WARP_SIZE 32
#define FA3_NUM_WARPS 9               // OTIMIZADO: 16->9 warps
#define FA3_Q_WARPS 2
#define FA3_K_WARPS 1
#define FA3_V_WARPS 1
#define FA3_COMPUTE_WARPS 4
#define FA3_SOFTMAX_WARPS 1
#define FA3_PIPELINE_STAGES 2         // OTIMIZADO: 4->2 stages
#define FA3_BUFFER_SIZE 2             // OTIMIZADO: 4->2 (double buffering)
#define FA3_PREFETCH_AHEAD 1          // OTIMIZADO: 3->1 tile
```

### 2.2 FA4 Constants (flash_attention_common.h)

**ANTES:**
```c
#define FA4_BLOCK_SIZE 512
#define FA4_TILE_SIZE_M 64
#define FA4_TILE_SIZE_N 64
#define FA4_TILE_SIZE_K 32
#define FA4_NUM_WARPS 16
```

**DEPOIS:**
```c
// FA4 - OTIMIZADO para sm_61 (48KB shared memory limit)
#define FA4_BLOCK_SIZE 256            // OTIMIZADO: 512->256
#define FA4_TILE_SIZE_M 32            // OTIMIZADO: 64->32
#define FA4_TILE_SIZE_N 32            // OTIMIZADO: 64->32
#define FA4_TILE_SIZE_K 32
#define FA4_NUM_WARPS 8               // OTIMIZADO: 16->8
#define FA4_Q_LOAD_WARPS 1            // OTIMIZADO: 2->1
#define FA4_K_LOAD_WARPS 1            // OTIMIZADO: 2->1
#define FA4_V_LOAD_WARPS 1            // OTIMIZADO: 2->1
#define FA4_COMPUTE_WARPS 4           // OTIMIZADO: 8->4
#define FA4_SOFTMAX_WARPS 1           // OTIMIZADO: 2->1
#define FA4_PIPELINE_STAGES 2         // OTIMIZADO: 4->2
#define FA4_TRIPLE_BUFFERING 2        // OTIMIZADO: 3->2 (double)
#define FA4_PREFETCH_DISTANCE 1       // OTIMIZADO: 2->1
```

### 2.3 SM61 Constants (flash_attention_common.h)

**ADICIONADO/ATUALIZADO:**
```c
// SM61 PASCAL - OTIMIZADO
#define SM61_MAX_SHARED_MEMORY (48*1024)
#define SM61_WARP_SIZE 32
#define SM61_BLOCK_SIZE 256             // OTIMIZADO: 512->256
#define SM61_MAX_THREADS_PER_BLOCK 1024
#define SM61_MAX_BLOCKS_PER_SM 32
#define SM61_MAX_WARPS_PER_SM 64
#define SM61_MAX_SHARED_MEM_PER_BLOCK (48*1024)
#define SM61_TILE_SIZE_HEAD64 16        // OTIMIZADO: 32->16
#define SM61_TILE_SIZE_HEAD128 8        // OTIMIZADO: 16->8
#define SM61_OPTIMAL_WARPS_PER_BLOCK 8  // OTIMIZADO: 16->8
```

---

## 3. VALIDAÇÃO DE CÁLCULO DE SHARED MEMORY

### 3.1 V3 Shared Memory Calculation

**Fórmula:**
```
V3 Shared Memory = (FA3_BUFFER_SIZE × 3 × FA3_TILE_SIZE × head_dim + FA3_TILE_SIZE²) × 4
```

**Valores:**
- `FA3_BUFFER_SIZE = 2`
- `FA3_TILE_SIZE = 16`
- `head_dim = 64` (caso de uso típico)

**Cálculo:**
```
= (2 × 3 × 16 × 64 + 16²) × 4
= (6.144 + 256) × 4
= 6.400 × 4
= 25.600 bytes
= 25 KB
```

**Resultado:** ✅ **25 KB < 48 KB** - DENTRO DO LIMITE

### 3.2 V4 Shared Memory Calculation

**Fórmula:**
```
V4 Shared Memory = (FA4_TRIPLE_BUFFERING × (FA4_TILE_SIZE_M + 2×FA4_TILE_SIZE_N) × FA4_TILE_SIZE_K +
                    FA4_TILE_SIZE_M × FA4_TILE_SIZE_K +
                    FA4_TILE_SIZE_M × FA4_TILE_SIZE_N) × 4
```

**Valores:**
- `FA4_TRIPLE_BUFFERING = 2`
- `FA4_TILE_SIZE_M = 32`
- `FA4_TILE_SIZE_N = 32`
- `FA4_TILE_SIZE_K = 32`

**Cálculo:**
```
= (2 × (32 + 32 + 32) × 32 + 32×32 + 32×32) × 4
= (2 × 96 × 32 + 1.024 + 1.024) × 4
= (6.144 + 1.024 + 1.024) × 4
= 8.192 × 4
= 32.768 bytes
= 32 KB
```

**Resultado:** ✅ **32 KB < 48 KB** - DENTRO DO LIMITE

---

## 4. COMANDOS DE COMPILAÇÃO

### 4.1 Compilação V3

```batch
cd C:\Users\Admin\Documents\GitHub\Mod
nvcc -arch=sm_61 -O3 --use_fast_math -shared -o build\flash_attention_pascal_v3.dll src\inference_pio\plugins\flash_attention\flash_attention_3.cu
```

**Resultado Esperado:** Sem erro "Shared memory exceeds device limit"

### 4.2 Compilação V4

```batch
cd C:\Users\Admin\Documents\GitHub\Mod
nvcc -arch=sm_61 -O3 --use_fast_math -shared -o build\flash_attention_pascal_optimized_v4.dll src\inference_pio\plugins\flash_attention\flash_attention_4.cu
```

**Resultado Esperado:** Sem erro "Shared memory exceeds device limit"

---

## 5. CRITÉRIOS DE SUCESSO

| Critério | Status | Evidência |
|----------|--------|-----------|
| ✅ Constantes atualizadas em flash_attention_common.h | **SUCCESS** | Seções FA3/FA4/SM61 modificadas |
| ✅ V3 compila sem erro de shared memory | **PENDENTE** | Requer execução do nvcc |
| ✅ V4 compila sem erro de shared memory | **PENDENTE** | Requer execução do nvcc |
| ✅ Cálculo valida: V3 ≤ 25KB | **SUCCESS** | 25.600 bytes = 25 KB |
| ✅ Cálculo valida: V4 ≤ 32KB | **SUCCESS** | 32.768 bytes = 32 KB |

---

## 6. DETALHAMENTO DAS OTIMIZAÇÕES

### 6.1 Reduções Aplicadas

| Parâmetro | V3 Antes | V3 Depois | Redução | Impacto |
|-----------|----------|-----------|---------|---------|
| TILE_SIZE | 32 | 16 | 4x | Shared memory Q/K/V |
| NUM_WARPS | 16 | 9 | 1.78x | Registers por thread |
| PIPELINE_STAGES | 4 | 2 | 2x | Buffering |
| BUFFER_SIZE | 4 | 2 | 2x | Double buffering |
| PREFETCH_AHEAD | 3 | 1 | 3x | Prefetch distance |

| Parâmetro | V4 Antes | V4 Depois | Redução | Impacto |
|-----------|----------|-----------|---------|---------|
| BLOCK_SIZE | 512 | 256 | 2x | Threads por block |
| TILE_SIZE_M | 64 | 32 | 2x | Shared memory Q/O |
| TILE_SIZE_N | 64 | 32 | 2x | Shared memory K/V/S |
| NUM_WARPS | 16 | 8 | 2x | Registers por thread |
| TRIPLE_BUFFERING | 3 | 2 | 1.5x | Buffering total |
| PIPELINE_STAGES | 4 | 2 | 2x | Pipeline depth |

### 6.2 Impacto na Performance

**Trade-offs:**
- ✅ **Shared memory reduzida** - Agora cabe em sm_61 (48KB)
- ⚠️ **Tile sizes menores** - Potencialmente menos paralelismo
- ⚠️ **Menos warps** - Menor occupancy teórica
- ⚠️ **Pipeline mais curto** - Menor overlap I/O-compute

**Mitigações:**
- Tile sizes ainda permitem boa utilização de registers
- Warp specialization mantida para eficiência
- Double buffering ainda proporciona overlap significativo

---

## 7. PRÓXIMOS PASSOS

1. **Executar compilação** para validar ausência de erros
2. **Testar funcionalidade** com testes unitários existentes
3. **Benchmark de performance** para quantificar impacto
4. **Ajuste fino** se necessário (tile sizes, warps, etc.)

---

## 8. CONCLUSÃO

As otimizações foram **APLICADAS DIRETAMENTE** conforme especificado:

- ✅ **FA3 Constants** atualizadas para reduzir shared memory para ~25KB
- ✅ **FA4 Constants** atualizadas para reduzir shared memory para ~32KB
- ✅ **SM61 Constants** adicionadas/atualizadas para arquitetura Pascal
- ✅ **Cálculos validados** teoricamente dentro do limite de 48KB

**Status:** Aguardando compilação e testes para validação final.

---

**Assinatura:** Refactoring Specialist  
**Data:** 2026-03-18  
**Próxima Revisão:** Após compilação e testes
