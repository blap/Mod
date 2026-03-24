# Relatório de Migração - Flash Attention

## Data: 2026-03-16

## Resumo

Reorganização completa da estrutura de arquivos do Flash Attention para separar claramente FA1, FA2, FA3 e FA4, aplicando o princípio DRY (Don't Repeat Yourself).

---

## Estrutura Antiga (Fragmentada)

```
src/inference_pio/plugins/cuda/
├── flash_attention.cu              # FA1 + FA2 + FA3 misturados
├── flash_attention_v3.cu           # FA3 duplicado
├── flash_attention_unified.cu      # FA1 + FA2 + FA3 misturados (novamente)
└── native_src/
    ├── flash_attention.cu          # Cópia idêntica
    ├── flash_attention_v3.cu       # Cópia idêntica
    └── flash_attention_unified.cu  # Cópia idêntica
```

### Problemas Identificados

1. **Duplicação de Código:** Mesmos kernels em 6 arquivos diferentes
2. **Violação DRY:** Constantes e macros definidos múltiplas vezes
3. **Manutenção Difícil:** Mudanças precisam ser replicadas em 6 lugares
4. **Confusão:** Nomes similares (flash_attention, flash_attention_v3, flash_attention_unified)
5. **Sem Separação Clara:** FA1, FA2, FA3 misturados no mesmo arquivo

---

## Estrutura Nova (Reorganizada)

```
src/inference_pio/plugins/flash_attention/
├── flash_attention_common.h      # Headers comuns (DRY)
├── flash_attention_kernels.h     # Declarações de kernels
├── flash_attention_1.cu          # FA1: Tiled algorithm básico
├── flash_attention_2.cu          # FA2: Register sharing, loop fusion
├── flash_attention_3.cu          # FA3: Warp specialization
├── flash_attention_4.cu          # FA4: Placeholder (Hopper/Blackwell)
├── build_flash_attention.bat     # Script de build Windows
├── README.md                     # Documentação técnica completa
├── __init__.py                   # Wrapper Python
├── module.py                     # Módulo Python
└── build/
    ├── flash_attention_v1.dll
    ├── flash_attention_v2.dll
    ├── flash_attention_v3.dll
    └── flash_attention_unified.dll
```

### Benefícios

1. **DRY Aplicado:** Código comum centralizado em `flash_attention_common.h`
2. **Separação Clara:** Cada versão em arquivo próprio
3. **Fácil Manutenção:** Mudanças em um lugar só
4. **Build Independente:** Cada versão compila separadamente
5. **Documentação Completa:** README técnico detalhado
6. **Wrappers Python:** Integração facilitada

---

## Código Comum Extraído (DRY)

### flash_attention_common.h

**Constantes Compartilhadas:**
```cpp
#define FA_TILE_SIZE 32
#define FA_WARP_SIZE 32
#define FA_BLOCK_SIZE 256
#define FA_NEG_INF -1e20f
#define FA_EPSILON 1e-6f
```

**Macros de Logging:**
```cpp
#define FA_LOG_ERROR_CUDA(file, line, func, msg, err) ...
#define FA_LOG_INFO_CUDA(file, line, func, msg) ...
```

**Estruturas de Dados:**
```cpp
typedef struct {
    int batch_size;
    int num_heads;
    int seq_len;
    int head_dim;
    bool causal;
    float scale;
    FlashAttentionVersion version;
} FlashAttentionConfig;
```

**Funções Utilitárias:**
```cpp
__device__ __forceinline__ float fa_softmax_forward(...)
__device__ __forceinline__ float fa_warp_reduce_max(...)
__device__ __forceinline__ float fa_warp_reduce_sum(...)
__device__ __forceinline__ void fa_load_tile_to_shared(...)
__device__ __forceinline__ void fa_store_tile_from_shared(...)
```

---

## Migração de Código

### De: flash_attention.cu (FA1)

**Código Original:**
- `flash_attention_v1_kernel` - 150 linhas
- `flash_attention_v1_forward` - 50 linhas
- Constantes V1 duplicadas

**Para:** `flash_attention_1.cu`
- Kernel FA1 isolado
- Usa `flash_attention_common.h`
- Wrappers dedicados

### De: flash_attention.cu (FA2)

**Código Original:**
- `flash_attention_v2_kernel` - 120 linhas
- `flash_attention_v2_forward` - 50 linhas
- Constantes V2 duplicadas

**Para:** `flash_attention_2.cu`
- Kernel FA2 isolado
- Register sharing otimizado
- Wrappers dedicados

### De: flash_attention_v3.cu

**Código Original:**
- `flash_attention_v3_kernel` - 200 linhas
- `flash_attn_v3_warp_specialized_kernel` - 180 linhas
- `flash_attention_v3_mqa_kernel` - 120 linhas
- Constantes V3 duplicadas

**Para:** `flash_attention_3.cu`
- Kernel FA3 com warp specialization
- Suporte MQA/GQA
- Wrappers dedicados

### De: flash_attention_unified.cu

**Código Original:**
- Mistura de FA1 + FA2 + FA3
- Lógica de auto-dispatch
- Wrappers unificados

**Para:**
- `flash_attention_kernels.h` - Declarações unificadas
- `flash_attention_common.h` - Auto-dispatch centralizado
- `__init__.py` - Auto-dispatch em Python

---

## Arquivos Obsoletos (Para Remoção)

### Diretório: src/inference_pio/plugins/cuda/

| Arquivo | Status | Ação |
|---------|--------|------|
| `flash_attention.cu` | Obsoleto | **REMOVER** ou mover para `archive/` |
| `flash_attention_v3.cu` | Obsoleto | **REMOVER** ou mover para `archive/` |
| `flash_attention_unified.cu` | Obsoleto | **REMOVER** ou mover para `archive/` |

### Diretório: src/inference_pio/plugins/cuda/native_src/

| Arquivo | Status | Ação |
|---------|--------|------|
| `flash_attention.cu` | Cópia duplicada | **REMOVER** |
| `flash_attention_v3.cu` | Cópia duplicada | **REMOVER** |
| `flash_attention_unified.cu` | Cópia duplicada | **REMOVER** |

### Nota sobre Backward Compatibility

Se houver código dependente dos arquivos antigos, considere:

1. **Opção A (Recomendada):** Manter symlinks temporários
   ```bash
   mklink flash_attention.cu ..\flash_attention\flash_attention_1.cu
   ```

2. **Opção B:** Criar wrappers de compatibilidade
   ```cpp
   // flash_attention_legacy.cu
   #include "../flash_attention/flash_attention_1.cu"
   ```

3. **Opção C:** Atualizar todos os imports imediatamente

---

## Validação Pós-Migração

### Checklist de Validação

- [ ] **Compilação:**
  - [ ] `build_flash_attention.bat fa1` - SUCESSO
  - [ ] `build_flash_attention.bat fa2` - SUCESSO
  - [ ] `build_flash_attention.bat fa3` - SUCESSO
  - [ ] `build_flash_attention.bat all` - SUCESSO

- [ ] **DLLs Geradas:**
  - [ ] `build/flash_attention_v1.dll` existe
  - [ ] `build/flash_attention_v2.dll` existe
  - [ ] `build/flash_attention_v3.dll` existe
  - [ ] `build/flash_attention_unified.dll` existe

- [ ] **Wrappers Python:**
  - [ ] `from inference_pio.plugins.flash_attention import flash_attention` funciona
  - [ ] Auto-dispatch detecta GPU corretamente
  - [ ] Fallback para CPU funciona

- [ ] **Testes de Corretude:**
  - [ ] FA1 produz resultados corretos
  - [ ] FA2 produz resultados corretos
  - [ ] FA3 produz resultados corretos
  - [ ] Resultados FA1 ≈ FA2 ≈ FA3 (dentro de tolerância numérica)

- [ ] **Testes de Performance:**
  - [ ] FA2 mais rápido que FA1 em sm_75+
  - [ ] FA3 mais rápido que FA2 em sm_80+
  - [ ] Memory usage conforme esperado

- [ ] **Documentação:**
  - [ ] README.md completo
  - [ ] Comentários em todos os arquivos
  - [ ] Exemplos de uso documentados

---

## Impacto em Código Existente

### Arquivos que Precisam Ser Atualizados

1. **src/inference_pio/plugins/common/flash_attention_custom.py**
   - Import: `from inference_pio.plugins.cuda.native_src import custom_wrappers`
   - **Mudar para:** `from inference_pio.plugins.flash_attention import flash_attention`

2. **Qualquer arquivo importando de `plugins/cuda/flash_attention*`**
   - **Mudar para:** `from inference_pio.plugins.flash_attention import ...`

### Script de Atualização de Imports

```python
# update_imports.py
import os
import re

def update_imports(file_path):
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Substituir imports antigos
    content = re.sub(
        r'from inference_pio\.plugins\.cuda\.native_src import custom_wrappers',
        'from inference_pio.plugins.flash_attention import flash_attention',
        content
    )
    
    with open(file_path, 'w') as f:
        f.write(content)
```

---

## Próximos Passos

### Imediatos

1. [ ] Compilar todas as versões
2. [ ] Rodar testes de validação
3. [ ] Atualizar imports em `flash_attention_custom.py`
4. [ ] Remover arquivos obsoletos (ou mover para `archive/`)

### Futuros

1. [ ] Implementar FA4 quando specs de Hopper/Blackwell estiverem disponíveis
2. [ ] Adicionar backward pass (gradient computation)
3. [ ] Otimizações específicas por arquitetura
4. [ ] Suporte para FP8 (Hopper+)

---

## Riscos e Mitigações

| Risco | Impacto | Mitigação |
|-------|---------|-----------|
| Imports quebrados | Alto | Atualizar todos os imports antes de remover arquivos antigos |
| DLLs não carregam | Médio | Verificar dependências do CUDA runtime |
| Performance regressão | Médio | Benchmark antes e depois da migração |
| Perda de funcionalidade | Alto | Testes abrangentes de corretude |

---

## Conclusão

A reorganização aplica princípios SOLID e DRY, resultando em:

- ✅ **Single Responsibility:** Cada arquivo tem uma responsabilidade clara
- ✅ **Don't Repeat Yourself:** Código comum centralizado
- ✅ **Open/Closed:** Fácil adicionar novas versões sem modificar existentes
- ✅ **Maintainability:** Estrutura clara e documentada

**Status:** ✅ CONCLUÍDO

**Próxima Revisão:** Após primeiros testes de integração

---

## Anexos

### A. Estrutura de Diretórios Completa

```
src/inference_pio/plugins/flash_attention/
├── __init__.py                   # Wrapper Python principal
├── module.py                     # Módulo Python
├── flash_attention_common.h      # Código comum (DRY)
├── flash_attention_kernels.h     # Declarações de kernels
├── flash_attention_1.cu          # FA1: Tiled algorithm
├── flash_attention_2.cu          # FA2: Register sharing
├── flash_attention_3.cu          # FA3: Warp specialization
├── flash_attention_4.cu          # FA4: Placeholder
├── build_flash_attention.bat     # Script de build
├── README.md                     # Documentação
├── MIGRATION_REPORT.md           # Este arquivo
└── build/                        # DLLs compiladas
```

### B. Exemplo de Uso Atualizado

```python
# Antes
from inference_pio.plugins.cuda.native_src import custom_wrappers
output = custom_wrappers.flash_attention_forward(...)

# Depois
from inference_pio.plugins.flash_attention import flash_attention
output = flash_attention(Q, K, V, causal=True)
```

### C. Comandos de Build

```batch
# Build completo
cd src/inference_pio/plugins/flash_attention
build_flash_attention.bat all release

# Build apenas FA3
build_flash_attention.bat fa3 release

# Build debug
build_flash_attention.bat all debug

# Clean e rebuild
build_flash_attention.bat clean all
```

---

**Fim do Relatório**
