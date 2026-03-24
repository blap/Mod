# Relatório de Eliminação do Diretório common/

## Status: PENDENTE

O diretório `src/inference_pio/common/` ainda existe e precisa ser eliminado.

## Arquivos Criados para Eliminação

1. **scripts/eliminar_common_final.py** - Script completo de eliminação
2. **eliminar_now.py** - Script simples de eliminação
3. **copy_complete.py** - Script para copiar arquivo prompt_utils.py

## Execução Manual

### Opção 1: Usar script completo

```bash
cd C:\Users\Admin\Documents\GitHub\Mod
python scripts/eliminar_common_final.py
```

### Opção 2: Usar script simples

```bash
cd C:\Users\Admin\Documents\GitHub\Mod
python eliminate_now.py
```

### Opção 3: Eliminação manual

```bash
# 1. Copiar prompt_utils.py
copy src\inference_pio\common\processing\prompt_utils.py src\inference_pio\models\qwen3_0_6b\utils\prompt_utils.py

# 2. Atualizar import em benchmark_inference.py (já feito)

# 3. Eliminar common/
rmdir /s /q src\inference_pio\common
```

## Estado Atual

### Diretório common/
- **Status**: Ainda existe
- **Localização**: `src/inference_pio/common/`
- **Subdiretórios**: 14 (attention, config, cuda_kernels, custom_components, hardware, interfaces, layers, managers, memory, optimization, processing, security, testing, utils)

### Arquivo benchmark_inference.py
- **Status**: Import já atualizado para `from ..utils.prompt_utils import`
- **Problema**: Arquivo truncado (30 linhas) - precisa ser restaurado do git

### Arquivo prompt_utils.py (destino)
- **Status**: Copiado parcialmente (50 linhas, truncado)
- **Localização**: `src/inference_pio/models/qwen3_0_6b/utils/prompt_utils.py`
- **Problema**: Precisa ser copiado completo do original

## Ações Necessárias

1. ✅ Import em benchmark_inference.py atualizado
2. ❌ Copiar prompt_utils.py completo
3. ❌ Eliminar diretório common/
4. ❌ Restaurar benchmark_inference.py completo do git
5. ❌ Validar zero imports de common/

## Validação Pós-Eliminação

```bash
# Executar testes de validação
python tests/test_common_elimination.py

# Verificar imports
python scripts/validate_common_elimination.py

# Rodar testes de plugins
python -m pytest plugins/ -v

# Rodar testes de modelos
python -m pytest models/ -v
```

## Notas

- O diretório `plugins/common/` NÃO deve ser eliminado (é diferente de `inference_pio/common/`)
- O arquivo `prompt_utils.py` foi copiado para `models/qwen3_0_6b/utils/`
- O import em `benchmark_inference.py` já foi atualizado

---
Data: 2026-03-14
Status: Aguardando execução manual
