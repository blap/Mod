# Fase 5: Migrar Modelos para Autocontidos

## Visão Geral

Mover código específico dos modelos para dentro dos diretórios dos modelos, eliminando imports de `plugins/common/`.

**Data:** 2026-03-24  
**Status:** Em Progresso  
**Prioridade:** Alta

## Objetivo Principal

Eliminar dependências de `plugins/common/` nos modelos, tornando-os completamente autocontidos.

## Princípios de Migração

### 1. Código Específico do Modelo → models/<model_name>/
- **Qwen3-VL-2B específico:**
  - `kv_cache_manager` → `models/qwen3_vl_2b/managers/`
  - `speculative_decode` → `models/qwen3_vl_2b/utils/`
  - `token_cache` → `models/qwen3_vl_2b/managers/`
  - `tokenizer wrappers` → `models/qwen3_vl_2b/utils/`
  - `vision_patch_merge` → `models/qwen3_vl_2b/layers/`
  - `mrope` → `models/qwen3_vl_2b/layers/`
  - `gqa` → `models/qwen3_vl_2b/layers/attention.py`
  - `sampling_ops` → `models/qwen3_vl_2b/utils/`

- **Qwen3-0.6B específico:**
  - Mesma estrutura
  - Código específico do modelo dentro do modelo

### 2. Código Genérico (Core) → core/
Apenas código **true genérico** vai para `core/`:
- `memory_guardian` → `core/memory/`
- `hardware_config` → `core/config/`
- `sampling_ops` → `core/ops/` (se realmente genérico)

### 3. Estrutura Final

#### Qwen3-VL-2B
```
models/qwen3_vl_2b/
├── __init__.py
├── architecture.py
├── config.py
├── model.py
├── plugin.py
├── layers/
│   ├── __init__.py
│   ├── mlp.py
│   ├── attention.py       # Inclui GQA
│   ├── norm.py
│   └── mrope.py           # MRoPE específico Qwen3-VL
├── managers/
│   ├── __init__.py
│   ├── kv_cache.py        # KV Cache Manager
│   ├── token_cache.py     # Token Cache
│   └── memory.py          # Memory Manager
├── utils/
│   ├── __init__.py
│   ├── tokenizer.py       # Tokenizer wrappers
│   ├── sampling.py        # Sampling operations
│   └── speculative_decode.py
├── vision/
│   ├── __init__.py
│   ├── patch_merge.py     # Vision patch merging
│   └── encoder.py         # Vision encoder
└── tests/
    ├── __init__.py
    ├── test_architecture.py
    ├── test_layers.py
    ├── test_managers.py
    └── test_model.py
```

#### Qwen3-0.6B
```
models/qwen3_0_6b/
├── __init__.py
├── architecture.py
├── config.py
├── model.py
├── plugin.py
├── layers/
│   ├── __init__.py
│   ├── mlp.py
│   ├── attention.py
│   └── norm.py
├── managers/
│   ├── __init__.py
│   ├── kv_cache.py
│   └── memory.py
├── utils/
│   ├── __init__.py
│   ├── tokenizer.py
│   └── sampling.py
└── tests/
    ├── __init__.py
    ├── test_architecture.py
    ├── test_layers.py
    └── test_model.py
```

#### Core (Genérico)
```
core/
├── __init__.py
├── config/
│   ├── __init__.py
│   ├── hardware.py        # Hardware config genérico
│   └── model_config.py
├── memory/
│   ├── __init__.py
│   └── guardian.py        # Memory guardian genérico
├── ops/
│   ├── __init__.py
│   ├── sampling.py        # Sampling ops genérico
│   └── tensor_ops.py
└── engine/
    ├── __init__.py
    └── backend.py         # Já existe
```

## Plano de Migração

### Fase 5.1: Analisar Imports Atuais ✅
- [x] Identificar imports de `plugins/common/` em `models/qwen3_vl_2b/`
- [x] Identificar imports de `plugins/common/` em `models/qwen3_0_6b/`
- [x] Classificar código como específico ou genérico

**Resultado da Análise:**

#### Imports Qwen3-VL-2B:
| Import | Localização | Tipo | Destino |
|--------|-------------|------|---------|
| `kv_cache_manager_wrapper` | `generator.py`, `kv_cache_manager.py` | Específico | `models/qwen3_vl_2b/managers/kv_cache.py` |
| `speculative_decode_wrapper` | `generator.py` | Específico | `models/qwen3_vl_2b/utils/speculative_decode.py` |
| `token_cache_wrapper` | `generator.py` | Específico | `models/qwen3_vl_2b/managers/token_cache.py` |
| `sampling_ops` | `sampling.py` | Genérico | `core/ops/sampling.py` |
| `gqa` | `architecture.py` | Específico | `models/qwen3_vl_2b/layers/attention.py` |
| `mrope` | `rotary_embeddings/interleaved_mrope.py` | Específico | `models/qwen3_vl_2b/layers/mrope.py` |
| `deepstack` | `architecture.py`, `merger.py` | Específico | `models/qwen3_vl_2b/layers/deepstack.py` |
| `small_matmul` | `architecture.py` | Específico | `models/qwen3_vl_2b/layers/linear.py` |
| `vision_patch_merge_wrapper` | `vision_encoder.py` | Específico | `models/qwen3_vl_2b/vision/patch_merge.py` |
| `hardware_config_wrapper` | `benchmarks/`, `scripts/` | Genérico | `core/config/hardware.py` |
| `memory_guardian_wrapper` | `benchmarks/`, `utils/memory_manager.py` | Genérico | `core/memory/guardian.py` |

#### Imports Qwen3-0.6B:
| Import | Localização | Tipo | Destino |
|--------|-------------|------|---------|
| (nenhum identificado) | - | - | - |

**Nota:** Qwen3-0.6B já parece estar mais autocontido.

### Fase 5.2: Criar Estrutura de Diretórios
- [ ] Criar `models/qwen3_vl_2b/layers/`
- [ ] Criar `models/qwen3_vl_2b/managers/`
- [ ] Criar `models/qwen3_vl_2b/utils/`
- [ ] Criar `models/qwen3_vl_2b/vision/`
- [ ] Criar `models/qwen3_0_6b/layers/` (se necessário)
- [ ] Criar `models/qwen3_0_6b/managers/` (se necessário)
- [ ] Criar `models/qwen3_0_6b/utils/` (se necessário)
- [ ] Criar `core/config/`
- [ ] Criar `core/memory/`
- [ ] Criar `core/ops/`

### Fase 5.3: Mover Código Específico Qwen3-VL-2B
- [ ] Mover `kv_cache_manager.py` → `models/qwen3_vl_2b/managers/kv_cache.py`
- [ ] Criar `models/qwen3_vl_2b/managers/token_cache.py`
- [ ] Criar `models/qwen3_vl_2b/layers/mrope.py`
- [ ] Criar `models/qwen3_vl_2b/layers/attention.py` (com GQA)
- [ ] Criar `models/qwen3_vl_2b/utils/sampling.py`
- [ ] Criar `models/qwen3_vl_2b/utils/speculative_decode.py`
- [ ] Criar `models/qwen3_vl_2b/vision/patch_merge.py`

### Fase 5.4: Mover Código Genérico para Core
- [ ] Mover `hardware_config_wrapper` → `core/config/hardware.py`
- [ ] Mover `memory_guardian_wrapper` → `core/memory/guardian.py`
- [ ] Mover `sampling_ops` → `core/ops/sampling.py`

### Fase 5.5: Atualizar Imports
- [ ] Atualizar imports em `models/qwen3_vl_2b/generator.py`
- [ ] Atualizar imports em `models/qwen3_vl_2b/architecture.py`
- [ ] Atualizar imports em `models/qwen3_vl_2b/model.py`
- [ ] Atualizar imports em `models/qwen3_vl_2b/sampling.py`
- [ ] Atualizar imports em `models/qwen3_vl_2b/rotary_embeddings/interleaved_mrope.py`
- [ ] Atualizar imports em `models/qwen3_vl_2b/multimodal_projector/merger.py`
- [ ] Atualizar imports em `models/qwen3_vl_2b/vision_encoder.py`

### Fase 5.6: Criar Testes Unitários
- [ ] Criar testes para `managers/kv_cache.py`
- [ ] Criar testes para `managers/token_cache.py`
- [ ] Criar testes para `layers/attention.py`
- [ ] Criar testes para `layers/mrope.py`
- [ ] Criar testes para `utils/sampling.py`
- [ ] Criar testes para `utils/speculative_decode.py`
- [ ] Criar testes para `vision/patch_merge.py`
- [ ] Cobertura mínima 80%

### Fase 5.7: Validação End-to-End
- [ ] Executar testes unitários (100% passing)
- [ ] Executar benchmarks de performance
- [ ] Validar geração de texto
- [ ] Comparar performance com baseline

## Critérios de Conclusão

- [ ] Zero imports de `plugins/common/` nos modelos
- [ ] Zero imports de bibliotecas externas (apenas stdlib)
- [ ] Modelos funcionam end-to-end
- [ ] 100% testes passando (unittest)
- [ ] Benchmarks validados (performance = baseline)
- [ ] Documentação completa

## Restrições

- **ZERO dependências externas**
- **Apenas stdlib Python**
- **unittest para testes**
- **Zero fallbacks**

## Riscos e Mitigações

| Risco | Impacto | Mitigação |
|-------|---------|-----------|
| Quebra de compatibilidade | Alto | Manter wrappers de compatibilidade temporários |
| Performance degradation | Médio | Validar benchmarks após cada migração |
| Código duplicado | Médio | Identificar claramente código genérico vs específico |
| Tests failing | Alto | Criar testes antes de migrar (TDD) |

## Timeline Estimada

| Fase | Duração | Dependências |
|------|---------|--------------|
| 5.1 Análise | 1 hora | - |
| 5.2 Estrutura | 30 min | 5.1 |
| 5.3 Migração Qwen3-VL | 4 horas | 5.2 |
| 5.4 Migração Core | 2 horas | 5.2 |
| 5.5 Atualizar Imports | 2 horas | 5.3, 5.4 |
| 5.6 Testes | 4 horas | 5.5 |
| 5.7 Validação | 2 horas | 5.6 |
| **Total** | **~15 horas** | - |

## Próximos Passos

1. ✅ Completar análise de imports
2. Criar estrutura de diretórios
3. Implementar migração Qwen3-VL-2B
4. Implementar migração Core
5. Atualizar todos os imports
6. Criar e executar testes
7. Validar performance

## Referências

- [Estrutura Atual Qwen3-VL-2B](./src/inference_pio/models/qwen3_vl_2b/)
- [Estrutura Atual Qwen3-0.6B](./src/inference_pio/models/qwen3_0_6b/)
- [Plugins Common](./src/inference_pio/plugins/common/)
