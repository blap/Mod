# Árvore de Arquivos Pós-Refatoração

## Estrutura Final (Após Fase 4)

```
src/inference_pio/models/qwen3_vl_2b/
├── __init__.py                        # Atualizado: exporta Inferencer
├── inferencer.py                      # NOVO: API PRINCIPAL (Fase 2.2)
├── qwen3vl_generator.py               # Wrapper (deprecated v2.0, Fase 2.3)
├── inference_pipeline.py              # Wrapper (deprecated, remover v2.0, Fase 4)
├── generator.py                       # Interno (não muda)
├── model.py                           # Interno (não muda)
├── model_lazy.py                      # Interno (não muda)
├── config.py                          # Interno (não muda)
├── tokenizer.py                       # Interno (não muda)
├── constants.py                       # Interno (não muda)
├── architecture.py                    # Interno (não muda)
├── model_components.py                # Interno (não muda)
├── model_generation.py                # Interno (não muda)
├── model_loading.py                   # Interno (não muda)
├── vision_encoder.py                  # Interno (não muda)
├── rope_cache.py                      # Interno (não muda)
├── kv_cache_manager.py                # Interno (não muda)
├── sampling.py                        # Interno (não muda)
├── token_cache.py                     # Interno (não muda)
├── draft_model.py                     # Interno (não muda)
├── advanced_draft_model.py            # Interno (não muda)
├── cached_generator.py                # Interno (não muda)
├── memory_guard.py                    # Interno (não muda)
├── early_exit.py                      # Interno (não muda)
├── fused_ops.py                       # Interno (não muda)
├── backend_cuda_optimized.py          # Interno (não muda)
├── qwen3vl_gpu_forward.py             # Interno (não muda)
├── gpu_detector.py                    # Interno (não muda)
├── gpu_inference_integration.py       # Interno (não muda)
├── adaptive_model.py                  # Interno (não muda)
├── pipeline_parallel.py               # Interno (não muda)
├── _internal.py                       # Interno (não muda)
│
├── utils/                             # NOVO: Componentes extraídos (Fase 2.1)
│   ├── __init__.py                    # Exporta componentes
│   ├── hardware_detector.py           # NOVO (Fase 2.1.1)
│   ├── dll_manager.py                 # NOVO (Fase 2.1.2)
│   ├── memory_manager.py              # NOVO (Fase 2.1.3)
│   ├── gpu_backend.py                 # NOVO (Fase 2.1.4)
│   ├── mixins.py                      # Existente
│   ├── README_HARDWARE_DETECTOR.md    # NOVO
│   ├── README_DLL_MANAGER.md          # NOVO
│   ├── README_MEMORY_MANAGER.md       # NOVO
│   └── README_GPU_BACKEND.md          # NOVO
│
├── multimodal_projector/              # Não muda
│   ├── __init__.py
│   └── merger.py
│
├── processing/                        # Não muda
│   ├── __init__.py
│   └── ...
│
├── rotary_embeddings/                 # Não muda
│   ├── __init__.py
│   └── ...
│
└── tests/
    ├── __init__.py
    ├── conftest.py
    │
    ├── integration/                   # Testes de integração
    │   ├── __init__.py
    │   ├── README.md                  # NOVO
    │   ├── test_qwen3vl_generator_integration.py  # Existente (Fase 1)
    │   ├── test_inference_pipeline_integration.py # Existente (Fase 1)
    │   ├── test_continuous_batching.py            # Existente (Fase 1)
    │   ├── test_hardware_detection.py             # Existente (Fase 1)
    │   ├── test_inferencer.py                     # NOVO (Fase 2.2)
    │   └── TEST_COVERAGE_REPORT.md                # NOVO
    │
    ├── unit/                          # Testes unitários
    │   ├── __init__.py
    │   ├── test_hardware_detector.py  # NOVO (Fase 2.1.1)
    │   ├── test_dll_manager.py        # NOVO (Fase 2.1.2)
    │   ├── test_memory_manager.py     # NOVO (Fase 2.1.3)
    │   ├── test_gpu_backend.py        # NOVO (Fase 2.1.4)
    │   ├── test_inferencer.py         # NOVO (Fase 2.2)
    │   └── test_*.py                  # Outros testes unitários
    │
    └── performance/                   # Benchmarks
        ├── __init__.py
        └── ...
```

## Raiz do Projeto

```
Mod/
├── docs/                              # Documentação
│   ├── API_REFERENCE_CURRENT.md       # NOVO (Fase 1.2)
│   ├── API_EXAMPLES.md                # NOVO (Fase 1.2)
│   ├── DEPRECATED_APIS.md             # NOVO (Fase 1.2)
│   ├── PUBLIC_VS_INTERNAL.md          # NOVO (Fase 1.2)
│   ├── REFACTORING_MIGRATION_PLAN.md  # NOVO (Fase 1.3)
│   ├── REFACTORING_FILE_TREE.md       # NOVO (Fase 1.3 - Anexo A)
│   ├── REFACTORING_CHECKLISTS.md      # NOVO (Fase 1.3 - Anexo B)
│   ├── REFACTORING_RISK_LOG.md        # NOVO (Fase 1.3 - Anexo C)
│   ├── INFERENCE_API_GUIDE.md         # NOVO (Fase 3.1)
│   └── MIGRATION_GUIDE.md             # NOVO (Fase 3.1)
│
├── examples/                          # Exemplos de uso
│   ├── qwen3vl_generator_example.py   # Existente → migrar para Inferencer (Fase 3.2)
│   ├── batch_generation_example.py    # Existente → migrar para Inferencer (Fase 3.2)
│   ├── speculative_decoding_example.py# Existente → migrar para Inferencer (Fase 3.2)
│   └── legacy/                        # NOVO (Fase 3.2)
│       └── ...                        # Versões antigas dos exemplos
│
├── src/inference_pio/models/qwen3_vl_2b/  # Código principal (ver acima)
│
├── IMPLEMENTACAO_HARDWARE_DETECTOR.md # NOVO (Fase 2.1.1)
├── DLL_MANAGER_IMPLEMENTACAO.md       # NOVO (Fase 2.1.2)
├── MEMORY_MANAGER_IMPLEMENTACAO.md    # NOVO (Fase 2.1.3)
├── GPU_BACKEND_IMPLEMENTACAO.md       # NOVO (Fase 2.1.4)
├── INFERENCENCER_IMPLEMENTACAO.md     # NOVO (Fase 2.2)
│
├── README.md                          # Atualizar (Fase 3.1)
├── CHANGELOG.md                       # Atualizar (Fase 3.3, 4.4)
└── ...
```

---

## Arquivos Novos por Fase

### Fase 1: Preparação

| Arquivo | Tamanho Estimado | Status |
|---------|------------------|--------|
| `tests/integration/test_*.py` (4 arquivos) | ~2000 linhas | ✅ Concluído |
| `docs/API_REFERENCE_CURRENT.md` | ~1000 linhas | ✅ Concluído |
| `docs/API_EXAMPLES.md` | ~650 linhas | ✅ Concluído |
| `docs/DEPRECATED_APIS.md` | ~500 linhas | ✅ Concluído |
| `docs/PUBLIC_VS_INTERNAL.md` | ~500 linhas | ✅ Concluído |
| `docs/REFACTORING_MIGRATION_PLAN.md` | ~800 linhas | ✅ Concluído |
| `docs/REFACTORING_FILE_TREE.md` (este arquivo) | ~400 linhas | ✅ Concluído |
| `docs/REFACTORING_CHECKLISTS.md` | ~300 linhas | ⏳ Pendente |
| `docs/REFACTORING_RISK_LOG.md` | ~300 linhas | ⏳ Pendente |

### Fase 2: Refatoração

| Arquivo | Tamanho Estimado | Status |
|---------|------------------|--------|
| `utils/hardware_detector.py` | ~330 linhas | ✅ Concluído |
| `utils/dll_manager.py` | ~450 linhas | ✅ Concluído |
| `utils/memory_manager.py` | ~300 linhas | ✅ Concluído |
| `utils/gpu_backend.py` | ~700 linhas | ✅ Concluído |
| `inferencer.py` | ~1150 linhas | ✅ Concluído |
| `tests/unit/test_hardware_detector.py` | ~500 linhas | ✅ Concluído |
| `tests/unit/test_dll_manager.py` | ~570 linhas | ✅ Concluído |
| `tests/unit/test_memory_manager.py` | ~400 linhas | ✅ Concluído |
| `tests/unit/test_gpu_backend.py` | ~780 linhas | ✅ Concluído |
| `tests/unit/test_inferencer.py` | ~600 linhas | ✅ Concluído |
| `tests/integration/test_inferencer.py` | ~450 linhas | ✅ Concluído |

### Fase 3: Migração

| Arquivo | Tamanho Estimado | Status |
|---------|------------------|--------|
| `docs/INFERENCE_API_GUIDE.md` | ~500 linhas | ⏳ Pendente |
| `docs/MIGRATION_GUIDE.md` | ~300 linhas | ⏳ Pendente |
| `examples/legacy/` (mover exemplos) | ~200 linhas | ⏳ Pendente |
| `README.md` (atualizar) | ~50 linhas | ⏳ Pendente |

### Fase 4: Limpeza

| Arquivo | Ação | Status |
|---------|------|--------|
| `inference_pipeline.py` | Remover | ⏳ Pendente |
| `qwen3vl_generator.py` | Remover | ⏳ Pendente |
| `examples/legacy/` | Manter | ⏳ Pendente |
| Componentes não usados | Identificar e remover | ⏳ Pendente |

---

## Resumo de Mudanças

### Linhas de Código

| Componente | Antes | Depois | Redução |
|------------|-------|--------|---------|
| `qwen3vl_generator.py` | ~3000 | ~200 (wrapper) | -93% |
| `inference_pipeline.py` | ~340 | ~100 (wrapper) | -70% |
| **Novos componentes** | 0 | ~1780 | +1780 |
| **Nova API (Inferencer)** | 0 | ~1150 | +1150 |
| **Total** | ~5000 | ~2500 | **-50%** |

### Contagem de Classes

| Tipo | Antes | Depois | Mudança |
|------|-------|--------|---------|
| APIs Públicas | 3 (Qwen3VLGenerator, Qwen3VLInferencePipeline, ContinuousBatchGenerator) | 1 (Inferencer) | -67% |
| Componentes Internos | 0 | 4 (HardwareDetector, DLLManager, MemoryManager, GPUBackend) | +4 |
| Classes de Dados | 3 | 5 (+InferencerConfig, MemoryStatus) | +2 |

### Contagem de Testes

| Tipo | Antes | Depois | Mudança |
|------|-------|--------|---------|
| Testes de Integração | 0 | 120+ | +120 |
| Testes Unitários (novos componentes) | 0 | 150+ | +150 |
| **Total** | ~50 | ~320 | **+540%** |

---

## Dependências entre Módulos

```
inferencer.py
├── utils/hardware_detector.py
├── utils/dll_manager.py
├── utils/memory_manager.py
├── utils/gpu_backend.py
├── model.py (interno)
├── tokenizer.py (interno)
├── generator.py (interno, ContinuousBatchGenerator)
└── plugins/common/*.py (wrappers de DLLs)

qwen3vl_generator.py (wrapper)
└── inferencer.py

inference_pipeline.py (wrapper)
└── inferencer.py
```

---

## Próximos Passos

1. **Fase 2.3:** Criar wrappers `Qwen3VLGenerator` e `Qwen3VLInferencePipeline`
2. **Fase 3:** Atualizar documentação e exemplos
3. **Fase 4:** Remover código deprecated

---

**Documento Criado:** 2026-03-12  
**Última Atualização:** 2026-03-12  
**Versão:** 1.0.0
