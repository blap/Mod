# Fase 5: Migração Modelos Autocontidos - Status Report

**Data:** 2026-03-24  
**Status:** Em Progresso  
**Progresso:** ~40%

## Resumo Executivo

Migração de código específico dos modelos Qwen3-VL-2B e Qwen3-0.6B para diretórios autocontidos, eliminando dependências de `plugins/common/`.

## Progresso Atual

### ✅ Completado

1. **Análise de Imports** (100%)
   - Mapeados todos os imports de `plugins/common/` nos modelos
   - Classificado código como específico vs genérico

2. **Estrutura de Diretórios** (100%)
   - Criados diretórios `core/config/`, `core/memory/`, `core/ops/`
   - Estrutura `models/qwen3_vl_2b/` já existe (layers/, managers/, utils/)

3. **Core Genérico** (100%)
   - ✅ `core/config/hardware.py` - HardwareConfig (wrapper de hardware_config.dll)
   - ✅ `core/memory/guardian.py` - MemoryGuardian (wrapper de memory_guardian.dll)
   - ✅ `core/ops/sampling.py` - SamplingOps (com fallback Python puro)

### 🔄 Em Progresso

4. **Migração Qwen3-VL-2B** (25%)
   - ✅ `managers/kv_cache.py` - Já existe no modelo
   - ✅ `managers/token_cache.py` - Já existe no modelo
   - 🔄 `layers/mrope.py` - Em migração (interleaved_mrope.py)
   - 🔄 `layers/attention.py` - GQA precisa ser migrado
   - 🔄 `utils/sampling.py` - Já existe, precisa atualizar imports
   - 🔄 `utils/speculative_decode.py` - Precisa criar
   - 🔄 `vision/patch_merge.py` - Precisa criar

5. **Migração Qwen3-0.6B** (0%)
   - ⏳ Aguardando análise detalhada

### ⏳ Pendente

6. **Atualizar Imports** (0%)
   - Atualizar todos os imports nos modelos
   - Substituir `from inference_pio.plugins.common` por imports locais

7. **Testes Unitários** (0%)
   - Criar testes para componentes migrados
   - Cobertura mínima 80%

8. **Validação End-to-End** (0%)
   - Executar benchmarks
   - Validar geração de texto

## Imports Identificados para Migração

### Qwen3-VL-2B → Plugins/Common

| Import | Arquivo | Tipo | Status | Destino |
|--------|---------|------|--------|---------|
| `kv_cache_manager_wrapper` | generator.py | Específico | ✅ Já autocontido | models/qwen3_vl_2b/managers/kv_cache.py |
| `speculative_decode_wrapper` | generator.py | Específico | 🔄 Pendente | models/qwen3_vl_2b/utils/speculative_decode.py |
| `token_cache_wrapper` | generator.py | Específico | ✅ Já autocontido | models/qwen3_vl_2b/managers/token_cache.py |
| `sampling_ops` | sampling.py | Genérico | 🔄 Em progresso | core/ops/sampling.py |
| `gqa` | architecture.py | Específico | ⏳ Pendente | models/qwen3_vl_2b/layers/attention.py |
| `mrope` | interleaved_mrope.py | Específico | 🔄 Em progresso | models/qwen3_vl_2b/layers/mrope.py |
| `deepstack` | architecture.py, merger.py | Específico | ⏳ Pendente | models/qwen3_vl_2b/layers/deepstack.py |
| `small_matmul` | architecture.py | Específico | ⏳ Pendente | models/qwen3_vl_2b/layers/linear.py |
| `vision_patch_merge_wrapper` | vision_encoder.py | Específico | ⏳ Pendente | models/qwen3_vl_2b/vision/patch_merge.py |
| `hardware_config_wrapper` | benchmarks/, scripts/ | Genérico | ✅ Migrado | core/config/hardware.py |
| `memory_guardian_wrapper` | benchmarks/, utils/ | Genérico | ✅ Migrado | core/memory/guardian.py |

## Próximos Passos Imediatos

1. **Completar migração MRoPE** (layers/mrope.py)
   - Mover código de `rotary_embeddings/interleaved_mrope.py`
   - Atualizar imports para usar core/ops/sampling.py
   - Manter compatibilidade com C++ mrope.dll

2. **Criar layers/attention.py com GQA**
   - Extrair código GQA de architecture.py
   - Criar wrapper para libgqa.dll
   - Implementar fallback Python

3. **Criar utils/speculative_decode.py**
   - Extrair código de generator.py
   - Criar wrapper para speculative_decode.dll
   - Implementar fallback Python

4. **Criar vision/patch_merge.py**
   - Extrair código de vision_patch_merge_wrapper.py
   - Criar wrapper para vision_patch_merge.dll

## Estrutura Final Prevista

```
models/qwen3_vl_2b/
├── layers/
│   ├── attention.py      # GQA, Flash Attention
│   ├── mlp.py            # SwiGLU MLP
│   ├── norm.py           # RMSNorm
│   └── mrope.py          # Interleaved MRoPE
├── managers/
│   ├── kv_cache.py       # KV Cache Manager
│   ├── token_cache.py    # Token Cache (LRU)
│   └── memory.py         # Memory Manager
├── utils/
│   ├── sampling.py       # Sampling operations
│   ├── speculative_decode.py
│   └── tokenizer.py      # Tokenizer wrappers
├── vision/
│   ├── patch_merge.py    # Vision patch merging
│   └── encoder.py        # Vision encoder
└── tests/
    ├── test_layers.py
    ├── test_managers.py
    └── test_utils.py

core/
├── config/
│   └── hardware.py       # Hardware config (genérico)
├── memory/
│   └── guardian.py       # Memory guardian (genérico)
└── ops/
    └── sampling.py       # Sampling ops (genérico)
```

## Métricas de Sucesso

- [ ] Zero imports de `plugins/common/` nos modelos
- [ ] Zero dependências externas (apenas stdlib)
- [ ] 100% testes unitários passando
- [ ] Cobertura de testes ≥ 80%
- [ ] Performance = baseline (benchmarks)
- [ ] Geração de texto end-to-end funcional

## Riscos e Mitigações

| Risco | Impacto | Mitigação |
|-------|---------|-----------|
| Quebra de compatibilidade | Alto | Manter wrappers de compatibilidade |
| Performance degradation | Médio | Validar benchmarks após cada migração |
| Código C++ não disponível | Médio | Implementar fallbacks Python robustos |
| Tests failing | Alto | Criar testes antes de migrar (TDD) |

## Timeline Atualizada

| Fase | Duração | Status |
|------|---------|--------|
| Análise | 1h | ✅ Completa |
| Estrutura | 30min | ✅ Completa |
| Core Genérico | 2h | ✅ Completa |
| Migração Qwen3-VL | 4h | 🔄 25% |
| Migração Qwen3-0.6B | 2h | ⏳ 0% |
| Atualizar Imports | 2h | ⏳ 0% |
| Testes | 4h | ⏳ 0% |
| Validação | 2h | ⏳ 0% |
| **Total** | **~15h** | **~40%** |

## Notas Técnicas

### DLLs Críticas

As seguintes DLLs são usadas pelos modelos e precisam de wrappers:

1. **libsampling_ops.dll** - Sampling operations (core/ops/sampling.py)
2. **libmrope.dll** - MRoPE embeddings (models/qwen3_vl_2b/layers/mrope.py)
3. **libgqa.dll** - Grouped Query Attention (models/qwen3_vl_2b/layers/attention.py)
4. **libswiglu_tensor_direct.dll** - SwiGLU MLP (models/qwen3_vl_2b/layers/mlp.py)
5. **libattention_tensor_direct.dll** - Attention (models/qwen3_vl_2b/layers/attention.py)
6. **vision_patch_merge.dll** - Vision merging (models/qwen3_vl_2b/vision/patch_merge.py)
7. **speculative_decode.dll** - Speculative decoding (models/qwen3_vl_2b/utils/speculative_decode.py)

### Estratégia de Fallback

Todos os wrappers C++ devem ter fallback Python puro:

```python
try:
    from .cpp_backend import function_x
    HAS_CPP = True
except ImportError:
    HAS_CPP = False
    def function_x(*args, **kwargs):
        # Fallback Python implementation
        pass
```

## Referências

- [Plano Completo](./FASE5_MIGRACAO_MODELOS_AUTOCONTIDOS.md)
- [Estrutura Qwen3-VL-2B](./src/inference_pio/models/qwen3_vl_2b/)
- [Plugins Common](./src/inference_pio/plugins/common/)

---

**Última Atualização:** 2026-03-24 15:30
