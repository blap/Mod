# Plano de Migração: Plugin CPU Autocontido - Fase 2

## Status Atual

### ✅ O que já está autocontido:
- `plugin.py` - Já não importa de `plugins/common/`
- `layers/` - Estrutura existe mas precisa implementar
- `kernels/` - Kernels Python existem (swiglu.py, attention.py, rms_norm.py)
- `utils/cpu_features.py` - Implementado
- `utils/lib_loader.py` - Implementado
- `tests/test_cpu_plugin.py` - TDD tests existem
- `tests/test_cpu_kernels.py` - TDD tests existem

### ❌ O que precisa ser migrado:
1. **`cpp_loader_wrappers.py`** - Importa de `plugins/common/cpp_loader_wrappers.py`
2. **`cpp_tensor_ops_wrapper.py`** - Busca DLL em `plugins/common/`
3. **Camadas em `plugin.py`** - CPUMlpLayer, CPUAttentionLayer, CPURMSNorm estão no plugin.py em vez de layers/
4. **Estrutura de testes** - Faltam testes específicos (test_mlp.py, test_attention.py, test_norm.py)

## Estrutura Alvo

```
plugins/cpu/
├── __init__.py
├── plugin.py (apenas CPUPlugin class)
├── interfaces/ (importar de plugins/interfaces)
├── kernels/
│   ├── cpp_src/ (código C++ existente)
│   ├── __init__.py
│   ├── swiglu.py ✅ (já existe)
│   ├── attention.py ✅ (já existe)
│   └── rms_norm.py ✅ (já existe)
├── layers/
│   ├── __init__.py ✅ (já existe)
│   ├── mlp.py (mover de plugin.py)
│   ├── attention.py (mover de plugin.py)
│   └── norm.py (mover de plugin.py)
├── utils/
│   ├── __init__.py ✅ (já existe)
│   ├── cpu_features.py ✅ (já existe)
│   ├── lib_loader.py ✅ (já existe)
│   ├── cpp_loader_wrappers.py (CRIAR - migrar de common)
│   └── cpp_ops.py (renomear cpp_tensor_ops_wrapper.py)
└── tests/
    ├── __init__.py ✅ (já existe)
    ├── test_plugin.py ✅ (já existe)
    ├── test_cpu_kernels.py ✅ (já existe)
    ├── test_mlp.py (CRIAR)
    ├── test_attention.py (CRIAR)
    └── test_norm.py (CRIAR)
```

## Tarefas de Migração

### Tarefa 1: Mover Camadas para `layers/`
**Arquivos:**
- Mover `CPUMlpLayer` de `plugin.py` para `layers/mlp.py`
- Mover `CPUAttentionLayer` de `plugin.py` para `layers/attention.py`
- Mover `CPURMSNorm` de `plugin.py` para `layers/norm.py`

**Ações:**
1. Criar `layers/mlp.py` com `CPUMlpLayer`
2. Criar `layers/attention.py` com `CPUAttentionLayer`
3. Criar `layers/norm.py` com `CPURMSNorm`
4. Atualizar `layers/__init__.py` para exportar classes
5. Atualizar `plugin.py` para importar camadas de `layers/`

**Critérios de conclusão:**
- [ ] Zero definições de classe em `plugin.py` (exceto `CPUPlugin`)
- [ ] Imports em `plugin.py` usam `from .layers import ...`
- [ ] Todos testes passam

### Tarefa 2: Migrar `cpp_loader_wrappers.py`
**Arquivo:** `utils/cpp_loader_wrappers.py`

**Ações:**
1. Copiar `plugins/common/cpp_loader_wrappers.py` para `plugins/cpu/utils/cpp_loader_wrappers.py`
2. Remover dependências de `plugins/common/`
3. Ajustar paths de busca de DLL para `plugins/cpu/cpp_src/` e `plugins/cpu/native_src/`
4. Testar loading de DLLs

**Classes para migrar:**
- `CppSafetensorsReader`
- `CppParallelTensorLoader`
- `CppLazyTensorLoader`
- `CppTensorPreprocessor`
- `TensorResult`, `LoaderStats` (dataclasses)
- `CppLibraries`

**Critérios de conclusão:**
- [ ] Zero imports de `plugins/common/`
- [ ] DLLs carregam de `plugins/cpu/`
- [ ] Tests de loading passam

### Tarefa 3: Atualizar `cpp_tensor_ops_wrapper.py` → `utils/cpp_ops.py`
**Arquivo:** `utils/cpp_ops.py`

**Ações:**
1. Renomear `cpp_tensor_ops_wrapper.py` para `cpp_ops.py`
2. Atualizar paths de busca de DLL:
   - Prioridade 1: `plugins/cpu/cpp_src/cpp_tensor_ops_c.dll`
   - Prioridade 2: `plugins/cpu/native_src/cpp_tensor_ops_c.dll`
   - Fallback: `plugins/common/` (apenas durante transição)
3. Remover fallback `plugins/common/` após migração

**Critérios de conclusão:**
- [ ] DLL carregada de `plugins/cpu/`
- [ ] Zero referência a `plugins/common/` no código
- [ ] Tests de tensor ops passam

### Tarefa 4: Criar Testes Específicos por Camada
**Arquivos novos:**
- `tests/test_mlp.py`
- `tests/test_attention.py`
- `tests/test_norm.py`

**Conteúdo:**
Extrair testes relevantes de `test_cpu_plugin.py`:
- `test_mlp_layer_forward_pass` → `test_mlp.py`
- `test_mlp_layer_with_gelu` → `test_mlp.py`
- `test_mlp_layer_with_swiglu` → `test_mlp.py`
- `test_attention_layer_forward_pass` → `test_attention.py`
- `test_norm_layer_forward_pass` → `test_norm.py`

**Critérios de conclusão:**
- [ ] 3 arquivos de teste criados
- [ ] Cobertura mínima 80% por arquivo
- [ ] Todos testes passam

### Tarefa 5: Atualizar `plugin.py`
**Ações:**
1. Remover definições de `CPUMlpLayer`, `CPUAttentionLayer`, `CPURMSNorm`
2. Adicionar imports:
   ```python
   from .layers.mlp import CPUMlpLayer
   from .layers.attention import CPUAttentionLayer
   from .layers.norm import CPURMSNorm
   ```
3. Manter apenas `CPUPlugin` class e factory function
4. Validar zero imports de `plugins/common/`

**Critérios de conclusão:**
- [ ] `plugin.py` tem apenas `CPUPlugin` + factory
- [ ] Camadas importadas de `.layers`
- [ ] Zero imports de `plugins/common/`

### Tarefa 6: Validação Final
**Checklist:**
- [ ] `grep -r "from plugins.common" plugins/cpu/` → zero resultados
- [ ] `grep -r "from inference_pio.plugins.common" plugins/cpu/` → zero resultados
- [ ] `python -m pytest plugins/cpu/tests/ -v` → 100% passing
- [ ] `python -m unittest discover -s plugins/cpu/tests/ -v` → 100% passing
- [ ] DLLs carregam com sucesso
- [ ] Output validado = original

### Tarefa 7: Documentação
**Arquivo:** `plugins/cpu/README.md`

**Conteúdo:**
- Estrutura do plugin
- Como usar
- API reference
- Exemplos de código
- Troubleshooting

**Critérios de conclusão:**
- [ ] README.md criado
- [ ] Exemplos de uso documentados
- [ ] API reference completa

## Cronograma Estimado

| Tarefa | Complexidade | Tempo Estimado |
|--------|--------------|----------------|
| 1. Mover camadas | Baixa | 30 min |
| 2. Migrar cpp_loader_wrappers | Média | 1 hora |
| 3. Atualizar cpp_ops | Baixa | 30 min |
| 4. Criar testes específicos | Média | 1 hora |
| 5. Atualizar plugin.py | Baixa | 15 min |
| 6. Validação | Baixa | 30 min |
| 7. Documentação | Baixa | 30 min |
| **Total** | | **~4 horas** |

## Riscos e Mitigações

| Risco | Impacto | Mitigação |
|-------|---------|-----------|
| DLLs não carregam | Alto | Manter fallback Python, testar em cada etapa |
| Tests falham | Médio | Manter testes originais, adicionar gradualmente |
| Imports quebrados | Baixo | Validar imports após cada mudança |
| Performance degradada | Médio | Benchmark antes/depois |

## Validação de Autocontido

Após migração, validar:

```bash
# Zero imports de common
grep -r "from.*common" plugins/cpu/ --include="*.py" | grep -v "__pycache__"

# Zero imports de cuda/opencl
grep -r "from.*cuda\|from.*opencl" plugins/cpu/ --include="*.py" | grep -v "__pycache__"

# Zero imports de models
grep -r "from.*models" plugins/cpu/ --include="*.py" | grep -v "__pycache__"

# Apenas imports permitidos
# - core/engine/backend.py (Tensor, Module)
# - plugins/base/interface.py (IPlugin)
# - stdlib Python
```

## Critérios de Aceite - Fase 2 Completa

- [ ] ✅ Zero imports de `plugins/common/` no plugin CPU
- [ ] ✅ Zero imports de bibliotecas externas
- [ ] ✅ 100% testes passando (unittest/pytest)
- [ ] ✅ DLLs carregam com sucesso
- [ ] ✅ Output validado = original
- [ ] ✅ Documentação completa (README.md)
- [ ] ✅ Estrutura de diretórios conforme especificação
- [ ] ✅ Cobertura de testes mínima 80%

---

**Próxima Fase:** Fase 3 - Otimizações C++ e Benchmarks

**Status:** Pronto para iniciar
**Data:** 2026-03-24
