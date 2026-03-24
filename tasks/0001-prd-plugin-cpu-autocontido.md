# Product Requirements Document - Plugin CPU Autocontido

## 1. Visão Geral

Criar um plugin CPU completamente autocontido que não depende de nenhum código externo além das interfaces base do sistema.

### Objetivo
Implementar plugin CPU seguindo TDD rigoroso com zero dependências de:
- `common/`
- `plugins/cuda/` ou `plugins/opencl/`
- `models/`

### Dependências Permitidas
- `core/engine/backend.py` (Tensor, Module)
- `plugins/base/interface.py` (IPlugin)

## 2. Requisitos Funcionais

### RF01 - Detecção de Hardware
- Detectar otimizações disponíveis (AVX2, AVX512, OpenMP)
- Retornar informações corretas sobre CPU
- Suportar fallback para implementação Python pura

### RF02 - Camadas Neural
- `create_mlp_layer()` - Criar camada MLP funcional
- `create_attention_layer()` - Criar camada de atenção funcional
- `create_norm_layer()` - Criar camada de normalização (RMSNorm)

### RF03 - Kernels C++
- `swiglu_forward` - Ativação SiLU/GLU vetorizada
- `rms_norm_forward` - Normalização RMS vetorizada
- `attention_forward` - Mecanismo de atenção vetorizado

### RF04 - Gerenciamento de Recursos
- `initialize()` - Inicializar plugin e alocar recursos
- `cleanup()` - Liberar recursos e fazer limpeza

## 3. Requisitos Não-Funcionais

### RNF01 - TDD
- 100% dos testes devem passar antes de considerar completo
- Cobertura mínima de 80%
- Testes devem ser executados primeiro, falhar, depois passar

### RNF02 - Autocontido
- Plugin pode ser copiado para outro projeto sem dependências
- Zero imports de `common/`, `models/`, ou outros plugins
- Todas as dependências internas devem ser movidas para `plugins/cpu/`

### RNF03 - Performance
- Benchmarks devem mostrar performance equivalente ou melhor que implementação anterior
- Kernels C++ devem compilar e carregar corretamente

## 4. Estrutura de Arquivos

```
plugins/cpu/
├── __init__.py
├── plugin.py          ← CPUPlugin implementando IPlugin
├── layers/
│   ├── __init__.py
│   ├── mlp.py         ← CPUMlpLayer
│   ├── attention.py   ← CPUAttentionLayer
│   └── norm.py        ← CPURMSNorm
├── kernels/
│   ├── __init__.py
│   ├── swiglu.cpp     ← Código C++
│   ├── rms_norm.cpp
│   └── attention.cpp
├── utils/
│   ├── __init__.py
│   └── cpu_features.py ← Detecção de features CPU
└── tests/
    ├── __init__.py
    ├── test_cpu_plugin.py
    └── test_cpu_kernels.py
```

## 5. Critérios de Aceite

- [ ] ✅ Todos testes passam (`python -m pytest plugins/cpu/tests/ -v`)
- [ ] ✅ Cobertura > 80%
- [ ] ✅ Zero imports de `common/`, `models/`, ou outros plugins
- [ ] ✅ Plugin é autocontido (pode ser copiado para outro projeto)
- [ ] ✅ DLLs C++ compilam e carregam corretamente
- [ ] ✅ Benchmarks mostram performance equivalente ou melhor

## 6. Código a Ser Movido de `common/`

### De `common/layers/`
- `rotary_embeddings.py` → `plugins/cpu/layers/rotary_embeddings.py`

### De `common/optimization/`
- Kernels de quantização → `plugins/cpu/kernels/`

### De `common/hardware/`
- `hardware_analyzer.py` → `plugins/cpu/utils/cpu_features.py`

## 7. Riscos e Mitigações

| Risco | Mitigação |
|-------|-----------|
| Imports acidentais de `common/` | Revisão de código rigorosa, testes de import |
| Kernels C++ não compilam | Manter fallback Python funcional |
| Performance inferior | Benchmarking contínuo durante implementação |

## 8. Timeline

1. **Fase 1**: Criar estrutura de testes (TDD - testes falham)
2. **Fase 2**: Implementar plugin para fazer testes passarem
3. **Fase 3**: Mover código de `common/` para `plugins/cpu/`
4. **Fase 4**: Validar autocontenção e performance
5. **Fase 5**: Commit final e documentação
