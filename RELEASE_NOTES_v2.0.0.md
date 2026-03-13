# Release Notes - Inference-PIO v2.0.0

**Data:** 2026-03-13  
**Tipo:** Major Release (breaking changes)

## O Que Há de Novo

### Nova API: Inferencer

A v2.0 introduz `Inferencer` como API unificada de inferência:

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path="path/to/model")
output = inferencer.generate("prompt", max_new_tokens=50)
```

### Componentes Modulares

- **HardwareDetector:** Detecção automática de GPU/CPU
- **DLLManager:** Gerenciamento de DLLs C++
- **MemoryManager:** Monitoramento de memória
- **GPUBackend:** Execução em GPU CUDA

### Performance

- **First Token Latency:** ~28s (CPU, 28 camadas)
- **Decoding:** ~1-2 TPS (CPU)
- **Memory:** zero-copy mmap (4.25GB modelo)

## Breaking Changes

### APIs Deprecated

- `Qwen3VLGenerator` → Usar `Inferencer`
- `Qwen3VLInferencePipeline` → Usar `Inferencer`

Estas APIs funcionarão até v3.0.

### Migração

```python
# Antes
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
generator = Qwen3VLGenerator(model_path="...")
output = generator.generate("prompt")

# Depois
from inference_pio.models.qwen3_vl_2b import Inferencer
inferencer = Inferencer(model_path="...")
output = inferencer.generate("prompt")
```

## DLLs Compiladas

11 DLLs C++ compiladas e validadas:

| DLL | Status | Função |
|-----|--------|--------|
| `lazy_model_loader.dll` | ✅ | Carregamento sob demanda do modelo |
| `tensor_ops.dll` | ✅ | Operações de tensor genéricas |
| `tensor_common.dll` | ✅ | Utilitários comuns de tensor |
| `sampling_ops.dll` | ✅ | Operações de amostragem |
| `tokenizer.dll` | ✅ | Tokenizer C++ |
| `libswiglu_tensor_direct.dll` | ✅ | SwiGLU activation |
| `attention_tensor_direct.dll` | ✅ | Attention mechanism |
| `libkv_cache_manager.dll` | ✅ | Gerenciamento KV cache |
| `libtoken_cache.dll` | ✅ | Cache de tokens |
| `libspeculative_decode.dll` | ✅ | Decodificação especulativa |
| `memory_guardian.dll` | ⚠️ | Proteção de memória (desabilitado) |

**Nota:** `memory_guardian.dll` está temporariamente desabilitado devido a heap corruption. Investigação em andamento.

## Validação

- ✅ 28/28 camadas testadas
- ✅ Forward pass completo
- ✅ LM Head funcional
- ✅ Cleanup correto
- ✅ Zero memory leaks
- ✅ 120+ testes de integração
- ✅ 150+ testes unitários

## Instalação

### Do Source

```bash
pip install -e .
```

### Build Wheel

```bash
# Limpar builds antigos
rm -rf build/ dist/ *.egg-info

# Build wheel
python setup.py bdist_wheel

# Instalar wheel
pip install dist/inference_pio-2.0.0-py3-none-any.whl
```

### Build Source Distribution

```bash
python setup.py sdist
```

### Verificar Package

```bash
twine check dist/*
```

### Upload para PyPI (Opcional)

```bash
twine upload dist/*
```

## Known Issues

| Issue | Status | Workaround |
|-------|--------|------------|
| `memory_guardian.dll` heap corruption | 🔍 Investigando | Desabilitado temporariamente |
| GPU CUDA requer SDK instalado | 📝 Documentado | Instalar CUDA Toolkit 11+ |
| First token latency alta em CPU (~28s) | ⚡ Conhecido | Usar GPU para melhor performance |

## Requisitos de Sistema

### Mínimos

- **Python:** 3.8+
- **RAM:** 8 GB
- **Armazenamento:** 10 GB livres

### Recomendados

- **Python:** 3.11+
- **RAM:** 16 GB
- **GPU:** NVIDIA com 6GB+ VRAM (CUDA 11+)
- **Armazenamento:** SSD com 10 GB livres

## Compatibilidade

| Sistema Operacional | Suporte | Notas |
|---------------------|---------|-------|
| Windows 10/11 | ✅ Nativo | DLLs pré-compiladas |
| Linux (Ubuntu 20.04+) | ✅ Nativo | Requer recompilação |
| macOS (Intel/Apple Silicon) | ⚠️ Parcial | Requer recompilação |

## Próximos Passos (v3.0)

- [ ] Remover APIs deprecated (`Qwen3VLGenerator`, `Qwen3VLInferencePipeline`)
- [ ] Reabilitar `memory_guardian.dll`
- [ ] Otimizar performance GPU
- [ ] Adicionar suporte a modelos adicionais
- [ ] Implementar quantização INT8/INT4
- [ ] Adicionar suporte a LoRA adapters

## Contributors

- **Tech Lead** - Arquitetura e design do sistema
- **Performance Engineer** - Otimizações de performance
- **DevOps Engineer** - CI/CD e release management
- **Code Expert** - Refatoração e qualidade de código
- **Technical Writer** - Documentação e guides
- **Tester** - Testes unitários e de integração
- **Debugger** - Root cause analysis e fixes

## Links

- [GitHub Release](https://github.com/inference-pio/inference-pio/releases/tag/v2.0.0)
- [Migration Guide](docs/MIGRATION_GUIDE_V2.md)
- [API Reference](docs/API_REFERENCE_CURRENT.md)
- [CHANGELOG](CHANGELOG.md)

---

## Histórico de Versões

| Versão | Data | Tipo | Descrição |
|--------|------|------|-----------|
| 2.0.0 | 2026-03-13 | Major | Nova API Inferencer unificada |
| 1.0.0 | 2026-03-09 | Major | Lançamento inicial |

---

**Última atualização:** 2026-03-13  
**Versão:** 2.0.0  
**Status:** ✅ Stable Release
