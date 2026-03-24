# Product Requirements Document - Plugin CUDA Autocontido

## 1. Visão Geral

Criar um plugin CUDA completamente autocontido que não depende de nenhum código externo além das interfaces base do sistema.

### Objetivo
Implementar plugin CUDA seguindo TDD rigoroso com zero dependências de:
- `common/`
- `plugins/cpu/` ou `plugins/opencl/`
- `models/`

### Dependências Permitidas
- `core/engine/backend.py` (Tensor, Module, CTensor)
- `plugins/base/interface.py` (IPlugin, GPUHardwareInterface)

### Importação de Código Existente
O código CUDA já existente em `plugins/cuda/` será refatorado e movido para estrutura autocontida:
- Kernels CUDA (`.cu`) → `plugins/cuda/kernels/`
- Wrappers Python → `plugins/cuda/utils/`
- DLLs compiladas → `plugins/cuda/lib/`

## 2. Requisitos Funcionais

### RF01 - Detecção de Hardware GPU
- Detectar GPU NVIDIA disponível
- Calcular VRAM disponível
- Determinar compute capability
- Retornar informações corretas sobre GPU
- Suportar fallback para CPU quando GPU indisponível

### RF02 - Inicialização e Cleanup
- `initialize()` - Inicializar contexto CUDA, carregar DLLs
- `cleanup()` - Liberar memória GPU, descarregar DLLs
- Gerenciamento adequado de recursos CUDA

### RF03 - Camadas Neurais CUDA
- `create_mlp_layer()` - Criar camada MLP com CUDA kernels
- `create_attention_layer()` - Criar camada com flash attention
- `create_norm_layer()` - Criar camada RMSNorm com CUDA

### RF04 - Kernels CUDA
- `cuda_matmul` - Multiplicação de matrizes (tiled, tensor cores)
- `cuda_attention` - Flash attention V1/V2/V3 auto-detect
- `cuda_rms_norm` - Normalização RMS com shared memory
- `cuda_swiglu` - Ativação SiLU/GLU vetorizada
- `cuda_softmax` - Softmax estável numericamente

### RF05 - Gerenciamento de Memória
- `CudaStreamManager` - Streams para operações assíncronas
- `CudaAsyncPrefetch` - Prefetch assíncrono de dados
- `CudaMultiStreamPipeline` - Pipeline multi-stream
- Alocação/desalocação de tensors na GPU
- Memory pool para reutilização de memória

### RF06 - Fallback CPU
- Quando GPU indisponível, fallback automático para CPU
- Mesma interface, implementação diferente
- Sem quebra de funcionalidade

## 3. Requisitos Não-Funcionais

### RNF01 - TDD Rigoroso
- 100% dos testes devem passar antes de considerar completo
- Cobertura mínima de 80%
- Testes devem ser executados primeiro, falhar, depois passar
- Commit após cada teste verde

### RNF02 - Autocontido
- Plugin pode ser copiado para outro projeto sem dependências
- Zero imports de `common/`, `models/`, ou outros plugins
- Todas as dependências internas devem estar em `plugins/cuda/`

### RNF03 - Performance
- Benchmarks devem mostrar speedup 2-3x vs CPU
- Kernels CUDA devem compilar e carregar corretamente
- Memory management eficiente (sem vazamentos)

### RNF04 - Qualidade de Código
- Código limpo, legível, documentado
- Tratamento de erros robusto
- Logs informativos para debugging

## 4. Estrutura de Arquivos

```
plugins/cuda/
├── __init__.py
├── plugin.py              ← CUDAPlugin implementando IPlugin, GPUHardwareInterface
├── layers/
│   ├── __init__.py
│   ├── mlp.py             ← CUDAMlpLayer
│   ├── attention.py       ← CUDAAttentionLayer (com flash attention)
│   └── norm.py            ← CUDARMSNorm
├── kernels/
│   ├── __init__.py
│   ├── matmul.cu          ← Tiled matmul, tensor cores
│   ├── attention.cu       ← Flash attention V1/V2/V3
│   ├── rms_norm.cu        ← RMSNorm com shared memory
│   ├── swiglu.cu          ← SiLU/GLU activation
│   └── softmax.cu         ← Softmax estável
├── utils/
│   ├── __init__.py
│   ├── cuda_features.py   ← Detecção de GPU (VRAM, compute capability)
│   ├── memory_manager.py  ← Gerenciamento VRAM, streams
│   ├── dll_loader.py      ← Carregamento de DLLs CUDA
│   └── wrappers.py        ← Wrappers Python para kernels CUDA
├── lib/
│   ├── libcuda_kernels.dll
│   ├── libflash_attention.dll
│   ├── libcuda_norm.dll
│   └── libcuda_optimizations.dll
└── tests/
    ├── __init__.py
    ├── test_cuda_plugin.py       ← Testes do plugin
    ├── test_cuda_kernels.py      ← Testes dos kernels
    └── test_cuda_memory.py       ← Testes de memória
```

## 5. Critérios de Aceite

### Critérios Primários
- [ ] ✅ Todos testes passam (`python -m pytest plugins/cuda/tests/ -v`)
- [ ] ✅ Cobertura > 80%
- [ ] ✅ Zero imports de `common/`, `models/`, ou outros plugins
- [ ] ✅ Plugin é autocontido
- [ ] ✅ DLLs CUDA compilam e carregam corretamente
- [ ] ✅ Benchmarks mostram speedup vs CPU (2-3x esperado)
- [ ] ✅ Fallback CPU funciona quando GPU indisponível

### Critérios Secundários
- [ ] ✅ Código documentado (docstrings, comentários)
- [ ] ✅ Logs informativos para debugging
- [ ] ✅ Tratamento de erros robusto
- [ ] ✅ Memory management sem vazamentos

## 6. Código a Ser Movido/Refatorado

### De `plugins/cuda/` (raiz) → `plugins/cuda/kernels/`
- `cuda_matmul.cu` → `kernels/matmul.cu`
- `cuda_attention.cu` → `kernels/attention.cu`
- `cuda_norm.cu` → `kernels/norm.cu`
- `cuda_softmax.cu` → `kernels/softmax.cu`
- `flash_attention*.cu` → `kernels/attention.cu` (fundir)
- `cuda_fused_kernels.cu` → `kernels/swiglu.cu`

### De `plugins/cuda/native_src/` → `plugins/cuda/utils/`
- `custom_wrappers.py` → `utils/wrappers.py`
- `cuda_optimizations_wrapper.py` → `utils/memory_manager.py`
- `cuda_features.py` (se existir) → `utils/cuda_features.py`

### De `plugins/cuda/` → `plugins/cuda/lib/`
- Todas as DLLs compiladas (`.dll`, `.lib`, `.exp`)

### Camadas (criar novo)
- `layers/mlp.py` - Nova implementação
- `layers/attention.py` - Nova implementação
- `layers/norm.py` - Nova implementação

### Plugin (refatorar)
- `base.py` → `plugin.py` - Refatorar para seguir interface rigorosamente

## 7. Abordagem TDD

### Passo 1: Criar Testes (Falham)
1. Criar `tests/test_cuda_plugin.py` com testes para:
   - `CUDAPlugin.initialize()` - detecta GPU, carrega DLLs
   - `CUDAPlugin.get_device_info()` - retorna info GPU
   - `CUDAPlugin.create_mlp_layer()` - cria camada funcional
   - `CUDAPlugin.create_attention_layer()` - cria camada com flash attention
   - `CUDAPlugin.cleanup()` - libera memória GPU
   - `CUDAPlugin.memory_test()` - alocação funciona
   - Edge cases (VRAM insuficiente, GPU não disponível, fallback CPU)

2. Criar `tests/test_cuda_kernels.py` com testes para:
   - `cuda_matmul` - multiplicação correta
   - `cuda_attention` - atenção correta (comparar com CPU)
   - `cuda_rms_norm` - normalização correta
   - `cuda_swiglu` - ativação correta
   - `flash_attention` - resultado igual attention normal
   - Edge cases e erro handling

3. Criar `tests/test_cuda_memory.py` com testes para:
   - `CudaStreamManager` - streams funcionam
   - Alocação/desalocação de tensors
   - Memory pool reusa tensors
   - Vazamento de memória

### Passo 2: Implementar (Faz Testes Passarem)
1. Implementar `plugin.py` para fazer `test_cuda_plugin.py` passar
2. Implementar/mover kernels para fazer `test_cuda_kernels.py` passar
3. Implementar/mover memory manager para fazer `test_cuda_memory.py` passar

### Passo 3: Validar
1. Rodar todos testes (`pytest plugins/cuda/tests/ -v`)
2. Verificar cobertura (`pytest --cov=plugins/cuda --cov-report=html`)
3. Validar zero imports proibidos
4. Rodar benchmarks

### Passo 4: Corrigir (Se Necessário)
- Se algum teste falhar: CORRIGIR IMEDIATAMENTE
- Não prosseguir até todos testes verdes

## 8. Riscos e Mitigações

| Risco | Mitigação |
|-------|-----------|
| GPU NVIDIA não disponível | Fallback CPU automático, testes mock |
| DLLs não compilam | Manter fallback Python, logs detalhados |
| Vazamento de memória | Testes específicos, valgrind/cuda-memcheck |
| Performance inferior | Benchmarking contínuo, otimização iterativa |
| Imports acidentais | Revisão de código, testes de import |

## 9. Timeline Estimada

| Fase | Descrição | Duração |
|------|-----------|---------|
| 1 | Criar estrutura de testes (TDD - testes falham) | 2-3 horas |
| 2 | Implementar plugin para fazer testes passarem | 4-6 horas |
| 3 | Mover/refatorar código CUDA existente | 2-3 horas |
| 4 | Compilar DLLs CUDA | 1-2 horas |
| 5 | Validar autocontenção e performance | 2-3 horas |
| 6 | Corrigir issues e finalizar | 2-3 horas |
| **Total** | | **13-20 horas** |

## 10. Métricas de Sucesso

### Testes
- 100% dos testes passando
- >80% cobertura de código
- Zero falsos positivos/negativos

### Performance
- Speedup 2-3x vs CPU para matrizes grandes (>512x512)
- Flash attention 2-3x mais rápido que attention normal
- Memory allocation < 1ms para tensors < 10MB

### Qualidade
- Zero imports proibidos
- Código documentado
- Logs informativos
- Tratamento de erros robusto

## 11. Dependências Externas

### CUDA Toolkit
- Versão mínima: CUDA 11.0
- Versão recomendada: CUDA 12.x
- Compute Capability: >= 5.0 (Maxwell ou superior)

### Compilador
- Windows: MSVC 2019+ ou MinGW-w64
- Linux: GCC 9+
- nvcc: Versão compatível com CUDA Toolkit

### Hardware
- GPU NVIDIA com >= 2GB VRAM (recomendado 4GB+)
- PCIe 3.0 ou superior

## 12. Exemplos de Uso

### Exemplo 1: Inicialização Básica
```python
from inference_pio.plugins.cuda import CUDAPlugin

plugin = CUDAPlugin()
if plugin.initialize():
    info = plugin.get_device_info()
    print(f"GPU: {info['device']}")
    print(f"VRAM: {info['memory']} MB")
    print(f"Compute: {info['compute_capability']}")
```

### Exemplo 2: Criar Camadas
```python
# MLP Layer
mlp = plugin.create_mlp_layer(
    hidden_size=4096,
    intermediate_size=11008,
    activation="swiglu"
)

# Attention Layer
attn = plugin.create_attention_layer(
    hidden_size=4096,
    num_heads=32,
    head_dim=128,
    use_flash_attention=True
)

# RMSNorm
norm = plugin.create_norm_layer(
    hidden_size=4096,
    eps=1e-6
)
```

### Exemplo 3: Fallback CPU
```python
plugin = CUDAPlugin()
if not plugin.initialize():
    print("GPU indisponível, usando fallback CPU")
    # Usar plugin CPU automaticamente
```

## 13. Referências

### Documentação Existente
- `tasks/0001-prd-plugin-cpu-autocontido.md` - PRD do plugin CPU (referência)
- `plugins/cuda/README.md` - Documentação atual do CUDA
- `plugins/cuda/README_OPTIMIZATIONS.md` - Otimizações CUDA

### Código Existente
- `plugins/cuda/base.py` - Implementação atual do plugin
- `plugins/cuda/native_src/custom_wrappers.py` - Wrappers Python
- `plugins/cuda/native_src/cuda_optimizations_wrapper.py` - Memory manager
- `plugins/cuda/*.cu` - Kernels CUDA

### Interfaces
- `plugins/base/interface.py` - IPlugin
- `plugins/base/gpu_interface.py` - GPUHardwareInterface
- `core/engine/backend.py` - Tensor, Module, CTensor
