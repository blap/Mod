# CUDA Architectures - DLLs Otimizadas por Arquitetura

## Visão Geral

Este documento descreve o sistema de compilação e carregamento de DLLs CUDA otimizadas por arquitetura GPU para o projeto Inference-PIO Qwen3-VL-2B.

## Arquiteturas Suportadas

| Arquitetura | Compute Capability | GPUs | Status |
|-------------|-------------------|------|--------|
| **sm_61** | 6.1 | Pascal (GTX 10xx, RTX 3050 Mobile) | ✅ Suportada |
| **sm_75** | 7.5 | Turing (RTX 20xx, GTX 16xx) | ✅ Suportada |
| **sm_86** | 8.6 | Ampere (RTX 30xx, A100) | ✅ Suportada |
| **sm_89** | 8.9 | Ada Lovelace (RTX 40xx) | ✅ Suportada |

## DLLs por Arquitetura

Para cada arquitetura, são compiladas 3 DLLs especializadas:

| DLL | Funções |
|-----|---------|
| `cuda_kernels_<arch>.dll` | MLP operations (SwiGLU, gate/up/down projections) |
| `cuda_norm_<arch>.dll` | RMSNorm, LayerNorm, fused add+norm |
| `cuda_attention_<arch>.dll` | Scaled dot-product attention, multi-head attention |

### Exemplo de Nomenclatura

- `cuda_kernels_sm61.dll` - Kernels MLP para Pascal
- `cuda_kernels_sm75.dll` - Kernels MLP para Turing
- `cuda_kernels_sm86.dll` - Kernels MLP para Ampere
- `cuda_kernels_sm89.dll` - Kernels MLP para Ada

## Build Scripts

### Windows

Os scripts de build estão localizados em `src/inference_pio/plugins/cuda/`:

```bash
# Pascal (GTX 10xx, RTX 3050 Mobile)
src/inference_pio/plugins/cuda/build_sm61.bat

# Turing (RTX 20xx, GTX 16xx)
src/inference_pio/plugins/cuda/build_sm75.bat

# Ampere (RTX 30xx, A100)
src/inference_pio/plugins/cuda/build_sm86.bat

# Ada (RTX 40xx)
src/inference_pio/plugins/cuda/build_sm89.bat
```

### Pré-requisitos

- **CUDA Toolkit 12.9** instalado em `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`
- **NVCC** disponível no PATH
- **MSVC** (Microsoft Visual C++) compatível

### Executando Build

```bash
# Build para todas arquiteturas
cd src/inference_pio/plugins/cuda
.\build_sm61.bat
.\build_sm75.bat
.\build_sm86.bat
.\build_sm89.bat
```

### Output

Cada script cria:
- `build/smXX/cuda_kernels_smXX.dll`
- `build/smXX/cuda_norm_smXX.dll`
- `build/smXX/cuda_attention_smXX.dll`

E copia as DLLs para `src/inference_pio/plugins/cuda/lib/`.

## Detecção Automática

O sistema detecta automaticamente a arquitetura da GPU e carrega a DLL otimizada correspondente.

### Como Funciona

1. **Detecção**: `nvidia-smi --query-gpu=compute_cap` retorna compute capability
2. **Mapeamento**: Compute capability → arquitetura (ex: 8.6 → sm86)
3. **Busca**: Procura DLL específica (ex: `cuda_kernels_sm86.dll`)
4. **Fallback**: Se DLL específica não existe, usa próxima compatível ou genérica

### Cadeia de Fallback

```
sm89 (Ada) → sm86 (Ampere) → sm75 (Turing) → sm61 (Pascal) → genérica
sm86 (Ampere) → sm75 (Turing) → sm61 (Pascal) → genérica
sm75 (Turing) → sm61 (Pascal) → genérica
sm61 (Pascal) → genérica
```

### Exemplo de Uso

```python
from inference_pio.plugins.cuda.utils.dll_loader import load_cuda_dll

# Carrega DLL com detecção automática
dll = load_cuda_dll("cuda_kernels")
# Se GPU é RTX 3060 (sm86):
#   1. Tenta cuda_kernels_sm86.dll
#   2. Fallback para cuda_kernels_sm75.dll se não existir
#   3. Fallback para cuda_kernels.dll (genérica)

# Carrega DLL para arquitetura específica
dll = load_cuda_dll("cuda_kernels", architecture="sm86")
```

## API Reference

### architecture_detector.py

```python
from inference_pio.plugins.cuda.utils.architecture_detector import (
    detect_gpu_architecture,      # Detecta arquitetura da GPU
    get_compute_capability,        # Retorna (major, minor)
    get_architecture_for_dll,      # Converte compute cap → arquitetura
    find_architecture_dll,         # Encontra DLL com fallback
    get_supported_architectures,   # Lista arquiteturas suportadas
    get_architecture_name,         # Nome descritivo (ex: "Ampere")
)
```

### dll_loader.py

```python
from inference_pio.plugins.cuda.utils.dll_loader import (
    load_cuda_dll,                 # Carrega DLL específica
    load_all_dlls,                 # Carrega todas DLLs
    unload_all_dlls,               # Descarrega todas DLLs
    is_dll_available,              # Verifica disponibilidade
    get_dll_path,                  # Caminho da DLL
    get_detected_architecture,     # Arquitetura detectada
)
```

## Testes Unitários

### Executar Testes

```bash
python models/qwen3_vl_2b/tests/test_cuda_architecture.py -v
```

### Cobertura de Testes

| Classe | Testes | Descrição |
|--------|--------|-----------|
| `TestArchitectureDetector` | 8 | Mapeamento compute capability → arquitetura |
| `TestArchitectureDetectorWithMock` | 5 | Detecção com mock de nvidia-smi |
| `TestDLLLoader` | 3 | Carregamento básico de DLLs |
| `TestDLLLoaderArchitecture` | 3 | Busca de DLLs por arquitetura |
| `TestIntegration` | 3 | Testes em GPU real (skip em CI) |
| `TestArchitectureCompatibility` | 2 | Compatibilidade entre arquiteturas |
| `TestEdgeCases` | 3 | Casos extremos |

**Total**: 27 testes

## Performance Comparativa

### Benchmarks Esperados

| Operação | CPU | sm_61 | sm_75 | sm_86 | sm_89 |
|----------|-----|-------|-------|-------|-------|
| **MatMul 512×512** | 50ms | 8ms | 6ms | 5ms | 4ms |
| **MatMul 1024×1024** | 400ms | 45ms | 30ms | 20ms | 15ms |
| **Attention (seq=512)** | 100ms | 35ms | 28ms | 20ms | 15ms |
| **RMSNorm (hidden=4096)** | 10ms | 2ms | 1.5ms | 1ms | 0.8ms |

**Nota**: Benchmarks reais variam baseado em:
- Clock da GPU
- Largura de banda de memória
- Tamanho do batch
- Otimizações específicas do kernel

### Ganho por Arquitetura

| Arquitetura | Ganho vs CPU | Features Especiais |
|-------------|--------------|-------------------|
| sm_61 (Pascal) | 5-10x | CUDA básico |
| sm_75 (Turing) | 8-15x | Tensor cores (FP16) |
| sm_86 (Ampere) | 10-20x | Tensor cores 3ª geração |
| sm_89 (Ada) | 15-25x | Tensor cores 4ª geração, FP8 |

## Troubleshooting

### DLL Não Carregada

**Sintoma**: `OSError: DLL not found`

**Soluções**:

1. **Verificar se DLLs foram compiladas**:
   ```bash
   dir src\inference_pio\plugins\cuda\lib\cuda_*_sm*.dll
   ```

2. **Compilar DLLs faltantes**:
   ```bash
   .\build_sm86.bat  # Ou arquitetura apropriada
   ```

3. **Verificar se CUDA runtime está instalada**:
   ```bash
   nvidia-smi
   nvcc --version
   ```

### Arquitetura Não Detectada

**Sintoma**: `get_detected_architecture()` retorna `None`

**Soluções**:

1. **Verificar se GPU NVIDIA está presente**:
   ```bash
   nvidia-smi
   ```

2. **Verificar drivers NVIDIA**:
   ```bash
   nvidia-smi --query-gpu=driver_version --format=csv,noheader
   ```

3. **Usar DLL genérica como fallback**:
   ```python
   dll = load_cuda_dll("cuda_kernels", architecture=None)
   ```

### Performance Abaixo do Esperado

**Sintoma**: Benchmarks similares ou piores que CPU

**Soluções**:

1. **Verificar se DLL otimizada está sendo usada**:
   ```python
   from inference_pio.plugins.cuda.utils.dll_loader import get_detected_architecture
   print(f"Arquitetura: {get_detected_architecture()}")
   ```

2. **Verificar se GPU está em uso**:
   ```bash
   nvidia-smi dmon -s pucvmet
   ```

3. **Compilar com otimizações máximas**:
   ```bash
   nvcc -arch=sm_86 -O3 --use_fast_math -o cuda_kernels_sm86.dll ...
   ```

## Compatibilidade

### Versões CUDA

| CUDA Toolkit | Arquiteturas Suportadas | Status |
|--------------|------------------------|--------|
| 12.9 | sm_61, sm_75, sm_86, sm_89 | ✅ Testado |
| 12.x | sm_61, sm_75, sm_86, sm_89 | ✅ Compatível |
| 11.x | sm_61, sm_75, sm_86 | ⚠️ sm_89 requer 12.x |

### Sistemas Operacionais

| OS | Status | Notas |
|----|--------|-------|
| Windows 10/11 | ✅ Suportado | Scripts `.bat` incluídos |
| Linux (Ubuntu 20.04+) | ✅ Suportado | Requer ajustes nos scripts |
| macOS | ❌ Não suportado | CUDA não disponível |

## Exemplo de Uso Completo

```python
from inference_pio.plugins.cuda import CUDAPlugin
from inference_pio.plugins.cuda.utils.dll_loader import load_all_dlls
from inference_pio.plugins.cuda.utils.architecture_detector import (
    detect_gpu_architecture,
    get_architecture_name,
)

# 1. Detectar arquitetura
arch = detect_gpu_architecture()
if arch:
    print(f"GPU detectada: {get_architecture_name(arch)} ({arch})")
else:
    print("Nenhuma GPU NVIDIA detectada, usando CPU fallback")

# 2. Carregar DLLs otimizadas
dlls = load_all_dlls(architecture=arch)
print(f"DLLs carregadas: {list(dlls.keys())}")

# 3. Inicializar plugin
plugin = CUDAPlugin()
if plugin.initialize():
    info = plugin.get_device_info()
    print(f"Device: {info['device_name']}")
    print(f"Compute Capability: {info['compute_capability']}")

    # 4. Usar camadas CUDA
    mlp = plugin.create_mlp_layer(4096, 11008, "swiglu")
    attn = plugin.create_attention_layer(4096, 32, 128, True)
    norm = plugin.create_norm_layer(4096, 1e-6)

    # 5. Cleanup
    plugin.cleanup()
```

## Referências

- [NVIDIA CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA Compute Capability](https://developer.nvidia.com/cuda-gpus)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Tensor Core Programming Guide](https://docs.nvidia.com/cuda/parallel-thread-execution/)

## Histórico de Versões

| Data | Versão | Mudanças |
|------|--------|----------|
| 2026-03-22 | 1.0.0 | Implementação inicial (sm_61, sm_75, sm_86, sm_89) |

## Licença

MIT License - Ver arquivo LICENSE no repositório principal.
