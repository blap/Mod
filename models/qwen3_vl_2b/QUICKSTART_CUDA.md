# Guia de Início Rápido - DLLs CUDA por Arquitetura

## Visão Geral

Este projeto agora suporta DLLs CUDA otimizadas para 4 arquiteturas GPU diferentes:

- **sm_61** (Pascal) - GTX 10xx, RTX 3050 Mobile
- **sm_75** (Turing) - RTX 20xx, GTX 16xx
- **sm_86** (Ampere) - RTX 30xx, A100
- **sm_89** (Ada) - RTX 40xx

## Instalação

### Pré-requisitos

1. **GPU NVIDIA** com compute capability >= 6.1
2. **CUDA Toolkit 12.9** - https://developer.nvidia.com/cuda-toolkit
3. **Python 3.8+**

### Verificar Instalação

```bash
# Verificar GPU
nvidia-smi

# Verificar CUDA
nvcc --version
```

## Build

### Opção 1: Build Automático (Recomendado)

Compila DLLs para todas arquiteturas:

```bash
cd src/inference_pio/plugins/cuda
.\build_all.bat
```

### Opção 2: Build Específico

Compila apenas para sua arquitetura:

```bash
# Descobrir arquitetura
nvidia-smi --query-gpu=compute_cap --format=csv,noheader

# Se 8.6 (RTX 30xx):
.\build_sm86.bat

# Se 8.9 (RTX 40xx):
.\build_sm89.bat
```

## Uso

### Básico

```python
from inference_pio.plugins.cuda import CUDAPlugin

# Criar e inicializar (detecção automática)
plugin = CUDAPlugin()
if plugin.initialize(verbose=True):
    info = plugin.get_device_info()
    print(f"GPU: {info['device_name']}")
    print(f"Arquitetura: {info['architecture']}")  # sm86, sm89, etc.
    
    # Usar camadas CUDA...
    
    # Cleanup
    plugin.cleanup()
```

### Avançado

```python
from inference_pio.plugins.cuda.utils.dll_loader import load_all_dlls
from inference_pio.plugins.cuda.utils.architecture_detector import detect_gpu_architecture

# Detectar arquitetura automaticamente
arch = detect_gpu_architecture()
print(f"Arquitetura detectada: {arch}")

# Carregar DLLs otimizadas
dlls = load_all_dlls(architecture=arch)
print(f"DLLs carregadas: {list(dlls.keys())}")
```

## Validação

### Rodar Testes

```bash
python models/qwen3_vl_2b/tests/test_cuda_architecture.py -v
```

**Resultado esperado:** 28 testes passando

### Verificar DLLs

```bash
# Listar DLLs criadas
dir src\inference_pio\plugins\cuda\lib\cuda_*_sm*.dll
```

## Troubleshooting

### GPU Não Detectada

```bash
# Verificar se GPU está presente
nvidia-smi

# Se não aparecer, instalar drivers NVIDIA
```

### DLL Não Carrega

```bash
# Compilar DLLs novamente
cd src/inference_pio/plugins/cuda
.\build_all.bat

# Verificar se CUDA runtime está no PATH
echo %PATH% | findstr NVIDIA
```

### Testes Falham

```bash
# Verificar se DLLs existem
dir src\inference_pio\plugins\cuda\lib\*.dll

# Se não existirem, compilar
.\build_all.bat
```

## Documentação Completa

- **CUDA_ARCHITECTURES.md** - Guia completo de arquiteturas
- **BUILD_SCRIPTS.md** - Instruções detalhadas de build
- **CUDA_ARCHITECTURE_IMPLEMENTATION.md** - Relatório de implementação

## Performance

### Ganho Esperado vs CPU

| Arquitetura | Ganho |
|-------------|-------|
| sm_61 (Pascal) | 5-10x |
| sm_75 (Turing) | 8-15x |
| sm_86 (Ampere) | 10-20x |
| sm_89 (Ada) | 15-25x |

## Suporte

Para issues ou dúvidas, consultar:

1. `CUDA_ARCHITECTURES.md` - Seção de Troubleshooting
2. `BUILD_SCRIPTS.md` - Seção de Troubleshooting
3. Testes unitários - Exemplos de uso

## Licença

MIT License - Ver arquivo LICENSE no repositório principal.
