# CUDA Build Scripts

Scripts de compilação para DLLs CUDA otimizadas por arquitetura.

## Quick Start

### Build Todas Arquiteturas

```bash
cd src/inference_pio/plugins/cuda
.\build_all.bat
```

### Build Arquitetura Específica

```bash
# Pascal (GTX 10xx, RTX 3050 Mobile)
.\build_sm61.bat

# Turing (RTX 20xx, GTX 16xx)
.\build_sm75.bat

# Ampere (RTX 30xx, A100)
.\build_sm86.bat

# Ada (RTX 40xx)
.\build_sm89.bat
```

## Pré-requisitos

### Windows

1. **CUDA Toolkit 12.9**
   - Download: https://developer.nvidia.com/cuda-toolkit
   - Instalação padrão em: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`

2. **MSVC (Microsoft Visual C++)**
   - Visual Studio 2019 ou superior
   - Ou Build Tools for Visual Studio

3. **Verificar Instalação**

```bash
# Verificar NVCC
nvcc --version

# Verificar GPU
nvidia-smi
```

## Scripts

### build_all.bat

Compila DLLs para todas 4 arquiteturas suportadas.

**Output:**
- 12 DLLs no total (3 por arquitetura)
- Copia DLLs para `lib/`

### build_sm61.bat

Compila DLLs para arquitetura sm_61 (Pascal).

**GPUs Alvo:**
- GTX 1080, GTX 1080 Ti
- GTX 1070, GTX 1060
- RTX 3050 Mobile

### build_sm75.bat

Compila DLLs para arquitetura sm_75 (Turing).

**GPUs Alvo:**
- RTX 2080 Ti, RTX 2080, RTX 2070, RTX 2060
- GTX 1660 Ti, GTX 1660, GTX 1650

### build_sm86.bat

Compila DLLs para arquitetura sm_86 (Ampere).

**GPUs Alvo:**
- RTX 3090, RTX 3080, RTX 3070, RTX 3060
- A100, A40

### build_sm89.bat

Compila DLLs para arquitetura sm_89 (Ada Lovelace).

**GPUs Alvo:**
- RTX 4090, RTX 4080, RTX 4070, RTX 4060

## Flags de Compilação

Cada script usa as seguintes flags:

```bash
nvcc -arch=sm_XX -O3 --use_fast_math -Xcompiler "/O2" -shared -o cuda_XXX_smXX.dll source.cu
```

**Descrição:**
- `-arch=sm_XX`: Arquitetura alvo
- `-O3`: Otimização máxima
- `--use_fast_math`: Matemática rápida (pode perder precisão)
- `-Xcompiler "/O2"`: Otimização MSVC nível 2
- `-shared`: Criar DLL

## Estrutura de Output

```
plugins/cuda/
├── build/
│   ├── sm61/
│   │   ├── cuda_kernels_sm61.dll
│   │   ├── cuda_norm_sm61.dll
│   │   └── cuda_attention_sm61.dll
│   ├── sm75/
│   │   └── ...
│   ├── sm86/
│   │   └── ...
│   └── sm89/
│       └── ...
└── lib/
    ├── cuda_kernels_sm61.dll
    ├── cuda_norm_sm61.dll
    ├── cuda_attention_sm61.dll
    ├── cuda_kernels_sm75.dll
    └── ...
```

## Troubleshooting

### NVCC Não Encontrado

**Erro:**
```
ERRO: NVCC nao encontrado em C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe
```

**Solução:**
1. Instalar CUDA Toolkit 12.9
2. Ou atualizar `CUDA_PATH_DEFAULT` no script

### Erro de Compilação

**Erro:**
```
error: identifier "cudaStream_t" is undefined
```

**Solução:**
1. Verificar se CUDA Toolkit está instalado corretamente
2. Verificar se `cuda_runtime.h` está disponível

### DLL Não Carrega

**Erro:**
```
OSError: [WinError 126] The specified module could not be found
```

**Solução:**
1. Verificar se `cudart64_12.dll` está no PATH
2. Adicionar `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin` ao PATH

## Validação

Após build, verificar DLLs criadas:

```bash
# Listar DLLs
dir lib\cuda_*_sm*.dll

# Testar carregamento
python -c "from inference_pio.plugins.cuda.utils.dll_loader import load_all_dlls; dlls = load_all_dlls(); print(f'DLLs carregadas: {len(dlls)}')"
```

## Performance

### Tempo de Build Esperado

| Arquitetura | Tempo |
|-------------|-------|
| sm_61 | ~30 segundos |
| sm_75 | ~30 segundos |
| sm_86 | ~30 segundos |
| sm_89 | ~30 segundos |
| **Total** | **~2 minutos** |

### Tamanho das DLLs

| DLL | Tamanho |
|-----|---------|
| cuda_kernels_smXX.dll | ~50 KB |
| cuda_norm_smXX.dll | ~40 KB |
| cuda_attention_smXX.dll | ~60 KB |

## Limpeza

Para remover builds:

```bash
# Remover builds de uma arquitetura
rmdir /s /q build\sm61

# Remover todas DLLs do lib/
del lib\cuda_*_sm*.dll
```

## Build Linux

Para Linux, criar scripts `.sh` equivalentes:

```bash
#!/bin/bash
nvcc -arch=sm_86 -O3 --use_fast_math -shared -o libcuda_kernels_sm86.so cuda_kernels.cu
```

## Referências

- [NVCC Documentation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
- [CUDA Compilation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#compilation)
- [CUDA Optimizations](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
