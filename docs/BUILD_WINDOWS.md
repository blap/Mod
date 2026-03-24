# Build System para Windows - Visual Studio e CUDA 12.9

## Resumo da Implementação

Este documento descreve o sistema de build adaptado para Windows com Visual Studio 2022 e CUDA 12.9 (para suporte a sm_61).

## Arquivos Criados/Modificados

### 1. Script de Detecção de Ambiente
**Arquivo:** `build/detect_environment.py`

Detecta automaticamente:
- Visual Studio 2019/2022 installations
- CUDA Toolkit (todas as versões)
- Suporte a arquiteturas CUDA (sm_61, sm_75, sm_80)
- Variável de ambiente CUDA_PATH

**Uso:**
```bash
python build/detect_environment.py
```

**Saída:** `build/detection_results.json` com:
- Caminhos do Visual Studio e CUDA
- Versões detectadas
- Suporte a arquiteturas GPU
- Recomendações de build

### 2. CMakeLists.txt Atualizado
**Arquivo:** `CMakeLists.txt`

**Características:**
- Usa apenas C++ (sem linguagem CUDA nativa para evitar conflitos)
- Suporte a OpenMP para paralelismo
- Compila para DLLs no Windows
- Output em `src/inference_pio/plugins/common/`

**Bibliotecas compiladas:**
- `safetensors_reader.dll` - Leitor de arquivos safetensors com memory-mapping
- `parallel_tensor_loader.dll` - Carregamento paralelo com OpenMP
- `batch_tensor_loader.dll` - Processamento em batch
- `async_prefetcher.dll` - Prefetching assíncrono
- `lazy_tensor_loader.dll` - Carregamento lazy com LRU
- `nvme_cache.dll` - Cache em SSD/NVMe
- `tensor_preprocessor.dll` - Conversão BF16/F16 para F32
- `multi_gpu_loader.dll` - Suporte multi-GPU
- `checkpoint_loader.dll` - Checkpoint/resume
- `cpp_array_ops.dll` - Operações de array otimizadas
- `cpp_linalg.dll` - Álgebra linear otimizada
- `cpp_loaders.dll` - Biblioteca combinada

### 3. Scripts de Build

#### build_windows.bat
Script batch para Windows:
```batch
build_windows.bat [Release^|Debug] [CUDA_ARCH]
```

#### build_windows.ps1
Script PowerShell para Windows:
```powershell
.\build_windows.ps1 -BuildType Release -CudaArch "61"
```

#### build/validate_build.py
Validação do build:
```bash
python build/validate_build.py
```

## Detecção de Ambiente

### Resultado da Detecção
```
Visual Studio Found: [YES]
  - Visual Studio 2022 Community (MSVC 14.44.35207)
  
CUDA Found: [YES]
  - CUDA v13.1 (sm_61: NÃO SUPORTADO)
  - CUDA v12.9 (sm_61: SUPORTADO) ← RECOMENDADO

CUDA SM61 Support: [YES]
Recommended CUDA: v12.9
```

**Nota Importante:** CUDA 13.x removeu o suporte para sm_61 (Compute Capability 6.1). 
Para GPUs como NVIDIA MX330 (sm_61), use CUDA 12.9.

## Instruções de Build

### Pré-requisitos
1. Visual Studio 2019 ou 2022 com workload C++
2. CUDA Toolkit 12.9 (para sm_61) ou 13.x (sm_75+)
3. CMake 3.20+
4. Python 3.8+

### Passo a Passo

1. **Detectar ambiente:**
   ```bash
   python build/detect_environment.py
   ```

2. **Compilar:**
   ```bash
   build_windows.bat Release 61
   ```
   Ou usando PowerShell:
   ```powershell
   .\build_windows.ps1 -BuildType Release -CudaArch "61"
   ```

3. **Validar:**
   ```bash
   python build/validate_build.py
   ```

## Arquiteturas CUDA Suportadas

| GPU | Compute Capability | CUDA Mínimo | CUDA Máximo |
|-----|-------------------|-------------|-------------|
| MX330 | sm_61 (6.1) | 8.0 | 12.9 |
| T4 | sm_75 (7.5) | 10.0 | 13.x |
| A100 | sm_80 (8.0) | 11.0 | 13.x |
| RTX 30xx | sm_86 (8.6) | 11.1 | 13.x |
| RTX 40xx | sm_89 (8.9) | 11.8 | 13.x |
| H100 | sm_90 (9.0) | 12.0 | 13.x |

## Erros de Compilação Conhecidos

Os arquivos C++ do projeto possuem alguns problemas de compatibilidade com MSVC:

1. **OpenMP:** Variáveis de índice devem ser `int` (não `size_t`)
2. **Macros EXPORT:** Problemas de definição de macro
3. **Funções intrínsecas:** Conflitos com `abs`, `exp`, `log`, `sin`, `cos`
4. **Windows API:** `GetTickCount64` requer `#include <windows.h>`

### Correções Necessárias

Para compilar com sucesso, os seguintes arquivos precisam de correções:
- `async_prefetcher.cpp` - Erros de sintaxe na definição de macros
- `batch_tensor_loader.cpp` - Erros de tipo em chamadas de função
- `cpp_array_ops.cpp` - Variáveis OpenMP e funções intrínsecas
- `cpp_linalg.cpp` - Variáveis OpenMP
- `lazy_tensor_loader.cpp` - Windows API e tipos
- `parallel_tensor_loader.cpp` - Erros de sintaxe
- `tensor_preprocessor.cpp` - Erros de tipo de ponteiro

## Estrutura de Saída

```
src/inference_pio/plugins/common/
├── safetensors_reader.dll
├── parallel_tensor_loader.dll
├── batch_tensor_loader.dll
├── async_prefetcher.dll
├── lazy_tensor_loader.dll
├── nvme_cache.dll
├── tensor_preprocessor.dll
├── multi_gpu_loader.dll
├── checkpoint_loader.dll
├── cpp_array_ops.dll
├── cpp_linalg.dll
└── cpp_loaders.dll (combinada)
```

## Suporte a CUDA e OpenCL

### CUDA

O projeto agora suporta aceleração GPU via CUDA com as seguintes otimizações:

**Bibliotecas CUDA:**
- `cuda_optimizations.dll` - Kernels CUDA fused para operações otimizadas
  - Fused Linear + Activation (GELU, SiLU, ReLU)
  - Fused LayerNorm/RMSNorm + Linear
  - Fused MatMul + Bias + Activation
  - Fused Add + RMSNorm
  - Fused QKV Projection

**Arquiteturas suportadas:**
- sm_61 (GTX 10xx, Pascal)
- sm_75 (RTX 20xx/30xx, Turing/Ampere)
- sm_86 (RTX 40xx, Ada Lovelace)

**Pré-requisitos:**
1. CUDA Toolkit 12.x instalado
2. Visual Studio 2019/2022 com suporte a CUDA
3. GPU NVIDIA compatível

**Build com CUDA:**
```bash
# Detectar ambiente
python build/detect_environment.py

# Build com CMake
mkdir build && cd build
cmake -DUSE_CUDA=ON ..
cmake --build . --config Release
```

**Verificar instalação CUDA:**
```bash
nvcc --version
nvidia-smi
```

### OpenCL

O projeto também suporta OpenCL para aceleração GPU cross-platform:

**Recursos OpenCL:**
- Kernel fusion para reduzir transferências de memória
- Auto-tuning de work-group sizes
- Suporte a multi-GPU
- Precisão mista FP16/BF16

**Pré-requisitos:**
1. Drivers de GPU com OpenCL 1.2+ instalado
2. NVIDIA: https://www.nvidia.com/Download/index.aspx
3. AMD: https://www.amd.com/en/support
4. Intel: https://www.intel.com/content/www/us/en/download-center/home.html

**Build com OpenCL:**
```bash
# Detectar ambiente
python build/detect_environment.py

# Build com CMake
mkdir build && cd build
cmake -DUSE_OPENCL=ON ..
cmake --build . --config Release
```

**Verificar instalação OpenCL:**
```bash
# Script de diagnóstico
python scripts/check_opencl.py
```

**Solução de problemas OpenCL:**

Se o OpenCL não for detectado:

1. **Verificar drivers:**
   - Atualize drivers da GPU
   - Reinicie o sistema após instalação

2. **Verificar OpenCL runtime:**
   ```bash
   python scripts/check_opencl.py
   ```

3. **Paths comuns do OpenCL.dll:**
   - NVIDIA: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\vXX.X\bin\OpenCL.dll`
   - AMD: `C:\Program Files\AMD\ROCm\X.X\bin\OpenCL.dll`
   - Sistema: `C:\Windows\System32\OpenCL.dll`

4. **Variáveis de ambiente:**
   - Adicionar path do OpenCL ao PATH do sistema
   - Ex: `set PATH=%PATH%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin`

### Opções de Build

| Opção | Descrição | Padrão |
|-------|-----------|--------|
| `USE_CUDA` | Habilitar suporte CUDA | ON |
| `USE_OPENCL` | Habilitar suporte OpenCL | ON |
| `CUDA_ARCHITECTURES` | Arquiteturas CUDA para build | 61;75;86 |

**Exemplos:**

```bash
# Build apenas CPU
cmake -DUSE_CUDA=OFF -DUSE_OPENCL=OFF ..

# Build apenas CUDA
cmake -DUSE_CUDA=ON -DUSE_OPENCL=OFF ..

# Build apenas OpenCL
cmake -DUSE_CUDA=OFF -DUSE_OPENCL=ON ..

# Build completo (CUDA + OpenCL)
cmake -DUSE_CUDA=ON -DUSE_OPENCL=ON ..
```

## Próximos Passos

1. **Corrigir erros de compilação** nos arquivos C++ listados acima
2. **Testar DLLs compiladas** com o Python
3. **Implementar wrappers Python** para as DLLs
4. **Adicionar testes unitários** para cada biblioteca

## Referências

- [CUDA 12.9 Documentation](https://docs.nvidia.com/cuda/archive/12.9.0/)
- [Visual Studio C++ Build Tools](https://visualstudio.microsoft.com/pt-br/downloads/#build-tools-for-visual-studio-2022)
- [CMake Documentation](https://cmake.org/documentation/)
