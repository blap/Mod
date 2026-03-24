# Inference-PIO

Inference-PIO is a modular, high-performance inference engine for Large Language Models (LLMs) and Vision-Language Models (VLMs). It features a plugin-based architecture for both hardware backends (CPU, CUDA, OpenCL) and model architectures, implemented via a custom C/C++ backend.

**Key Highlight: 100% Python Standard Library - Zero External Dependencies!**

## Key Features

*   **Modular Architecture:** Everything is a plugin. Add new models or hardware support without modifying the core engine.
*   **Custom C/C++ Backend:** High-performance tensor operations implemented in C (CPU) and CUDA/OpenCL (GPU).
*   **Zero External Dependencies:** Core functionality uses only Python standard library - no torch, numpy, or transformers required!
*   **Cross-Platform Build System:**
    *   **Universal Build:** `build_ops.py` auto-detects host OS and available compilers (GCC, MSVC, MinGW, WSL).
    *   **Cross-Compilation:** Build Windows DLLs from Linux (via MinGW) and Linux `.so` from Windows (via WSL).
    *   **Wheel Support:** Package everything into a `.whl` for easy distribution.
*   **Memory Efficiency:**
    *   **Safetensors Context:** Low-memory footprint loading using `mmap` and streaming.
    *   **Unified Memory Manager:** Tracks allocations across devices.
    *   **Flash Attention & Paged Attention:** Optimized attention kernels.
*   **Hybrid Scheduling:** Dynamic offloading between CPU and GPU based on workload and VRAM availability.
*   **Hardware Support:**
    *   **CPU:** Optimized AVX2/AVX512 kernels, OpenMP multithreading.
    *   **NVIDIA GPU:** CUDA kernels with FP16/Int8 support.
    *   **AMD/Intel GPU:** OpenCL kernels via dynamic driver loading.

## Quick Start - Qwen3VLGenerator (NOVA API)

A maneira mais simples de usar o Qwen3-VL-2B com todas otimizações:

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Inicializar (todas otimizações automáticas)
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='auto'  # Auto-detect GPU/CPU
)

# Gerar texto
output = generator.generate("Once upon a time", max_new_tokens=100)
print(output)

# Gerar em batch
outputs = generator.generate_batch(
    ["Prompt 1", "Prompt 2", "Prompt 3"],
    max_new_tokens=50
)
for i, out in enumerate(outputs):
    print(f"Output {i}: {out}")
```

### O que está incluído automaticamente:

- ✅ C++ MLP (2-3x speedup)
- ✅ C++ Attention (2-3x speedup)
- ✅ KV Cache Manager (2-3x speedup)
- ✅ Token Cache (1.2-1.5x speedup)
- ✅ Speculative Decoding (2-3x speedup)
- ✅ Continuous Batching (5x throughput)
- ✅ Memory Guardian (proteção dinâmica)

### Configuração Automática por Hardware:

| Hardware | RAM+VRAM | Batch Size | Speculative K |
|----------|----------|------------|---------------|
| Baixo    | 2-4GB    | 1          | 2             |
| Médio    | 4-8GB    | 8          | 4             |
| Alto     | 8GB+     | 16         | 6             |

O `Qwen3VLGenerator` detecta seu hardware e configura automaticamente.

## Project Structure

```
inference-pio/
├── src/inference_pio/           # Main source code
│   ├── core/                    # Core engine components
│   │   ├── engine/              # Backend engine (Tensor, memory management)
│   │   ├── model_loader/        # Model loading utilities
│   │   ├── parallelism/         # Parallel processing utilities
│   │   └── tools/               # Development tools
│   ├── models/                  # Model plugins
│   │   ├── qwen3_vl_2b/         # Qwen3-VL-2B vision-language model
│   │   │   ├── tests/           # Unit & integration tests
│   │   │   │   ├── unit/        # Unit tests
│   │   │   │   ├── integration/ # Integration tests
│   │   │   │   └── performance/ # Performance benchmarks
│   │   │   ├── benchmarks/      # Model benchmarks
│   │   │   └── utils/           # Model utilities
│   │   └── qwen3_0_6b/          # Qwen3-0.6B language model
│   ├── plugins/                 # Hardware backend plugins
│   │   ├── common/              # Common C++ wrappers
│   │   ├── cuda/                # CUDA GPU backend
│   │   └── cpu/                 # CPU backend
│   └── utils/                   # General utilities
├── tests/                       # [DEPRECATED] Legacy tests - use model-specific tests
├── benchmarks/                  # [DEPRECATED] Legacy benchmarks - use model-specific benchmarks
├── docs/                        # Documentation
├── examples/                    # Usage examples
├── .github/workflows/           # CI/CD workflows
└── build/                       # Build artifacts
```

## Installation & Build

### 1. Clone the repository
```bash
git clone https://github.com/your-org/inference-pio.git
cd inference-pio
```

### 2. No Dependencies Required!
The core engine uses only Python standard library. No `pip install` needed for basic functionality.

**Optional:** For OpenCL GPU support:
```bash
pip install pyopencl
```

**Optional:** For image processing:
```bash
pip install Pillow
```

### 3. Build the Backend

Inference-PIO uses a custom build script `build_ops.py` that handles compilation for CPU, CUDA, and OpenCL backends.

#### Native Build (Linux or Windows)
Run the following command to build for your current OS:
```bash
python3 build_ops.py
```
*   **Linux:** Requires `gcc`. builds `.so` files.
*   **Windows:** Requires `cl` (MSVC) or `gcc` (MinGW). Builds `.dll` files.

#### Cross-Compilation

**Building Windows Artifacts on Linux:**
Install MinGW-w64 (`sudo apt install mingw-w64`) and run:
```bash
python3 build_ops.py
```
The script will automatically detect `x86_64-w64-mingw32-gcc` and build Windows DLLs alongside native Linux binaries.

**Building Linux Artifacts on Windows:**
Ensure you have WSL (Windows Subsystem for Linux) installed and `gcc` available inside it (`wsl gcc --version`). Run:
```bash
python build_ops.py
```
The script will detect `wsl` and invoke GCC inside the Linux environment to build `.so` files, saving them to the Windows filesystem.

### 4. Create a Wheel Package
To create a distributable Python wheel containing all compiled artifacts:
```bash
pip install setuptools wheel
python3 setup.py bdist_wheel
```
The resulting `.whl` file will be in `dist/` and can be installed via `pip install dist/inference-pio-*.whl`.

## Usage

### Running a Model

```bash
# Example: Run Qwen3-0.6B Benchmark
python3 src/inference_pio/models/qwen3_0_6b/benchmarks/benchmark_inference.py

# Example: Run Qwen3-VL-2B Benchmark
python3 src/inference_pio/models/qwen3_vl_2b/benchmarks/benchmark_inference.py
```

### Running Examples

```bash
# Qwen3VLGenerator example
python examples/qwen3vl_generator_example.py
```

## Running Tests

Tests are organized per model plugin. Use pytest or unittest:

### Qwen3-VL-2B Tests

```bash
# Run all tests for Qwen3-VL-2B
cd src/inference_pio/models/qwen3_vl_2b

# Unit tests
python -m pytest tests/unit/ -v --tb=short

# Integration tests
python -m pytest tests/integration/ -v --tb=short

# Performance tests
python -m pytest tests/performance/ -v --tb=short

# Using unittest (alternative)
python -m unittest discover -s tests/unit/ -v
```

### Qwen3-0.6B Tests

```bash
cd src/inference_pio/models/qwen3_0_6b

# Run all tests
python -m pytest tests/ -v --tb=short
```

### Test Coverage

```bash
# Run tests with coverage
python -m pytest src/inference_pio/models/qwen3_vl_2b/tests/ --cov=src/inference_pio/models/qwen3_vl_2b --cov-report=html
```

## Documentation & Guides

Learn how to extend Inference-PIO:

*   [**Creating Model Plugins**](docs/GUIDE_MODEL_PLUGINS.md): How to add support for new LLM/VLM architectures.
*   [**Creating CPU Plugins**](docs/GUIDE_CPU_PLUGINS.md): How to implement optimized CPU backends.
*   [**Creating GPU Plugins**](docs/GUIDE_GPU_PLUGINS.md): How to implement CUDA or OpenCL backends.
*   [**Qwen3VLGenerator Guide**](docs/QWEN3VL_GENERATOR_GUIDE.md): Complete guide for the Qwen3VLGenerator API.

## Model-Specific Documentation

*   [**Qwen3-VL-2B**](src/inference_pio/models/qwen3_vl_2b/README.md): Vision-language model with multimodal capabilities.
*   [**Qwen3-0.6B**](src/inference_pio/models/qwen3_0_6b/README.md): Lightweight language model.

## Architecture Comparison

| Feature | Traditional (torch) | Inference-PIO |
|---------|---------------------|---------------|
| Dependencies | torch, numpy, transformers | Python stdlib only |
| Install size | ~2GB | ~50MB |
| Memory footprint | High | Optimized |
| Hardware support | CUDA only | CPU + CUDA + OpenCL |
| Build system | pip install | Custom build_ops.py |

## GPU Activation

O projeto suporta aceleração GPU via CUDA com detecção automática e fallback para CPU.

### Validação GPU

```bash
# Validação rápida (hardware e DLLs)
python validate_gpu_quick.py

# Validação completa (com geração)
python validate_gpu_activation.py
```

### Requisitos GPU

- **GPU NVIDIA:** Compute Capability >= 5.0
- **VRAM:** > 500 MB livres
- **CUDA Toolkit:** v12.9 (ou compatível)
- **DLLs:** 5 DLLs CUDA compiladas

### Distribuição Automática

- **Layers 0-10:** Executam na GPU (CUDA kernels)
- **Layers 11-23:** Executam na CPU (fallback)
- **Threshold VRAM:** 512 MB mínimos

### Logs de Execução

```
[LAYER 0] GPU DETECTED: 1969 MB VRAM free
[LAYER 0] Using GPU execution
[LAYER 0] CUDA attention kernel loaded
[LAYER 0] CUDA RMSNorm kernel loaded
[LAYER 0] COMPLETA em 0.023s (GPU)
...
[LAYER 11] Using CPU execution
```

### Troubleshooting

**GPU não detectada:**
```bash
# Verificar CUDA runtime
nvidia-smi

# Verificar DLLs
dir src\inference_pio\plugins\cuda\*.dll
```

**VRAM insuficiente:**
- Reduzir batch size
- Usar `device='cpu'` forçar CPU
- Fechar outras aplicações GPU

---

## CI/CD

This project uses GitHub Actions for continuous integration:

- **Test Job**: Runs unit and integration tests on Ubuntu and Windows
- **Build Job**: Builds backend libraries and creates wheel packages

Tests run automatically on push and pull requests to `main` and `develop` branches.

## License

MIT License - See LICENSE file for details.

## Estrutura do Projeto

```
Mod/
├── src/inference_pio/   # Código fonte principal
│   ├── common/          # Utilitários compartilhados
│   ├── core/            # Engine principal
│   ├── models/          # Implementações de modelos
│   └── plugins/         # Plugins C++/CUDA
│       ├── common/      # Código nativo compartilhado
│       ├── cpu/         # Plugins CPU
│       ├── cuda/        # Plugins CUDA
│       └── opencl/      # Plugins OpenCL
├── tests/               # Todos os testes
│   ├── core/
│   ├── models/
│   └── plugins/
├── benchmarks/          # Benchmarks de performance
├── scripts/             # Scripts utilitários
├── build/               # Arquivos compilados
│   ├── bin/            # DLLs/SOs
│   ├── lib/            # LIBs/a
│   └── obj/            # OBJs/o
└── docs/               # Documentação
```

## Scripts de Automação

O projeto inclui scripts para automação de tarefas:

```bash
# Consolidar diretórios e binários
python scripts/consolidate_dirs.py

# Padronizar nomes
python scripts/standardize_names.py

# Correções manuais
python scripts/fix_manual_corrections.py
```
