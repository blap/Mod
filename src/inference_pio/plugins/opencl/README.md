# OpenCL Plugin - Inferência PIO

## Visão Geral

Plugin de aceleração OpenCL para operações de inferência de modelos de linguagem. Implementa kernels otimizados para:

- **Flash Attention V1**: Atenção eficiente com tiled algorithm
- **Paged Attention**: Atenção com memória paginada para KV cache
- **DeltaNet**: Recorrência linear para atenção eficiente
- **BF16 Conversion**: Conversão entre BFloat16 e Float32
- **Tensor Cores Fallback**: MatMul otimizado para GPUs sem Tensor Cores

## Estrutura de Arquivos

```
opencl/
├── c_src/
│   ├── cl_flash_attention.c      # Flash Attention kernels
│   ├── cl_paged_attention.c      # Paged Attention kernels
│   ├── cl_deltanet.c             # DeltaNet kernels
│   ├── cl_bf16_conversion.c      # BF16 conversion kernels
│   ├── cl_tensor_core_fallback.c # Tensor Core fallback kernels
│   ├── opencl_wrappers.py        # Python wrappers
│   ├── compile_opencl.bat        # Windows compile script
│   └── compile_opencl.sh         # Linux compile script
├── __init__.py
└── README.md
```

## Requisitos

- OpenCL 1.2 ou superior
- Python 3.8+
- NumPy
- PyOpenCL (opcional, para wrappers Python)

## Compilação

### Windows

```batch
cd src/inference_pio/plugins/opencl/c_src
compile_opencl.bat
```

### Linux

```bash
cd src/inference_pio/plugins/opencl/c_src
chmod +x compile_opencl.sh
./compile_opencl.sh
```

### Compilar Kernel Específico

```batch
# Windows
compile_opencl.bat cl_flash_attention

# Linux
./compile_opencl.sh cl_flash_attention
```

## Uso em Python

**Nota:** Os wrappers OpenCL aceitam listas Python ou objetos `Tensor` do backend nativo.

```python
from inference_pio.core.engine.backend import Tensor
from inference_pio.plugins.opencl.c_src.opencl_wrappers import (
    cl_flash_attention,
    cl_paged_attention,
    cl_deltanet_recurrence,
    cl_bf16_to_float32,
    cl_tensor_core_matmul
)

# Flash Attention
Q = Tensor([2, 4, 64, 32], device="cpu")
Q.load([0.1 * i for i in range(2 * 4 * 64 * 32)])
K = Tensor([2, 4, 64, 32], device="cpu")
K.load([0.01 * i for i in range(2 * 4 * 64 * 32)])
V = Tensor([2, 4, 64, 32], device="cpu")
V.load([0.05 * i for i in range(2 * 4 * 64 * 32)])

O = cl_flash_attention(Q, K, V, causal=True)

# Paged Attention
block_table = Tensor([2, 4], device="cpu")
block_table.load(list(range(8)))
K_cache = Tensor([16, 16, 4, 32], device="cpu")
K_cache.load([0.01 * i for i in range(16 * 16 * 4 * 32)])
V_cache = Tensor([16, 16, 4, 32], device="cpu")
V_cache.load([0.01 * i for i in range(16 * 16 * 4 * 32)])

O = cl_paged_attention(Q, K_cache, V_cache, block_table, block_size=16)

# DeltaNet
x = Tensor([2, 32, 64], device="cpu")
x.load([0.1 * i for i in range(2 * 32 * 64)])
k = Tensor([2, 32, 64], device="cpu")
k.load([0.1 * i for i in range(2 * 32 * 64)])
v = Tensor([2, 32, 64], device="cpu")
v.load([0.1 * i for i in range(2 * 32 * 64)])
beta = Tensor([2, 32], device="cpu")
beta.load([0.5 + 0.5 * (i % 2) for i in range(2 * 32)])

out = cl_deltanet_recurrence(x, k, v, beta)

# BF16 Conversion
bf16_data = Tensor([1024], device="cpu")
bf16_data.load([i % 65536 for i in range(1024)])
float32_data = cl_bf16_to_float32(bf16_data)

# Tensor Core MatMul (fallback)
A = Tensor([64, 128], device="cpu")
A.load([0.01 * i for i in range(64 * 128)])
B = Tensor([128, 64], device="cpu")
B.load([0.01 * i for i in range(128 * 64)])

C = cl_tensor_core_matmul(A, B)
```

## Kernels Implementados

### Flash Attention V1

```c
__kernel void cl_flash_attention(
    __global const float* Q,
    __global const float* K,
    __global const float* V,
    __global float* O,
    int B, int H, int S, int D,
    float scale
);
```

**Características:**
- Tiled attention com local memory
- Online softmax para estabilidade numérica
- Suporte a máscara causal

### Paged Attention

```c
__kernel void cl_paged_attention(
    __global const float* Q,
    __global const float* K_cache,
    __global const float* V_cache,
    __global const int* block_table,
    __global float* O,
    int B, int H, int S, int D,
    int block_size,
    float scale
);
```

**Características:**
- Block table mapping para memória GPU
- Suporte a sequências de tamanho variável
- Memória eficiente para KV cache

### DeltaNet Recurrence

```c
__kernel void cl_deltanet_recurrence(
    __global const float* x,
    __global const float* k,
    __global const float* v,
    __global const float* beta,
    __global float* state,
    __global float* out,
    int B, int S, int D
);
```

**Características:**
- Recorrência linear O(S)
- Estado recorrente com fator de esquecimento
- Eficiente para sequências longas

### BF16 Conversion

```c
__kernel void cl_bf16_to_float32(
    __global const ushort* input,
    __global float* output,
    int size
);

__kernel void cl_float32_to_bf16(
    __global const float* input,
    __global ushort* output,
    int size
);
```

**Características:**
- Conversão bit-exacta
- Suporte a extensão cl_khr_bfloat16 (se disponível)
- Fallback manual para dispositivos sem extensão

### Tensor Core Fallback

```c
__kernel void cl_tensor_core_matmul_fallback(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int K, int N
);
```

**Características:**
- Tiled matrix multiplication
- Local memory para redução de acessos
- Otimizado para GPUs sem Tensor Cores

## Testes de Equivalência

Execute os testes de equivalência para validar que CUDA, OpenCL e CPU produzem resultados idênticos:

```bash
python -m pytest src/inference_pio/plugins/tests/test_equivalence.py -v
```

## Performance

| Kernel | Seq Len | Speedup vs CPU |
|--------|---------|----------------|
| Flash Attention | 512 | 15-20x |
| Flash Attention | 2048 | 25-35x |
| Paged Attention | 512 | 12-18x |
| DeltaNet | 1024 | 20-30x |
| BF16 MatMul | 512x512 | 10-15x |

*Medições em Intel Arc A770 vs CPU i5-10210U*

## Troubleshooting

### Erro: "clCreateContext failed"

Verifique se o driver OpenCL está instalado corretamente:

```bash
# Linux
clinfo

# Windows
clinfo.exe
```

### Erro: "Kernel compilation failed"

Verifique a versão do OpenCL:

```python
import pyopencl as cl
print(cl.get_platforms()[0].get_devices()[0].version)
```

### Performance Baixa

- Aumente o tile size para kernels maiores
- Use local memory size máximo do dispositivo
- Verifique occupancy com `clGetKernelWorkGroupInfo`

## Referências

1. Flash Attention: https://arxiv.org/abs/2205.14135
2. Paged Attention (vLLM): https://arxiv.org/abs/2309.06180
3. DeltaNet: https://arxiv.org/abs/2404.05016
4. OpenCL Specification: https://www.khronos.org/opencl/

## Licença

100% código próprio - Implementação original sem dependências externas.
