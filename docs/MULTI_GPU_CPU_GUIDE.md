# Multi-GPU e CPU Multi-Core - Guia de Uso

## Hardware Detectado

### Seu Sistema:
```
CPU: Intel Core i5-10210U (4 cores / 8 threads) @ 2.1GHz
GPU 1: NVIDIA GeForce MX330 (2GB VRAM, sm_61)
GPU 2: Intel UHD Graphics (compartilhada)
```

## Vale a Pena Usar Multi-GPU?

### ✅ **SIM, mas com ressalvas:**

#### Quando vale a pena:
1. **Modelos Grandes (>7B parâmetros)** - Dividir camadas entre GPUs
2. **Batch Processing** - Cada GPU processa um batch diferente
3. **Pipeline Parallelism** - CPU + GPU trabalhando juntos

#### Quando NÃO vale:
1. **Modelos Pequenos (<3B)** - Overhead > benefício
2. **Transferência PCIe** - Pode ser gargalo
3. **Memória Limitada** - MX330 tem apenas 2GB

## Configuração Recomendada para Qwen3-VL-2B

### Opção 1: **GPU NVIDIA + CPU (Recomendado)**
```python
# Configurar para usar MX330 + CPU
config = {
    'gpu_layers': 14,  # Metade das camadas na GPU
    'cpu_threads': 8,   # Todos os threads da CPU
    'use_heterogeneous': True
}
```

**Vantagens:**
- ✅ MX330 processa camadas pesadas (attention)
- ✅ CPU processa camadas leves (embedding, lm_head)
- ✅ 8 threads CPU = paralelismo máximo
- ✅ TPS estimado: 25-40 tokens/sec

### Opção 2: **Somente GPU NVIDIA**
```python
config = {
    'gpu_layers': 28,  # Todas as camadas na GPU
    'cpu_threads': 4,   # Apenas para I/O
    'use_heterogeneous': False
}
```

**Vantagens:**
- ✅ Sem overhead de transferência
- ✅ Mais simples
- ✅ TPS estimado: 20-35 tokens/sec

### Opção 3: **Somente CPU (8 threads)**
```python
config = {
    'gpu_layers': 0,   # Nada na GPU
    'cpu_threads': 8,  # Todos os threads
    'use_openmp': True
}
```

**Vantagens:**
- ✅ Sem limitação de VRAM (2GB)
- ✅ Usa todos 8 threads
- ✅ TPS estimado: 8-15 tokens/sec

## Como Implementar

### 1. Habilitar OpenMP (CPU Multi-Core)

No CMakeLists.txt:
```cmake
find_package(OpenMP REQUIRED)
target_link_libraries(your_target PRIVATE OpenMP::OpenMP_CXX)
```

No código C++:
```cpp
#include <omp.h>

void parallel_tensor_op(float* data, int size) {
    #pragma omp parallel for num_threads(8)
    for (int i = 0; i < size; i++) {
        data[i] *= 2.0f;
    }
}
```

### 2. Habilitar Multi-GPU (NVIDIA + Intel)

#### Via CUDA + OpenCL:
```cpp
// Detectar dispositivos
detect_cuda_device();    // NVIDIA MX330
detect_opencl_device();  // Intel UHD Graphics

// Setup heterogeneous pipeline
setup_heterogeneous_pipeline(
    mid_layer = 14,           // Dividir no meio
    total_layers = 28,
    cuda_device_id = 0,       // NVIDIA
    opencl_device_id = 0,     // Intel
    buffer_size = 100MB
);
```

#### Via CUDA Multi-Stream:
```cpp
// Criar streams para cada GPU
cudaStream_t stream_nvidia, stream_intel;
cudaStreamCreate(&stream_nvidia);
cudaStreamCreate(&stream_intel);

// Executar em paralelo
kernel<<<blocks, threads, 0, stream_nvidia>>>(...);
kernel<<<blocks, threads, 0, stream_intel>>>(...);
```

### 3. Python - Configurar Uso de Todos Núcleos

```python
import os
os.environ['OMP_NUM_THREADS'] = '8'  # Todos os threads
os.environ['MKL_NUM_THREADS'] = '8'  # Se usar MKL

from inference_pio.plugins.common import (
    multi_gpu_loader,
    pipeline_heterogeneous
)

# Detectar GPUs
gpu_count = multi_gpu_loader.get_gpu_count()
print(f"GPUs detectadas: {gpu_count}")

# Setup heterogeneous
if pipeline_heterogeneous:
    pipeline_heterogeneous.setup_heterogeneous_pipeline(
        mid_layer=14,
        total_layers=28,
        cuda_device_id=0,
        opencl_device_id=0,
        buffer_size=1024*1024*100
    )
```

## Benchmarks Esperados

| Configuração | TPS | VRAM Uso | CPU Uso |
|--------------|-----|----------|---------|
| **NVIDIA + CPU (8T)** | 25-40 | 1.5GB | 100% |
| **NVIDIA Somente** | 20-35 | 2.0GB | 20% |
| **CPU (8T) Somente** | 8-15 | 0GB | 100% |
| **CPU (1T) Somente** | 2-4 | 0GB | 12% |

## Recomendação Final

### Para Qwen3-VL-2B (2B parâmetros):

**🏆 MELHOR: NVIDIA MX330 + CPU (8 threads)**
```python
config = {
    'device': 'heterogeneous',
    'gpu_layers': 14,      # Camadas 0-13 na GPU
    'cpu_layers': 14,      # Camadas 14-27 na CPU
    'cpu_threads': 8,      # Todos os threads
    'batch_size': 1
}
```

**Por quê:**
- MX330 tem apenas 2GB VRAM
- 2B parâmetros = ~4GB em FP16
- Dividindo: 2GB GPU + 2GB CPU
- TPS: 25-40 tokens/sec

### Para Modelos Maiores (7B+):

**🏆 MELHOR: CPU (8 threads) Somente**
```python
config = {
    'device': 'cpu',
    'cpu_threads': 8,
    'quantization': 'q4_k_m'  # Reduzir para 4-bit
}
```

**Por quê:**
- 7B não cabe em 2GB VRAM
- CPU tem acesso a RAM completa
- Quantização Q4 = ~4GB RAM
- TPS: 5-10 tokens/sec

## Monitoramento

### Verificar uso em tempo real:
```bash
# NVIDIA GPU
nvidia-smi -l 1

# Intel GPU
intel_gpu_top

# CPU
taskset -cp <pid>
```

### Python:
```python
import psutil
import pynvml

# CPU
cpu_percent = psutil.cpu_percent(percpu=True)
print(f"CPU: {cpu_percent}")

# NVIDIA
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)
gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle)
print(f"GPU: {gpu_util.gpu}%")
```

## Conclusão

**✅ SIM, vale a pena usar:**
1. **NVIDIA MX330** para camadas pesadas
2. **CPU 8 threads** para camadas leves + I/O
3. **OpenMP** para paralelismo CPU

**❌ NÃO vale:**
1. Intel UHD Graphics (muito fraca)
2. Multi-GPU puro (overhead > benefício)

**Configuração ideal:** Heterogeneous CPU+GPU com 14 camadas em cada.
