# Otimizações de Memória para Qwen3-VL-2B

## Visão Geral

Este módulo implementa otimizações avançadas de memória em C++ para o modelo Qwen3-VL-2B, permitindo inferência eficiente em dispositivos com recursos limitados.

## Arquitetura

```
┌─────────────────────────────────────────────────────────────────┐
│                    OptimizedQwen3VL2BModel                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  CPU Offload     │  │  Activation      │  │  Layer-wise  │  │
│  │  Manager         │  │  Checkpoint      │  │  Executor    │  │
│  │                  │  │                  │  │              │  │
│  │  - GPU↔CPU       │  │  - Save/Restore  │  │  - Layer-by- │  │
│  │  - LRU Cache     │  │  - Release       │  │    Layer     │  │
│  │  - Statistics    │  │  - Statistics    │  │  - Disk      │  │
│  └──────────────────┘  └──────────────────┘  └──────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Dynamic Memory Manager                       │   │
│  │                                                           │   │
│  │  - Memory Pressure Monitoring (NORMAL/HIGH/CRITICAL)     │   │
│  │  - Priority-based Allocation (LOW/NORMAL/HIGH/CRITICAL)  │   │
│  │  - Automatic Eviction under Pressure                     │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Componentes

### 1. CPU Offloading Manager

Gerencia transferências de tensores entre GPU e CPU com cache LRU.

**Funcionalidades:**
- Transferência GPU→CPU e CPU→GPU
- Cache LRU para tensores na CPU
- Limite configurável de memória CPU
- Estatísticas de transferências

**Uso:**
```python
from inference_pio.plugins.common.cpp_optimizations_wrapper import CpuOffloadManager

# Criar gerenciador com 4GB de memória CPU
offload = CpuOffloadManager(max_cpu_memory_mb=4096)

# Offload de tensor da GPU para CPU
offload.offload_to_cpu(gpu_tensor, cpu_tensor)

# Carregar de volta para GPU
offload.load_to_gpu(cpu_tensor, gpu_tensor)

# Cache tensor com ID
offload.cache_tensor(gpu_tensor, "layer_0_weights")

# Verificar se está em cache
if offload.is_cached("layer_0_weights"):
    offload.load_from_cache(gpu_tensor, "layer_0_weights")

# Estatísticas
stats = offload.get_stats()
print(f"Cache hits: {stats.cache_hits}")
print(f"CPU memory: {stats.current_cpu_memory / 1024 / 1024:.1f}MB")
```

### 2. Activation Checkpoint

Sistema de checkpointing de activations para reduzir uso de memória.

**Funcionalidades:**
- Salvar activations intermediárias
- Recuperar activations do checkpoint
- Liberar checkpoints para liberar memória
- Forward com checkpointing automático

**Uso:**
```python
from inference_pio.plugins.common.cpp_optimizations_wrapper import ActivationCheckpoint

# Criar checkpoint
checkpoint = ActivationCheckpoint()

# Salvar activation
checkpoint.save("layer_0_output", tensor)

# Recuperar activation
recovered = checkpoint.get("layer_0_output")

# Liberar memória (mantém metadados)
checkpoint.release("layer_0_output")

# Checkpointed forward
def forward_fn(x):
    return model_layer(x)

output = checkpoint.checkpointed_forward(
    forward_fn,
    input_tensor,
    "layer_0",
    should_save=True
)

# Estatísticas
stats = checkpoint.get_stats()
print(f"Active checkpoints: {stats.active_checkpoints}")
print(f"Memory usage: {stats.total_memory_bytes / 1024 / 1024:.1f}MB")
```

### 3. Layer-wise Executor

Executa modelo camada por camada, carregando/descarregando pesos do disco.

**Funcionalidades:**
- Executar forward de uma única camada
- Carregar camada do disco (mmap)
- Salvar camada em disco
- Executar forward completo (layer-by-layer)

**Uso:**
```python
from inference_pio.plugins.common.cpp_optimizations_wrapper import LayerwiseExecutor

# Criar executor com diretório de cache
executor = LayerwiseExecutor(cache_dir="./layer_cache")

# Executar forward layer-by-layer
output = executor.execute_layerwise(input_ids, layers)

# Estatísticas
stats = executor.get_stats()
print(f"Disk loads: {stats.disk_loads}")
print(f"Cache hits: {stats.cache_hits}")
```

### 4. Dynamic Memory Manager

Gerenciamento dinâmico de memória com monitoramento de pressão.

**Funcionalidades:**
- Verificar pressão de memória (NORMAL, HIGH, CRITICAL, SEVERE)
- Alocar tensor com prioridade (LOW, NORMAL, HIGH, CRITICAL)
- Liberar tensor com atualização de estatísticas
- Configurar limites de RAM e GPU

**Níveis de Pressão:**
| Nível | Uso | Ação |
|-------|-----|------|
| NORMAL | < 80% | Forward padrão |
| HIGH | 80-90% | Ativar checkpointing |
| CRITICAL | 90-95% | Ativar CPU offloading |
| SEVERE | > 95% | Usar layer-wise execution |

**Prioridades de Alocação:**
| Prioridade | Comportamento |
|------------|---------------|
| LOW | Primeiro a ser liberado sob pressão |
| NORMAL | Prioridade padrão |
| HIGH | Só liberado sob pressão severa |
| CRITICAL | Nunca liberado automaticamente |

**Uso:**
```python
from inference_pio.plugins.common.cpp_optimizations_wrapper import (
    DynamicMemoryManager,
    MemoryPressure,
    AllocationPriority
)

# Criar gerenciador com 8GB RAM e 4GB GPU
mem_mgr = DynamicMemoryManager(max_ram_mb=8192, max_gpu_mb=4096)

# Verificar pressão
pressure = mem_mgr.check_pressure()

if pressure == MemoryPressure.CRITICAL:
    # Liberar tensores de baixa prioridade
    mem_mgr.free_low_priority()

# Alocar tensor com prioridade
tensor = mem_mgr.allocate_tensor(
    shape=[1, 768],
    priority=AllocationPriority.HIGH,
    device_id=-1  # CPU
)

# Liberar tensor
mem_mgr.free_tensor(tensor)

# Estatísticas
stats = mem_mgr.get_stats()
print(f"RAM usage: {stats.ram_usage_percent:.1f}%")
print(f"GPU usage: {stats.gpu_usage_percent:.1f}%")
print(f"Pressure: {stats.current_pressure}")
```

## Modelo Otimizado

O `OptimizedQwen3VL2BModel` integra todos os gerenciadores e seleciona automaticamente a melhor estratégia baseada na pressão de memória.

### Criação

```python
from inference_pio.models.qwen3_vl_2b.model_optimized import (
    OptimizedQwen3VL2BModel,
    OptimizationConfig
)
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

# Configuração padrão
config = Qwen3VL2BConfig()
model = OptimizedQwen3VL2BModel(
    config,
    device='cpu',
    use_optimizations=True,
    max_ram_mb=8192
)

# Configuração customizada
opt_config = OptimizationConfig(
    use_cpu_offloading=True,
    use_activation_checkpointing=True,
    use_layerwise_execution=True,
    use_dynamic_memory=True,
    max_cpu_memory_mb=4096,
    max_ram_mb=8192,
    max_gpu_mb=4096,
    checkpoint_interval=2,  # Checkpoint a cada 2 camadas
    layer_cache_dir="./layer_cache",
    auto_optimize=True  # Seleção automática de estratégia
)

model = OptimizedQwen3VL2BModel(
    config,
    device='cpu',
    optimization_config=opt_config
)
```

### Forward Automático

```python
# O sistema seleciona automaticamente a melhor estratégia
outputs = model(input_ids)

# Verificar estatísticas
model.print_stats()

# Limpar caches
model.clear_cache()
```

### Estratégias de Execução

O modelo seleciona automaticamente a estratégia baseada na pressão de memória:

```python
strategy = model._select_execution_strategy()
# Retorna: 'standard', 'checkpointing', 'offloading', ou 'layerwise'
```

## Build

### Pré-requisitos

- CMake 3.20+
- C++17 compiler (MSVC, GCC, Clang)
- OpenMP (opcional, para paralelismo CPU)
- CUDA (opcional, para transferência GPU)

### Compilação

```bash
# Windows (Visual Studio)
mkdir build && cd build
cmake -G "Visual Studio 17 2022" ..
cmake --build . --config Release

# Linux (GCC)
mkdir build && cd build
cmake ..
make -j$(nproc)

# Windows (MinGW)
mkdir build && cd build
cmake -G "MinGW Makefiles" ..
cmake --build . --config Release
```

### Bibliotecas Geradas

| Biblioteca | Descrição |
|------------|-----------|
| `cpu_offload_manager.dll` | Gerenciamento de offloading GPU↔CPU |
| `activation_checkpoint.dll` | Checkpointing de activations |
| `layerwise_executor.dll` | Execução layer-by-layer |
| `memory_manager.dll` | Gerenciamento dinâmico de memória |

## Testes

### Executar Testes

```bash
# Todos os testes
python test_optimizations_cpp.py

# Com verbose
python test_optimizations_cpp.py -v

# Teste específico
python test_optimizations_cpp.py TestCpuOffloadManager
```

### Cobertura de Testes

- [x] CPU Offloading Manager
  - [x] Criação e destruição
  - [x] Cache de tensores
  - [x] Evição LRU
  - [x] Estatísticas
- [x] Activation Checkpoint
  - [x] Save/Get/Release
  - [x] Estatísticas
  - [x] Memory usage tracking
- [x] Layer-wise Executor
  - [x] Criação
  - [x] Estatísticas
- [x] Dynamic Memory Manager
  - [x] Alocação com prioridade
  - [x] Pressão de memória
  - [x] Free low priority
  - [x] Lock/Unlock tensor

## Exemplo Completo

```python
from inference_pio.models.qwen3_vl_2b.model_optimized import OptimizedQwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

# Criar modelo com otimizações
config = Qwen3VL2BConfig()
model = OptimizedQwen3VL2BModel(
    config,
    device='cpu',
    use_optimizations=True,
    max_ram_mb=8192  # Limite de 8GB RAM
)

# Forward automático com otimizações
from inference_pio.core.engine.backend import Tensor
input_ids = Tensor([1, 16])
input_ids.load([float(x) for x in range(16)])

# Sistema escolhe automaticamente a melhor estratégia
outputs = model(input_ids)
print(f"Logits shape: {outputs.logits.shape}")

# Verificar estatísticas
print(f"Memory stats: {model.memory_manager.get_stats()}")
print(f"Offload stats: {model.offload_manager.get_stats()}")

# Imprimir relatório completo
model.print_stats()
```

## Performance

### Economia de Memória

| Otimização | Economia Típica |
|------------|-----------------|
| CPU Offloading | 50-70% GPU memory |
| Activation Checkpoint | 40-60% RAM |
| Layer-wise Execution | 80-90% RAM |
| Dynamic Memory Manager | Automático |

### Overhead

| Otimização | Overhead |
|------------|----------|
| CPU Offloading | 5-10% (transferência) |
| Activation Checkpoint | 10-20% (recomputation) |
| Layer-wise Execution | 20-30% (disk I/O) |

## Troubleshooting

### Problemas Comuns

**Bibliotecas não carregam:**
```python
# Verificar se bibliotecas foram compiladas
import os
lib_path = "src/inference_pio/plugins/common"
print(os.listdir(lib_path))
# Deve incluir: cpu_offload_manager.dll, etc.
```

**Memória insuficiente:**
```python
# Reduzir limites
model = OptimizedQwen3VL2BModel(
    config,
    max_ram_mb=4096,  # Reduzir para 4GB
    optimization_config=OptimizationConfig(
        max_cpu_memory_mb=2048
    )
)
```

**Performance lenta:**
```python
# Desativar otimizações se memória suficiente
model = OptimizedQwen3VL2BModel(
    config,
    use_optimizations=False  # Usar forward padrão
)
```

## API Reference

### Classes Principais

- `CpuOffloadManager` - Gerenciamento de offloading GPU↔CPU
- `ActivationCheckpoint` - Checkpointing de activations
- `LayerwiseExecutor` - Execução layer-by-layer
- `DynamicMemoryManager` - Gerenciamento dinâmico de memória
- `OptimizedQwen3VL2BModel` - Modelo otimizado
- `OptimizationConfig` - Configuração de otimizações

### Enums

- `MemoryPressure` - NORMAL, HIGH, CRITICAL, SEVERE
- `AllocationPriority` - LOW, NORMAL, HIGH, CRITICAL

### Data Classes

- `OffloadStats` - Estatísticas de offloading
- `CheckpointStats` - Estatísticas de checkpoint
- `ExecutorStats` - Estatísticas de executor
- `MemoryStats` - Estatísticas de memória

## Contribuição

1. Fork o repositório
2. Crie branch para feature (`git checkout -b feature/otimizacao`)
3. Commit mudanças (`git commit -m 'Add otimização'`)
4. Push para branch (`git push origin feature/otimizacao`)
5. Open Pull Request

## Licença

Apache License 2.0

## Autores

- Inference PIO Team

## Data

2026-03-06
