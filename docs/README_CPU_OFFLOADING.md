# CPU Offloading + Activation Checkpointing

## Visão Geral

CPU Offloading + Activation Checkpointing é uma estratégia combinada de otimização de memória que permite rodar modelos grandes em GPUs com VRAM limitada (como a MX330 de 2GB). Esta técnica transfere pesos e ativações entre GPU e CPU dinamicamente, mantendo o uso de memória dentro dos limites disponíveis.

## Como Funciona

### Arquitetura

```
┌──────────────────────────────────────────────────────────────┐
│                    GPU (2GB VRAM)                             │
├──────────────────────────────────────────────────────────────┤
│  [Active Layer]  [Activations]  [Output Buffer]              │
│       ↓                ↓                  ↓                   │
│  ┌─────────┐   ┌─────────────┐   ┌──────────────┐           │
│  │ Weights │   │ Checkpoints │   │ Temporários  │           │
│  └─────────┘   └─────────────┘   └──────────────┘           │
└──────────────────────────────────────────────────────────────┘
                          ↕ PCIe Transfer
┌──────────────────────────────────────────────────────────────┐
│                    CPU (8GB RAM)                              │
├──────────────────────────────────────────────────────────────┤
│  [Cached Weights]  [Offloaded Activations]  [Layer Buffer]   │
│       ↓                    ↓                    ↓             │
│  ┌──────────────┐  ┌────────────────┐  ┌──────────────┐     │
│  │ Layers 0-27  │  │ Checkpoint N-1 │  │ Next Layers  │     │
│  └──────────────┘  └────────────────┘  └──────────────┘     │
└──────────────────────────────────────────────────────────────┘
```

### Estratégias de Otimização

| Estratégia | Descrição | Benefício |
|------------|-----------|-----------|
| **CPU Offloading** | Transfere pesos GPU→CPU após uso | Reduz VRAM de 4.3GB para ~150MB |
| **Activation Checkpointing** | Salva ativações a cada N camadas | Reduz memória de ativações em ~75% |
| **Dynamic Memory** | Gerencia pressão de memória automaticamente | Previne OOM errors |
| **Auto-Configure** | Detecta hardware e configura limites ótimos | Maximiza performance |

### Fluxo de Execução

1. **Embedding**: Input IDs → Embeddings (GPU)
2. **Layer Loop** (para cada camada):
   - Load pesos da CPU (se necessário)
   - Forward pass na GPU
   - Checkpoint de ativações (a cada N camadas)
   - Offload pesos para CPU
3. **Final Norm**: Normalização (GPU)
4. **LM Head**: Logits (GPU)

## Uso

### Python

```python
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.models.qwen3_vl_2b.model_optimized import OptimizedQwen3VL2BModel

# Criar configuração
config = Qwen3VL2BConfig()

# Criar modelo com CPU offloading + checkpointing
model = OptimizedQwen3VL2BModel(
    config,
    device='cuda:0',  # GPU
    use_optimizations=True,
    optimization_config={
        'use_cpu_offloading': True,
        'use_activation_checkpointing': True,
        'use_layerwise_execution': False,
        'use_dynamic_memory': True,
        'checkpoint_interval': 2,  # Checkpoint a cada 2 camadas
        'max_cpu_memory_mb': 4096,  # 4GB CPU cache
        'max_ram_mb': 8192,  # 8GB RAM
        'max_gpu_mb': 1800,  # 1.8GB VRAM (90% de 2GB)
        'auto_optimize': True
    }
)

# Forward pass automático com otimizações
outputs = model(input_ids)

# Ver estatísticas
model.print_stats()
```

### Configuração Automática

```bash
# Analisar hardware e gerar configuração ótima
python scripts/config_qwen3vl.py

# Output: config/qwen3vl_optimized_config.json
```

### Scripts de Teste

```bash
# Testar com GPU MX330 (2GB VRAM)
python test_gpu_mx330.py

# Testar com modelo real (4.3GB)
python test_layerwise_real_model.py
```

## APIs

### C++ API

#### CPU Offload Manager

```c
// Criar gerenciador com limite de memória CPU
CpuOffloadManager* cpu_offload_manager_create(size_t max_cpu_memory_bytes);

// Destruir gerenciador
void cpu_offload_manager_destroy(CpuOffloadManager* manager);

// Offload tensor GPU→CPU
int cpu_offload_manager_offload_to_cpu(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    Tensor* cpu_tensor
);

// Load tensor CPU→GPU
int cpu_offload_manager_load_to_gpu(
    CpuOffloadManager* manager,
    Tensor* cpu_tensor,
    Tensor* gpu_tensor
);

// Cache tensor em CPU
int cpu_offload_manager_cache_tensor(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    const char* tensor_id
);

// Load tensor do cache
int cpu_offload_manager_load_from_cache(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    const char* tensor_id
);

// Verificar se tensor está em cache
bool cpu_offload_manager_is_cached(
    CpuOffloadManager* manager,
    const char* tensor_id
);

// Obter estatísticas
OffloadStats cpu_offload_manager_get_stats(CpuOffloadManager* manager);
```

#### Activation Checkpoint

```c
// Criar checkpoint
ActivationCheckpoint* activation_checkpoint_create(void);

// Destruir checkpoint
void activation_checkpoint_destroy(ActivationCheckpoint* checkpoint);

// Salvar ativação
int activation_checkpoint_save(
    ActivationCheckpoint* checkpoint,
    const char* name,
    Tensor* tensor
);

// Obter ativação
Tensor* activation_checkpoint_get(
    ActivationCheckpoint* checkpoint,
    const char* name
);

// Liberar ativação (memória)
int activation_checkpoint_release(
    ActivationCheckpoint* checkpoint,
    const char* name
);

// Verificar se checkpoint existe
bool activation_checkpoint_exists(
    ActivationCheckpoint* checkpoint,
    const char* name
);

// Obter estatísticas
CheckpointStats activation_checkpoint_get_stats(ActivationCheckpoint* checkpoint);
```

#### Dynamic Memory Manager

```c
// Criar gerenciador com limites
DynamicMemoryManager* memory_manager_create(
    size_t max_ram_bytes,
    size_t max_gpu_bytes
);

// Auto-configurar baseado em hardware
void memory_manager_auto_configure(DynamicMemoryManager* manager);

// Verificar pressão de memória
MemoryPressure memory_manager_check_pressure(DynamicMemoryManager* manager);

// Alocar tensor com prioridade
Tensor* memory_manager_allocate_tensor(
    DynamicMemoryManager* manager,
    int* shape,
    int ndim,
    AllocationPriority priority,
    int device_id
);

// Liberar tensor
int memory_manager_free_tensor(
    DynamicMemoryManager* manager,
    Tensor* tensor
);

// Liberar tensores de baixa prioridade
size_t memory_manager_free_low_priority(
    DynamicMemoryManager* manager,
    size_t target_bytes
);

// Obter estatísticas
MemoryStats memory_manager_get_stats(DynamicMemoryManager* manager);
```

### Python API

```python
from inference_pio.plugins.common.cpp_optimizations_wrapper import (
    CpuOffloadManager,
    ActivationCheckpoint,
    DynamicMemoryManager,
    MemoryPressure,
    AllocationPriority
)

# CPU Offloading
offload = CpuOffloadManager(max_cpu_memory_mb=4096)

# Offload GPU→CPU
cpu_tensor = Tensor(shape, device_id=-1)
offload.offload_to_cpu(gpu_tensor, cpu_tensor)

# Load CPU→GPU
offload.load_to_gpu(cpu_tensor, gpu_tensor)

# Cache tensor
offload.cache_tensor(gpu_tensor, "layer_0_weights")

# Check if cached
if offload.is_cached("layer_0_weights"):
    offload.load_from_cache(gpu_tensor, "layer_0_weights")

# Activation Checkpointing
checkpoint = ActivationCheckpoint()

# Save activation
checkpoint.save("layer_0_output", hidden_states)

# Get activation
cached = checkpoint.get("layer_0_output")

# Release memory
checkpoint.release("layer_0_output")

# Dynamic Memory Manager
mem_mgr = DynamicMemoryManager(max_ram_mb=8192, max_gpu_mb=2048)

# Check pressure
pressure = mem_mgr.check_pressure()
if pressure == MemoryPressure.CRITICAL:
    mem_mgr.free_low_priority()

# Allocate with priority
tensor = mem_mgr.allocate_tensor(
    shape=[1, 768],
    priority=AllocationPriority.HIGH,
    device_id=0  # GPU
)
```

## Benchmarks Esperados

### Qwen3-VL-2B (4.3GB, 28 camadas) em GPU MX330 (2GB VRAM)

| Configuração | Seq Len | Tempo | Tokens/sec | VRAM | RAM |
|--------------|---------|-------|------------|------|-----|
| **Sem otimizações** | 16 | OOM | - | 4.3GB | 2GB |
| **CPU Offloading** | 16 | 3.2s | 5.0 | 180MB | 4.2GB |
| **Checkpointing (interval=2)** | 16 | 3.8s | 4.2 | 350MB | 3.5GB |
| **Offloading + Checkpoint** | 16 | 4.5s | 3.6 | 150MB | 3.8GB |
| **Auto-Configure** | 16 | 4.2s | 3.8 | 160MB | 3.6GB |

### Impacto do Checkpoint Interval

| Interval | Memória Ativações | Tempo Forward | Hit Rate |
|----------|-------------------|---------------|----------|
| 1 (agressivo) | 25% | 5.2s | 90% |
| 2 (balanceado) | 50% | 4.5s | 75% |
| 4 (relaxado) | 75% | 3.8s | 50% |
| ∞ (nenhum) | 100% | 3.2s | 0% |

### Impacto do CPU Offloading

| Cache Size | Transfer Time | VRAM Usage | RAM Usage |
|------------|---------------|------------|-----------|
| 0MB (sem) | - | 4.3GB | 2GB |
| 2GB | 0.8s | 200MB | 4GB |
| 4GB | 1.2s | 150MB | 6GB |
| 8GB | 1.5s | 150MB | 8GB |

## Otimizações

### CPU Offloading

Transfere pesos de GPU para CPU após uso:

```python
model = OptimizedQwen3VL2BModel(
    config,
    device='cuda:0',
    optimization_config={
        'use_cpu_offloading': True,
        'max_cpu_memory_mb': 4096,  # 4GB cache
    }
)
```

**Implementação**:
- LRU cache para pesos em CPU
- Transferência assíncrona (quando possível)
- Cache persistente entre forward passes

**Benefício**: Reduz VRAM de 4.3GB para ~150MB.

### Activation Checkpointing

Salva ativações intermediárias e libera memória:

```python
model = OptimizedQwen3VL2BModel(
    config,
    device='cuda:0',
    optimization_config={
        'use_activation_checkpointing': True,
        'checkpoint_interval': 2,  # Salvar a cada 2 camadas
    }
)
```

**Implementação**:
- Salva hidden states a cada N camadas
- Libera checkpoint anterior após uso
- Re-computa se necessário (tradeoff memória/tempo)

**Benefício**: Reduz memória de ativações em 50-75%.

### Dynamic Memory Management

Gerencia pressão de memória automaticamente:

```python
model = OptimizedQwen3VL2BModel(
    config,
    device='cuda:0',
    optimization_config={
        'use_dynamic_memory': True,
        'max_ram_mb': 8192,
        'max_gpu_mb': 1800,
        'auto_optimize': True
    }
)
```

**Níveis de Pressão**:
- **NORMAL** (<80%): Forward padrão
- **HIGH** (80-90%): Habilita checkpointing
- **CRITICAL** (90-95%): Habilita CPU offloading
- **SEVERE** (>95%): Libera tensores de baixa prioridade

### Auto-Configure

Detecta hardware e configura limites ótimos:

```python
# Auto-configurar baseado em hardware
mem_mgr.auto_configure()

# Ou usar script
python scripts/config_qwen3vl.py
```

**Configurações por Hardware**:

| RAM Total | Max RAM | Max CPU | Max GPU | Checkpoint |
|-----------|---------|---------|---------|------------|
| 4GB | 3GB | 2GB | 1GB | 1 |
| 8GB | 6GB | 4GB | 2GB | 2 |
| 16GB | 12GB | 4GB | 4GB | 4 |
| >16GB | 75% | 8GB | 8GB | 8 |

## Formato de Cache

### CPU Offload Cache

```
┌─────────────────────────────────────┐
│ Tensor Metadata (32 bytes)          │
│ ├─ Tensor ID (16 bytes)             │
│ ├─ Size (8 bytes)                   │
│ ├─ Priority (4 bytes)               │
│ └─ Timestamp (4 bytes)              │
├─────────────────────────────────────┤
│ Tensor Data (size * 4 bytes)        │
│ └─ Float32 values                   │
└─────────────────────────────────────┘
```

### Activation Checkpoint

```
┌─────────────────────────────────────┐
│ Checkpoint Header (16 bytes)        │
│ ├─ Name Length (4 bytes)            │
│ ├─ Shape Size (4 bytes)             │
│ ├─ Data Size (8 bytes)              │
├─────────────────────────────────────┤
│ Checkpoint Name (variable)          │
├─────────────────────────────────────┤
│ Tensor Shape (shape_size * 4 bytes) │
├─────────────────────────────────────┤
│ Tensor Data (data_size * 4 bytes)   │
└─────────────────────────────────────┘
```

## Limitações

| Limitação | Impacto | Mitigação |
|-----------|---------|-----------|
| **PCIe Bandwidth** | Transferências GPU↔CPU lentas | Batch transfers, async |
| **CPU Memory** | Limitado pela RAM disponível | Usar swap (SSD) |
| **Checkpoint Overhead** | Re-computa ativações | Interval ótimo = 2-4 |
| **Thread Safety** | Concorrência GPU↔CPU | Mutex, streams |

## Troubleshooting

### GPU Out of Memory

**Sintoma**: `CUDA out of memory` ou `OOM`

**Soluções**:
1. Reduzir `max_gpu_mb`:
   ```python
   config['max_gpu_mb'] = 1500  # 1.5GB
   ```
2. Reduzir `checkpoint_interval`:
   ```python
   config['checkpoint_interval'] = 1  # Mais frequente
   ```
3. Habilitar CPU offloading:
   ```python
   config['use_cpu_offloading'] = True
   config['max_cpu_memory_mb'] = 4096
   ```

### CPU Memory Pressure

**Sintoma**: `MemoryError` ou sistema lento

**Soluções**:
1. Reduzir `max_cpu_memory_mb`:
   ```python
   config['max_cpu_memory_mb'] = 2048
   ```
2. Reduzir `max_ram_mb`:
   ```python
   config['max_ram_mb'] = 4096
   ```
3. Liberar cache periodicamente:
   ```python
   model.clear_cache()
   ```

### Baixa Performance

**Sintoma**: < 2 tokens/sec

**Soluções**:
1. Aumentar `checkpoint_interval`:
   ```python
   config['checkpoint_interval'] = 4  # Menos checkpoint
   ```
2. Reduzir CPU offloading:
   ```python
   config['use_cpu_offloading'] = False  # Se VRAM permitir
   ```
3. Verificar PCIe bandwidth:
   ```bash
   nvidia-smi
   ```

## Referências

1. [Gradient Checkpointing](https://arxiv.org/abs/1604.06174) - Chen et al., 2016
2. [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) - Rajbhandari et al., 2019
3. [DeepSpeed Memory Efficiency](https://www.deepspeed.ai/tutorials/memory-efficiency/)
4. [Hugging Face Accelerate](https://huggingface.co/docs/accelerate/index)
5. [PyTorch Memory Management](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)

## Licença

Apache License 2.0 - Verifique o arquivo LICENSE no repositório principal.
