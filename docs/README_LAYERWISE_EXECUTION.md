# Layer-wise Execution com Cache em Disco

## Visão Geral

Layer-wise Execution é uma estratégia de otimização de memória que executa modelos de deep learning camada por camada, carregando e descarregando pesos do disco conforme necessário. Esta técnica permite rodar modelos grandes (como o Qwen3-VL-2B de 4.3GB) em máquinas com menos de 16GB de RAM.

## Como Funciona

### Arquitetura

```
┌─────────────────────────────────────────────────────────────┐
│                    Forward Pass                              │
├─────────────────────────────────────────────────────────────┤
│  Input → [Layer 0] → [Layer 1] → ... → [Layer 27] → Output  │
│            ↓           ↓                  ↓                  │
│          [Disk]    [Disk]             [Disk]                │
│            ↓           ↓                  ↓                  │
│        [Cache]   [Cache]            [Cache]                 │
│            ↓           ↓                  ↓                  │
│      [Prefetch] [Prefetch]        [Prefetch]                │
└─────────────────────────────────────────────────────────────┘
```

### Fluxo de Execução

1. **Serialização Inicial**: Pesos de cada camada são serializados em arquivos binários no disco (executado uma única vez)
2. **Execução Layer-by-Layer**: Forward pass processa uma camada por vez
3. **Cache em RAM**: Camadas recentemente usadas ficam em cache na RAM
4. **Async Prefetch**: Próxima camada é pré-carregada em background enquanto a atual processa

### Estratégias de Otimização

| Estratégia | Descrição | Benefício |
|------------|-----------|-----------|
| **Serialização em Disco** | Pesos salvos em arquivos `.bin` | Reduz memória de 4.3GB para ~150MB por layer |
| **Cache LRU** | Mantém 2-3 camadas em RAM | Evita re-carregamento do disco |
| **Async Prefetch** | Thread em background pré-carrega próxima layer | Esconde latência de I/O |
| **SSD Detection** | Auto-detecta melhor disco disponível | Maximiza velocidade de I/O |

## Uso

### Python

```python
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.models.qwen3_vl_2b.model_optimized import OptimizedQwen3VL2BModel

# Criar configuração
config = Qwen3VL2BConfig()

# Criar modelo com layer-wise execution
model = OptimizedQwen3VL2BModel(
    config,
    device='cpu',
    use_optimizations=True,
    optimization_config={
        'use_cpu_offloading': True,
        'use_activation_checkpointing': True,
        'use_layerwise_execution': True,
        'use_dynamic_memory': True,
        'max_cpu_memory_mb': 4096,
        'max_ram_mb': 8192,
        'max_gpu_mb': 0,
        'checkpoint_interval': 2,
        'layer_cache_dir': './layer_cache_ssd',
        'auto_optimize': True
    }
)

# Forward pass automático com otimizações
outputs = model(input_ids)

# Ver estatísticas
model.print_stats()
```

### Configuração Automática de Hardware

```bash
# Analisar hardware e gerar configuração ótima
python scripts/config_qwen3vl.py

# Output: config/qwen3vl_optimized_config.json
```

### Scripts de Teste

```bash
# Testar com modelo real (4.3GB)
python test_layerwise_real_model.py

# Testar com GPU MX330 (2GB VRAM)
python test_gpu_mx330.py
```

## APIs

### C++ API

#### Core Functions

```c
// Criar executor com diretório de cache
LayerwiseExecutor* layerwise_executor_create(const char* cache_directory);

// Destruir executor
void layerwise_executor_destroy(LayerwiseExecutor* executor);

// Executar única camada
Tensor* layerwise_executor_execute_layer(
    LayerwiseExecutor* executor,
    int layer_idx,
    Tensor* input,
    LayerConfig* config
);

// Carregar camada do disco
int layerwise_executor_load_layer_from_disk(
    LayerwiseExecutor* executor,
    int layer_idx,
    LayerConfig* config
);

// Salvar camada em disco
int layerwise_executor_save_layer_to_disk(
    LayerwiseExecutor* executor,
    int layer_idx,
    LayerConfig* config
);

// Executar modelo completo (layer-by-layer)
Tensor* layerwise_executor_execute_layerwise(
    LayerwiseExecutor* executor,
    Tensor* input_ids,
    LayerConfig** layers,
    int num_layers
);
```

#### Async Prefetch API

```c
// Iniciar thread de prefetch assíncrono
int layerwise_executor_start_async_prefetch(
    LayerwiseExecutor* executor,
    AsyncPrefetchConfig* config
);

// Parar thread de prefetch
int layerwise_executor_stop_async_prefetch(LayerwiseExecutor* executor);

// Configurar tamanho do buffer de prefetch
void layerwise_executor_set_prefetch_buffer_size(
    LayerwiseExecutor* executor,
    int buffer_size
);

// Obter estatísticas de prefetch
ExecutorStats layerwise_executor_get_prefetch_stats(LayerwiseExecutor* executor);

// Verificar se layer está no buffer de prefetch
bool layerwise_executor_is_layer_in_prefetch_buffer(
    LayerwiseExecutor* executor,
    int layer_idx
);
```

#### SSD Detection API

```c
// Obter diretório de cache ótimo (auto-detecta SSD)
int layerwise_executor_get_optimal_cache_dir(char* buffer, int buffer_size);
```

### Python API

```python
from inference_pio.plugins.common.cpp_optimizations_wrapper import (
    LayerwiseExecutor,
    MemoryPressure,
    AllocationPriority
)

# Criar executor com auto-detect de SSD
executor = LayerwiseExecutor(
    cache_dir="./layer_cache_ssd",  # ou None para auto-detect
    auto_detect_ssd=True
)

# Executar forward layer-by-layer
output = executor.execute_layerwise(input_ids, layers)

# Obter estatísticas
stats = executor.get_stats()
print(f"Cache hits: {stats.cache_hits}")
print(f"Disk loads: {stats.disk_loads}")
print(f"Avg layer time: {stats.avg_layer_time_ms:.1f}ms")

# Configurar async prefetch
from inference_pio.plugins.common.cpp_optimizations_wrapper import AsyncPrefetchConfig

prefetch_config = AsyncPrefetchConfig(
    prefetch_buffer_size=2,
    prefetch_ahead=1,
    use_async_prefetch=True,
    max_prefetch_memory=512 * 1024 * 1024
)

executor.start_async_prefetch(prefetch_config)
```

## Benchmarks Esperados

### Qwen3-VL-2B (4.3GB, 28 camadas)

| Hardware | Seq Len | Tempo | Tokens/sec | Memória | Cache Hits |
|----------|---------|-------|------------|---------|------------|
| **NVMe SSD** | 16 | 2.5s | 6.4 | 2.1GB | 85% |
| **SATA SSD** | 16 | 4.2s | 3.8 | 2.1GB | 80% |
| **HDD (7200 RPM)** | 16 | 15.8s | 1.0 | 2.1GB | 60% |
| **HDD + Async Prefetch** | 16 | 12.3s | 1.3 | 2.1GB | 70% |

### Impacto do Async Prefetch

| Configuração | Tempo (NVMe) | Tempo (SATA) | Tempo (HDD) |
|--------------|--------------|--------------|-------------|
| Sem prefetch | 3.1s | 5.4s | 18.2s |
| Com prefetch (buffer=1) | 2.8s | 4.6s | 14.5s |
| Com prefetch (buffer=2) | 2.5s | 4.2s | 12.3s |

## Otimizações

### Async Prefetch

Pré-carrega próxima camada enquanto processa atual:

```python
executor = LayerwiseExecutor(
    cache_dir="./layer_cache_nvme",
    async_prefetch=True,
    prefetch_buffer_size=2  # Manter 2 camadas no buffer
)
```

**Benefício**: Esconde latência de I/O do disco, melhorando throughput em 15-30%.

### SSD Detection

Auto-detecta melhor SSD disponível:

```python
# Auto-detecta NVMe > SSD SATA > HDD
executor = LayerwiseExecutor(auto_detect_ssd=True)
```

**Implementação**:
- Windows: Usa `DeviceIoControl` com `IOCTL_STORAGE_QUERY_PROPERTY`
- Linux: Verifica caminho (`/dev/nvme*`, `/dev/sd*`)
- Fallback: Teste de velocidade de escrita (1MB)

### Cache LRU

Mantém camadas recentemente usadas em RAM:

```cpp
// C++ interno
std::unordered_map<int, CachedLayer> cache;
std::vector<int> lru_order;  // Least Recently Used
```

**Política**:
- Máximo 2-3 camadas em cache
- Evict LRU quando cache cheio
- Atualiza ordem de acesso a cada layer

## Formato de Arquivo de Cache

### Estrutura do Arquivo `.bin`

```
┌─────────────────────────────────────┐
│ Header (8 bytes)                    │
│ ├─ ndim (4 bytes)                   │
│ ├─ bias_size (4 bytes)              │
├─────────────────────────────────────┤
│ Shape (ndim * 4 bytes)              │
├─────────────────────────────────────┤
│ Weights (weight_size * 4 bytes)     │
├─────────────────────────────────────┤
│ Bias (bias_size * 4 bytes)          │
└─────────────────────────────────────┘
```

### Exemplo de Serialização

```python
import struct

def save_layer_to_disk(layer_config: dict, layer_file: str):
    with open(layer_file, 'wb') as f:
        # Escrever número de tensors
        num_tensors = len([k for k in layer_config.keys() if k != 'layer_idx'])
        f.write(struct.pack('I', num_tensors))

        # Escrever cada tensor
        for key, value in layer_config.items():
            if key == 'layer_idx':
                continue

            # Converter para numpy
            tensor_data = value.detach().cpu().numpy()

            # Escrever nome
            key_bytes = key.encode('utf-8')
            f.write(struct.pack('I', len(key_bytes)))
            f.write(key_bytes)

            # Escrever shape
            f.write(struct.pack('I', len(tensor_data.shape)))
            for dim in tensor_data.shape:
                f.write(struct.pack('I', dim))

            # Escrever dados
            f.write(tensor_data.tobytes())
```

## Limitações

| Limitação | Impacto | Mitigação |
|-----------|---------|-----------|
| **Velocidade de Disco** | Mais lento que execução em memória | Usar NVMe SSD |
| **Serialização Inicial** | Overhead de ~30s na primeira execução | Cache persistente entre execuções |
| **Thread Safety** | I/O pode bloquear | Usar async prefetch |
| **Espaço em Disco** | ~4.3GB para cache completo | Limpar cache antigo periodicamente |

## Troubleshooting

### Baixa Performance

**Sintoma**: < 1 token/sec

**Soluções**:
1. Verificar tipo de disco:
   ```bash
   python scripts/config_qwen3vl.py
   ```
2. Habilitar async prefetch:
   ```python
   config['use_layerwise_execution'] = True
   config['async_prefetch'] = True
   ```
3. Aumentar tamanho do cache:
   ```python
   config['max_cpu_memory_mb'] = 4096
   ```

### Erros de I/O

**Sintoma**: `FileNotFoundError` ou `PermissionError`

**Soluções**:
1. Verificar permissões do diretório de cache:
   ```bash
   mkdir layer_cache_ssd
   chmod 755 layer_cache_ssd
   ```
2. Verificar espaço em disco:
   ```bash
   df -h .
   ```
3. Usar caminhos absolutos:
   ```python
   config['layer_cache_dir'] = '/path/to/ssd/cache'
   ```

### Memory Pressure

**Sintoma**: `MemoryError` ou OOM

**Soluções**:
1. Reduzir `max_ram_mb`:
   ```python
   config['max_ram_mb'] = 4096
   ```
2. Habilitar checkpointing agressivo:
   ```python
   config['checkpoint_interval'] = 1
   ```
3. Usar layer-wise execution:
   ```python
   config['use_layerwise_execution'] = True
   ```

## Referências

1. [Gradient Checkpointing](https://arxiv.org/abs/1604.06174) - Chen et al., 2016
2. [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) - Rajbhandari et al., 2019
3. [DeepSpeed Memory Efficiency](https://www.deepspeed.ai/tutorials/memory-efficiency/)
4. [Hugging Face Accelerate](https://huggingface.co/docs/accelerate/index)

## Licença

Apache License 2.0 - Verifique o arquivo LICENSE no repositório principal.
