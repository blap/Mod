# Estratégia Híbrida para Inferência em Hardware Limitado

> **⚠️ OBSOLETO:** Esta documentação refere-se a uma estratégia híbrida antiga que foi substituída pela abordagem AdaptiveTensor.
> Para testes atuais, consulte `src/inference_pio/models/qwen3_vl_2b/tests/test_adaptive.py`.
>
> **Status:** ❌ Descontinuado em 2026-03-08

## Visão Geral

A **Estratégia Híbrida** é uma abordagem avançada de gerenciamento de memória projetada para executar modelos de linguagem grandes (LLMs) em hardware com recursos limitados, especialmente GPUs com pouca VRAM (ex: NVIDIA MX330 com 2GB).

Esta estratégia combina três técnicas complementares:

1. **Layer-wise Execution** - Carrega 1 camada por vez do disco
2. **CPU Offloading** - Mantém pesos na CPU, transfere sob demanda
3. **Activation Checkpoint** - Salva ativações intermediárias para recomputação

## Contexto do Hardware Alvo

| Componente | Especificação | Limitação |
|------------|---------------|-----------|
| **GPU** | NVIDIA MX330 | 2GB VRAM |
| **RAM** | 11GB total | 6GB disponível |
| **Modelo** | Qwen3-VL-2B | 4.3GB, 28 camadas |
| **Objetivo** | Inferência sem travar | < 4GB consumo |

## Arquitetura da Estratégia Híbrida

```
┌─────────────────────────────────────────────────────────────┐
│                    HybridExecutionStrategy                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐ │
│  │  Layer-wise     │  │  CPU Offloading │  │ Activation  │ │
│  │  Execution      │  │                 │  │ Checkpoint  │ │
│  │                 │  │  - Pesos na CPU │  │             │ │
│  │  - Carrega 1    │  │  - Transferência│  │  - Salva    │ │
│  │    camada/vez   │  │    GPU↔CPU      │  │    ativações│ │
│  │  - Descarta     │  │  - LRU cache    │  │  - Recomputa│ │
│  │    após uso     │  │                 │  │    sob demanda││
│  └─────────────────┘  └─────────────────┘  └─────────────┘ │
│                                                              │
│  ┌─────────────────────────────────────────────────────────┐│
│  │          Memory Pressure Monitor (Dinâmico)             ││
│  │                                                         ││
│  │  NORMAL   → Forward com offloading                      ││
│  │  HIGH     → Ativa checkpoint                            ││
│  │  CRITICAL → Offloading + checkpoint                     ││
│  │  SEVERE   → Layer-wise + checkpoint agressivo           ││
│  └─────────────────────────────────────────────────────────┘│
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Componentes

### 1. HybridExecutionStrategy

Classe principal que orquestra as três técnicas de otimização.

```python
from inference_pio.models.qwen3_vl_2b.model_optimized import (
    HybridExecutionStrategy,
    create_hybrid_config,
    OptimizedQwen3VL2BModel
)

# Criar configuração híbrida
config = create_hybrid_config(
    available_ram_mb=6144,  # 6GB RAM disponível
    available_gpu_mb=0      # GPU com pouca VRAM
)

# Criar modelo otimizado
model = OptimizedQwen3VL2BModel(
    qwen_config,
    device='cpu',
    use_optimizations=True,
    optimization_config=config
)

# Criar estratégia híbrida
strategy = HybridExecutionStrategy(model, config)

# Executar forward pass
outputs = strategy.forward(input_ids)
```

#### Métodos Principais

| Método | Descrição |
|--------|-----------|
| `forward(input_ids, **kwargs)` | Forward pass híbrido adaptativo |
| `_forward_layerwise_checkpoint()` | Layer-wise + checkpoint (menor memória) |
| `_forward_offload_checkpoint()` | Offloading + checkpoint (balanceado) |
| `_forward_checkpoint_only()` | Apenas checkpoint (mais rápido) |
| `_forward_with_offloading()` | Forward normal com offloading |
| `get_stats()` | Obter estatísticas de execução |
| `print_stats()` | Imprimir estatísticas detalhadas |

### 2. create_hybrid_config()

Função factory que cria configuração ótima baseada na memória disponível.

```python
config = create_hybrid_config(
    available_ram_mb=6144,   # RAM disponível em MB
    available_gpu_mb=2048    # VRAM disponível em MB (opcional)
)
```

#### Configuração por Nível de RAM

| RAM Disponível | Checkpoint Interval | Layer-wise | Max RAM | Max CPU |
|----------------|---------------------|------------|---------|---------|
| **< 4GB** | 1 (agressivo) | ✅ | 60% | 40% |
| **4-8GB** | 2 (moderado) | ✅ | 70% | 50% |
| **> 8GB** | 4 (leve) | ❌ | 80% | 60% |

#### Parâmetros de Configuração

```python
config = {
    # Técnicas habilitadas
    'use_layerwise_execution': True,
    'use_cpu_offloading': True,
    'use_activation_checkpointing': True,
    'use_dynamic_memory': True,
    'auto_optimize': True,
    
    # Cache em disco
    'layer_cache_dir': './layer_cache_hybrid',
    
    # Prefetch assíncrono
    'async_prefetch': True,
    'prefetch_buffer_size': 2,
    
    # Checkpoint dinâmico
    'checkpoint_interval': 1,
    
    # Limites de memória
    'max_cpu_memory_mb': 4096,
    'max_ram_mb': 8192,
    'max_gpu_mb': 0,  # CPU-only se GPU < 2GB
}
```

### 3. OptimizedQwen3VL2BModel

Modelo Qwen3-VL-2B com otimizações de memória integradas.

```python
from inference_pio.models.qwen3_vl_2b.model_optimized import OptimizedQwen3VL2BModel

model = OptimizedQwen3VL2BModel(
    config,
    device='cpu',
    use_optimizations=True,
    optimization_config=hybrid_config
)
```

#### Gerenciadores de Otimização

| Gerenciador | Função |
|-------------|--------|
| `memory_manager` | Monitora pressão de memória |
| `offload_manager` | Gerencia transferências CPU↔GPU |
| `checkpoint` | Gerencia activation checkpointing |
| `executor` | Gerencia execução layer-wise |

## Fluxo de Execução

### Forward Pass Adaptativo

```
                    ┌─────────────────┐
                    │  Input Tokens   │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  Embed Tokens   │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
              ┌─────│  Check Pressure │
              │     └────────┬────────┘
              │              │
    ┌─────────┴─────────┬────┴─────┬──────────┐
    │                   │          │          │
    ▼                   ▼          ▼          ▼
┌─────────┐       ┌─────────┐ ┌────────┐ ┌──────────┐
│ NORMAL  │       │  HIGH   │ │CRITICAL│ │  SEVERE  │
│ <80%    │       │ 80-90%  │ │90-95%  │ │  >95%    │
└────┬────┘       └────┬────┘ └───┬────┘ └────┬─────┘
     │                 │          │           │
     │                 │          │           │
     ▼                 ▼          ▼           ▼
┌──────────┐    ┌──────────┐ ┌──────────┐ ┌────────────┐
│ Offload  │    │Checkpoint│ │Offload + │ │ Layer-wise │
│ Forward  │    │  Only    │ │Checkpoint│ │ + Checkpoint│
└────┬─────┘    └────┬─────┘ └────┬─────┘ └─────┬──────┘
     │               │            │             │
     └───────────────┴────────────┴─────────────┘
                     │
          ┌──────────▼──────────┐
          │  Process Next Layer │
          └──────────┬──────────┘
                     │
          ┌──────────▼──────────┐
          │   More Layers?      │─── Yes ───┐
          └──────────┬──────────┘           │
                     │ No                   │
                     ▼                      │
          ┌──────────────────┐             │
          │  Final Norm +    │             │
          │  LM Head         │             │
          └────────┬─────────┘             │
                   │                       │
                   ▼                       │
          ┌──────────────────┐             │
          │  Output Logits   │             │
          └──────────────────┘             │
                                           │
          ─────────────────────────────────┘
```

### Níveis de Pressão de Memória

| Nível | Faixa | Estratégia | Memória Estimada |
|-------|-------|------------|------------------|
| **NORMAL** | < 80% | Forward com offloading | ~2-3GB |
| **HIGH** | 80-90% | Checkpoint only | ~1.5-2GB |
| **CRITICAL** | 90-95% | Offloading + checkpoint | ~1-1.5GB |
| **SEVERE** | > 95% | Layer-wise + checkpoint | ~0.5-1GB |

## Uso Prático

### Exemplo Básico

```python
#!/usr/bin/env python3
"""Exemplo de uso da estratégia híbrida."""

from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.models.qwen3_vl_2b.model_optimized import (
    OptimizedQwen3VL2BModel,
    create_hybrid_config,
    HybridExecutionStrategy,
)
from inference_pio.core.engine.backend import Tensor

# 1. Criar configuração híbrida
hybrid_config = create_hybrid_config(
    available_ram_mb=6144,  # 6GB RAM
    available_gpu_mb=0      # CPU-only
)

# 2. Criar modelo otimizado
config = Qwen3VL2BConfig()
model = OptimizedQwen3VL2BModel(
    config,
    device='cpu',
    use_optimizations=True,
    optimization_config=hybrid_config
)

# 3. Criar estratégia híbrida
strategy = HybridExecutionStrategy(model, hybrid_config)

# 4. Preparar input
seq_len = 8
input_ids = Tensor([1, seq_len])
input_ids.load([float(x) for x in range(seq_len)])

# 5. Executar forward pass
outputs = strategy.forward(input_ids)

# 6. Ver estatísticas
strategy.print_stats()
model.print_stats()
```

### Exemplo com Monitoramento de Memória

```python
import psutil

def get_memory_gb():
    return psutil.virtual_memory().available / 1e9

# Memória antes
mem_before = get_memory_gb()
print(f"RAM antes: {mem_before:.1f}GB")

# Criar modelo
model = OptimizedQwen3VL2BModel(...)
mem_after_create = get_memory_gb()
print(f"Consumo criação: {mem_before - mem_after_create:.1f}GB")

# Forward pass
outputs = strategy.forward(input_ids)
mem_after_forward = get_memory_gb()
print(f"Consumo total: {mem_before - mem_after_forward:.1f}GB")
```

### Serialização de Camadas

```python
import os

CACHE_DIR = "./layer_cache_hybrid"
os.makedirs(CACHE_DIR, exist_ok=True)

# Serializar camadas em disco
for i, layer in enumerate(model.layers):
    layer_file = os.path.join(CACHE_DIR, f"layer_{i}.bin")
    
    if not os.path.exists(layer_file):
        model.executor.save_layer(i, layer, layer_file)
        print(f"Layer {i} serializada em {layer_file}")

# Camadas serão carregadas sob demanda durante forward
```

## Script de Teste

O arquivo `test_hibrido_mx330.py` fornece um teste completo da estratégia:

```bash
# Executar teste
python test_hibrido_mx330.py

# Definir caminho customizado do modelo
set QWEN_MODEL_PATH=C:/models/Qwen3-VL-2B
python test_hibrido_mx330.py
```

### Critérios de Aceitação

O teste verifica:

- [ ] Forward pass executa sem travar
- [ ] Consumo de memória < 4GB
- [ ] Velocidade > 0.1 tokens/sec

## Estatísticas e Monitoramento

### Estatísticas da Estratégia Híbrida

```
======================================================================
Estatísticas da Estratégia Híbrida
======================================================================

Forward passes: 1
Layer-wise executions: 5
Offload transfers: 23
Checkpoint saves: 28
Checkpoint releases: 24

======================================================================
```

### Estatísticas do Modelo

```
======================================================================
Estatísticas de Otimizações
======================================================================

Forward passes: 1
Checkpoint saves: 28
Offload transfers: 23
Layer executions: 5

Memory Manager:
  RAM usada: 2048.0MB
  RAM disponível: 4096.0MB
  RAM total: 6144.0MB
  Pressão de memória: HIGH

CPU Offloading:
  Total transfers: 23
  Cache hits: 15
  Cache misses: 8
  Memória CPU: 1536.0MB

Activation Checkpoint:
  Total checkpoints: 28
  Active checkpoints: 4
  Cache hits: 20
  Cache misses: 4
  Hit rate: 83.3%

======================================================================
```

## Otimizações Avançadas

### Prefetch Assíncrono

Habilita o pré-carregamento da próxima camada enquanto a atual é processada:

```python
config = create_hybrid_config(available_ram_mb=6144)
config['async_prefetch'] = True
config['prefetch_buffer_size'] = 2  # Pré-carregar 2 camadas
```

### Checkpoint Dinâmico

Ajusta o intervalo de checkpoint baseado na pressão de memória:

```python
# Agressivo (menor memória, mais lento)
config['checkpoint_interval'] = 1

# Moderado (balanceado)
config['checkpoint_interval'] = 2

# Leve (mais memória, mais rápido)
config['checkpoint_interval'] = 4
```

### Cache em Disco

Configura diretório para cache de camadas serializadas:

```python
config['layer_cache_dir'] = './layer_cache_hybrid'

# Limpar cache
model.clear_cache()
```

## Troubleshooting

### Problema: Erro de Memória Insuficiente

**Solução:**
```python
# Reduzir limites de memória
config = create_hybrid_config(available_ram_mb=4096)
config['checkpoint_interval'] = 1  # Mais agressivo
config['use_layerwise_execution'] = True
```

### Problema: Forward Pass Muito Lento

**Solução:**
```python
# Se há memória suficiente, reduzir checkpoint
if available_ram_mb >= 8192:
    config['checkpoint_interval'] = 4
    config['use_layerwise_execution'] = False
```

### Problema: Camadas Não Serializam

**Solução:**
```python
# Verificar permissões de diretório
import os
os.makedirs(CACHE_DIR, exist_ok=True)

# Verificar espaço em disco
import shutil
total, used, free = shutil.disk_usage(CACHE_DIR)
print(f"Espaço livre: {free / 1e9:.1f}GB")
```

## Comparação de Estratégias

| Estratégia | Memória | Velocidade | Uso Ideal |
|------------|---------|------------|-----------|
| **Standard** | Alta (~4GB) | Rápida | GPU > 8GB |
| **Checkpoint Only** | Média (~2.5GB) | Média | GPU 4-8GB |
| **Offloading** | Média-Baixa (~2GB) | Média-Lenta | GPU 2-4GB |
| **Layer-wise** | Baixa (~1GB) | Lenta | GPU < 2GB |
| **Híbrida** | Adaptativa (0.5-3GB) | Adaptativa | **Qualquer** |

## Referências

- [Model Optimized Source](../src/inference_pio/models/qwen3_vl_2b/model_optimized.py)
- [Config Source](../src/inference_pio/models/qwen3_vl_2b/config.py)
- [Test Script](../test_hibrido_mx330.py)

## Changelog

### 2026-03-06
- Implementação inicial da `HybridExecutionStrategy`
- Função `create_hybrid_config()` com ajuste automático
- Script de teste `test_hibrido_mx330.py`
- Documentação completa

---

**Autor:** Inference PIO Team  
**Data:** 2026-03-06  
**Versão:** 1.0.0
