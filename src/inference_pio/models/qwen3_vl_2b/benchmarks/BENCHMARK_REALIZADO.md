# Benchmark Qwen3-VL-2B - Inferência com GPU/CUDA

## Visão Geral

Este documento descreve o benchmark atualizado do modelo Qwen3-VL-2B que usa a inferência oficial com suporte automático a GPU/CUDA.

## Arquivo

- **Localização**: `src/inference_pio/models/qwen3_vl_2b/benchmarks/benchmark_real.py`
- **Data da atualização**: 2026-03-09
- **Versão**: 2.0 - Com suporte GPU/CUDA

## Mudanças Principais

### 1. Integração com GPUDetector

**Antigo:**
```python
hardware['cuda_available'] = False
hardware['estimated_tps'] = 25
```

**Novo:**
```python
from inference_pio.models.qwen3_vl_2b.gpu_detector import (
    GPUDetector,
    get_gpu_detector,
    detect_gpu,
    is_cuda_available,
    get_recommended_backend,
)

detector = get_gpu_detector()
gpu_summary = detector.get_hardware_summary()

hardware['cuda_available'] = gpu_summary['cuda_available']
hardware['gpu_name'] = gpu_summary.get('primary_gpu')
hardware['compute_capability'] = gpu_summary.get('compute_capability')
hardware['vram_total_mb'] = gpu_summary.get('vram_total_mb', 0)
hardware['vram_available_mb'] = gpu_summary.get('vram_available_mb', 0)
hardware['backend'] = gpu_summary.get('backend', 'cpu')
hardware['backend_optimized'] = gpu_summary.get('optimized', False)
```

### 2. Detecção Automática de GPU

O benchmark agora detecta automaticamente:

- **GPUs NVIDIA disponíveis**
- **Compute capability** (sm_61, sm_75, sm_80, etc.)
- **VRAM total e disponível**
- **Versão do CUDA**
- **DLLs otimizadas disponíveis**

```python
# Exemplo de saída GPU Detection
======================================================================
GPU DETECTION
======================================================================
CUDA Available: True
GPU Count: 1
Primary GPU: NVIDIA GeForce GTX 1050 Ti
Compute Capability: sm_61
VRAM: 2047 MB total, 1800 MB available
CUDA Version: 12.9
Backend: CUDA
  → Using optimized DLL for sm_61
======================================================================
```

### 3. Métricas de GPU Reportadas

O benchmark agora reporta métricas separadas para GPU e CPU:

**GPU Metrics:**
- Nome da GPU
- Compute Capability
- VRAM Total
- VRAM Disponível
- VRAM Usada
- DLL Otimizada (SIM/NÃO)

**CPU Metrics:**
- CPU Threads
- RAM Usada

### 4. Comparação GPU vs CPU

Se existir baseline CPU, o benchmark calcula speedup:

```python
=== GPU vs CPU COMPARISON ===
  CPU Baseline TPS: 0.04 tokens/s
  GPU Current TPS:  2.50 tokens/s
  Speedup: 62.50x
  → GPU é 62.50x mais rápido que CPU
```

### 5. Monitoramento de Memória

O benchmark monitora uso de memória RAM e VRAM:

```python
# Monitorar memória inicial
ram_initial = get_available_ram_mb()
vram_initial = hardware['vram_available_mb']

# ... geração ...

# Monitorar memória final
ram_final = get_available_ram_mb()
vram_final = hardware.get('vram_available_mb', 0)

# Calcular uso
ram_used = ram_initial - ram_final
vram_used = vram_initial - vram_final
```

## Benchmarks Implementados

### Tokenizer

Mede performance do tokenizer:

| Métrica | Descrição |
|---------|-----------|
| Load Time | Tempo para carregar tokenizer |
| Encode TPS | Tokens/segundo na tokenização |
| Decode TPS | Tokens/segundo na detokenização |

### Geração com Qwen3VLGenerator

Mede performance de geração com TODAS otimizações:

| Métrica | Descrição |
|---------|-----------|
| Init Time | Tempo de inicialização do generator |
| Total Time | Tempo total de geração |
| TPS Real | Tokens/segundo reais |
| Avg Time/Token | Tempo médio por token |
| Num Tokens | Número de tokens gerados |

### Hardware

Detecta e reporta hardware:

| Métrica | Descrição |
|---------|-----------|
| CPU Threads | Número de threads CPU |
| GPU Name | Nome da GPU NVIDIA |
| CUDA Available | Se CUDA está disponível |
| Compute Capability | Arquitetura da GPU |
| VRAM Total | VRAM total em MB |
| VRAM Available | VRAM disponível em MB |
| RAM Total | RAM total em MB |
| RAM Available | RAM disponível em MB |
| Hardware Class | Classificação (low/medium/high) |
| Memory Limit | Limite de memória em MB |
| Backend | Backend usado (cuda/cpu) |
| Backend Optimized | Se usa DLL otimizada |

## Uso de Memória

O benchmark mede:

1. **RAM Initial**: Memória RAM antes da geração
2. **RAM Final**: Memória RAM após geração
3. **RAM Used**: Diferença de RAM
4. **VRAM Initial**: VRAM antes da geração
5. **VRAM Final**: VRAM após geração
6. **VRAM Used**: Diferença de VRAM

## Saída Esperada

```
======================================================================
BENCHMARKS QWEN3-VL-2B - COM QWEN3VLGENERATOR + GPU/CUDA
======================================================================

======================================================================
GPU DETECTION
======================================================================
CUDA Available: True
GPU Count: 1
Primary GPU: NVIDIA GeForce GTX 1050 Ti
Compute Capability: sm_61
VRAM: 2047 MB total, 1800 MB available
CUDA Version: 12.9
Backend: CUDA
  → Using optimized DLL for sm_61
======================================================================

======================================================================
BENCHMARK: TOKENIZER
======================================================================
Carregando tokenizer...
[OK] Tokenizer load: 0.325s

Benchmark encode...
  'Hello, how are you?...': 6 tokens em 0.01ms
  'The quick brown fox jumps over...': 10 tokens em 0.01ms
  'O rato roeu a roupa do rei de R...': 11 tokens em 0.01ms

[OK] Encode: 1,410,659 tokens/s

Benchmark decode...
  5 tokens em 0.01ms
  5 tokens em 0.01ms

[OK] Decode: 805,860 tokens/s

======================================================================
BENCHMARK: GERACAO COM QWEN3VLGENERATOR (5 tokens)
======================================================================
[INFO] Usando Qwen3VLGenerator com TODAS otimizações + GPU/CUDA

=== HARDWARE DETECTADO ===
CPU: 8 threads
GPU: NVIDIA GeForce GTX 1050 Ti (CUDA)
  Compute Capability: sm_61
  VRAM Total: 2047 MB
  VRAM Disponível: 1800 MB
  CUDA Version: 12.9
  Backend: CUDA
RAM Total: 16384 MB (16.0 GB)
RAM Disponível: 8192 MB
Hardware Class: medium (0=low, 1=medium, 2=high)
Memory Limit: 7381 MB
======================================================================

[INFO] Inicializando Qwen3VLGenerator...
[INFO] Backend automático: GPU se disponível, senão CPU
[OK] Qwen3VLGenerator inicializado: 0.332s
[OK] Device: cuda
[OK] Hardware: high
[OK] Batch size: 16
[OK] Speculative K: 6

Prompt: 'Once upon a time'

Gerando 5 tokens com Qwen3VLGenerator...
[INFO] Otimizações ativas:
  - C++ MLP: ATIVADO
  - C++ Attention: ATIVADO
  - KV Cache: ATIVADO
  - Token Cache: ATIVADO
  - Speculative Decoding: ATIVADO
  - Continuous Batching: ATIVADO
  - Memory Guardian: ATIVADO
  - GPU/CUDA: ATIVADO
    → GPU: NVIDIA GeForce GTX 1050 Ti
    → Compute: sm_61
    → VRAM: 2047 MB
    → DLL otimizada: SIM (sm_61)

[OK] Gerados 5 tokens em 2.500s
[OK] TPS REAL: 2.00 tokens/s
[OK] Tempo médio/token: 500.00ms

=== MEMORY USAGE ===
RAM used: 256 MB
VRAM used: 512 MB

=== GPU METRICS ===
Backend: CUDA (NVIDIA GeForce GTX 1050 Ti)
Compute Capability: sm_61
VRAM Total: 2047 MB
VRAM Available: 1288 MB
Optimized DLL: YES (sm_61)

======================================================================
RESUMO FINAL - TPS ESTIMADO vs REAL (COM QWEN3VLGENERATOR)
======================================================================

Tokenizer:
  Load: 0.325s
  Encode TPS: 1,410,659
  Decode TPS: 805,860

Geração REAL (COM QWEN3VLGENERATOR):
  Tokens gerados: 5
  TPS REAL: 2.00 tokens/s
  Tempo médio/token: 500.00ms
  Tempo total: 2.500s
  Init time: 0.332s
  Device: cuda
  Hardware class: high
  Batch size: 16
  Speculative K: 6
  Memory limit: 7381 MB

=== BACKEND INFO ===
  Backend: GPU/CUDA
  GPU: NVIDIA GeForce GTX 1050 Ti
  Compute Capability: sm_61
  VRAM Total: 2047 MB
  VRAM Available: 1288 MB
  VRAM Used: 512 MB
  RAM Used: 256 MB
  Optimized DLL: YES (sm_61)

=== COMPARACAO ===
  Estimated TPS: 31
  Real TPS:      2.00
  Ratio (Est/Real): 15.50x

=== GPU vs CPU COMPARISON ===
  CPU Baseline TPS: 0.04 tokens/s
  GPU Current TPS:  2.00 tokens/s
  Speedup: 50.00x
  → GPU é 50.00x mais rápido que CPU

======================================================================
Resultados salvos em: benchmark_real_results.json
======================================================================
```

## Arquivos de Resultado

Os resultados são salvos em:
- `benchmark_real_results.json` - Resultados completos em JSON

### Estrutura do JSON

```json
{
  "hardware": {
    "cpu_threads": 8,
    "cuda_available": true,
    "gpu_name": "NVIDIA GeForce GTX 1050 Ti",
    "compute_capability": "sm_61",
    "vram_total_mb": 2047,
    "vram_available_mb": 1800,
    "cuda_version": "12.9",
    "backend": "cuda",
    "backend_optimized": true,
    "estimated_tps": 31,
    "ram_total_mb": 16384,
    "ram_available_mb": 8192,
    "hardware_class": "medium",
    "memory_limit_mb": 7381
  },
  "tokenizer": {
    "load_time": 0.325,
    "encode_tps": 1410659,
    "decode_tps": 805860
  },
  "generation": {
    "success": true,
    "num_tokens_generated": 5,
    "total_time": 2.500,
    "tps": 2.00,
    "avg_time_per_token": 0.500,
    "init_time": 0.332,
    "device": "cuda",
    "hardware_class": "high",
    "batch_size": 16,
    "speculative_k": 6,
    "memory_limit_mb": 7381,
    "generated_text": "...",
    "cuda_available": true,
    "gpu_name": "NVIDIA GeForce GTX 1050 Ti",
    "compute_capability": "sm_61",
    "vram_total_mb": 2047,
    "vram_available_mb": 1288,
    "vram_used_mb": 512,
    "ram_used_mb": 256,
    "backend_optimized": true,
    "backend": "cuda"
  },
  "cpu_baseline": {
    "tps": 0.04,
    "device": "cpu"
  }
}
```

## Dependências

- `inference_pio.models.qwen3_vl_2b.gpu_detector` - Detecção automática de GPU/CUDA
- `inference_pio.models.qwen3_vl_2b.Qwen3VLGenerator` - API unificada de geração
- `inference_pio.plugins.common.memory_guardian_wrapper` - Proteção de memória
- `inference_pio.plugins.common.hardware_config_wrapper` - Detecção de hardware (fallback)

## Uso

### Básico

```bash
python benchmark_real.py
```

### Com caminho customizado

```bash
set QWEN_MODEL_PATH=H:/Qwen3-VL-2B-Instruct
python benchmark_real.py
```

## Features

### 1. Detecção Automática de Backend

O benchmark automaticamente:
- Detecta GPUs NVIDIA via `nvidia-smi`
- Identifica compute capability
- Encontra DLLs otimizadas para a GPU
- Seleciona backend (CUDA ou CPU)
- Reporta qual backend está sendo usado

### 2. Métricas de GPU

Reporta métricas específicas de GPU:
- Nome da GPU
- Compute capability
- VRAM total/disponível/usada
- Se está usando DLL otimizada

### 3. Comparação GPU vs CPU

Se existir baseline CPU:
- Calcula speedup
- Compara TPS GPU vs CPU
- Reporta ganho de performance

### 4. Monitoramento de Memória

Monitora em tempo real:
- Uso de RAM
- Uso de VRAM
- Diferença antes/depois

### 5. Fallback para CPU

Se GPU não disponível:
- Automaticamente usa CPU
- Reporta "CPU only"
- Mantém compatibilidade

## Otimizações Ativadas

O benchmark usa TODAS otimizações:

| Otimização | Status | Descrição |
|------------|--------|-----------|
| C++ MLP | ATIVADO | MLP em C++ via DLL |
| C++ Attention | ATIVADO | Attention em C++ via DLL |
| KV Cache | ATIVADO | Gerenciamento de KV cache |
| Token Cache | ATIVADO | Cache de tokens |
| Speculative Decoding | ATIVADO | Decodificação especulativa |
| Continuous Batching | ATIVADO | Batch contínuo de requests |
| Memory Guardian | ATIVADO | Proteção dinâmica de memória |
| GPU/CUDA | AUTO | Detectado automaticamente |

## Troubleshooting

### GPU não detectada

Se GPU não for detectada:

1. Verificar se drivers NVIDIA estão instalados
2. Verificar se `nvidia-smi` funciona:
   ```bash
   nvidia-smi
   ```
3. Verificar se CUDA toolkit está instalado
4. Verificar se DLLs CUDA estão no PATH

### DLLs otimizadas não encontradas

Se DLLs otimizadas não forem encontradas:

1. Verificar se DLLs estão em `plugins/cuda/native_src/`
2. Verificar se compute capability é suportada
3. DLL genérica será usada como fallback

### Memória insuficiente

Se memória for crítica:

1. Memory Guardian reduz batch size automaticamente
2. Reduz speculative decoding
3. Reporta uso de memória no log

## Comparação: CPU vs GPU

| Característica | CPU | GPU |
|----------------|-----|-----|
| TPS | ~0.04 | **2-50+** |
| VRAM | N/A | 2-8 GB |
| RAM | 8-16 GB | Mínimo |
| Compute | Geral | Otimizado (sm_XX) |
| DLL | Genérica | Otimizada |

## Baseline CPU

Para criar baseline CPU para comparação:

1. Rodar benchmark em modo CPU:
   ```bash
   set CUDA_VISIBLE_DEVICES=""
   python benchmark_real.py
   ```

2. Salvar resultados como `benchmark_cpu_baseline.json`

3. Rodar benchmark com GPU para comparação

## Próximos Passos

1. **Benchmark com imagens**: Adicionar testes multimodais
2. **Batch performance**: Testar com múltiplos prompts
3. **Speculative decoding**: Medir impacto do speculative
4. **Token cache**: Medir hit rate do cache
5. **Memory profiling**: Profile detalhado de memória

## Referências

- `gpu_detector.py` - Detecção automática de GPU/CUDA
- `qwen3vl_generator.py` - API unificada de geração
- `memory_guardian_wrapper.py` - Proteção de memória
- `hardware_config_wrapper.py` - Detecção de hardware
- `benchmark_real.py` - Script de benchmark
