# Hardware Detector

Componente especializado para detecção de hardware e configuração automática de inferência.

## Visão Geral

O `HardwareDetector` extrai a lógica de detecção de hardware do `Qwen3VLGenerator` para um componente reutilizável, testável e independente.

## Funcionalidades

- **Detecção de RAM**: Usa APIs nativas do sistema operacional (Windows, Linux, macOS)
- **Detecção de VRAM**: Consulta GPUs NVIDIA via `nvidia-smi`
- **Detecção de CPU Threads**: Usa `os.cpu_count()` com fallback seguro
- **Detecção de CUDA**: Verifica disponibilidade de DLLs CUDA
- **Classificação de Hardware**: Categoriza em 'low', 'medium', ou 'high'
- **Configuração Recomendada**: Gera configurações otimizadas baseadas no hardware

## Uso

### Básico

```python
from inference_pio.models.qwen3_vl_2b.utils import (
    HardwareDetector,
    HardwareInfo,
    HardwareConfig
)

# Criar detector
detector = HardwareDetector()

# Detectar hardware
info = detector.detect()
print(f"RAM: {info.ram_gb:.1f}GB")
print(f"VRAM: {info.vram_gb:.1f}GB")
print(f"Classificação: {info.classification}")

# Obter configuração recomendada
config = detector.get_recommended_config()
print(f"Batch Size: {config.batch_size}")
print(f"Speculative K: {config.speculative_k}")
```

### Integração com Qwen3VLGenerator

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
from inference_pio.models.qwen3_vl_2b.utils import HardwareDetector

# O Qwen3VLGenerator já usa HardwareDetector internamente
generator = Qwen3VLGenerator("path/to/model")

# Hardware info está disponível
print(generator.hardware_info)
print(generator.config)
```

## Dataclasses

### HardwareInfo

Informações de hardware detectado:

```python
@dataclass
class HardwareInfo:
    ram_gb: float          # RAM total em GB
    vram_gb: float         # VRAM total em GB
    cpu_threads: int       # Número de threads CPU
    has_cuda: bool         # True se CUDA disponível
    classification: str    # 'low', 'medium', 'high'
```

### HardwareConfig

Configuração recomendada para inferência:

```python
@dataclass
class HardwareConfig:
    batch_size: int          # Batch size recomendado
    speculative_k: int       # Tokens para speculative decoding
    kv_cache_size: int       # Tamanho do cache KV
    token_cache_size: int    # Tamanho do cache de tokens
    enable_flash_attn: bool  # Habilitar flash attention
    enable_gqa: bool         # Habilitar grouped-query attention
```

## Classificação de Hardware

A classificação é baseada na memória total (RAM + VRAM):

| Classificação | Memória Total | Configurações Típicas |
|--------------|---------------|----------------------|
| `low` | < 4GB | batch_size=1, speculative_k=2 |
| `medium` | 4-8GB | batch_size=8, speculative_k=4 |
| `high` | ≥ 8GB | batch_size=16, speculative_k=6 |

## Configurações por Classificação

### Hardware Baixo (low)

- **RAM**: 2-4GB
- **Batch Size**: 1
- **Speculative K**: 2
- **KV Cache**: 256
- **Token Cache**: 1000
- **Flash Attention**: Desativado
- **GQA**: Ativado

### Hardware Médio (medium)

- **RAM**: 4-8GB
- **Batch Size**: 8
- **Speculative K**: 4
- **KV Cache**: 512
- **Token Cache**: 5000
- **Flash Attention**: Ativado
- **GQA**: Ativado

### Hardware Alto (high)

- **RAM**: 8GB+
- **Batch Size**: 16
- **Speculative K**: 6
- **KV Cache**: 1024
- **Token Cache**: 10000
- **Flash Attention**: Ativado
- **GQA**: Ativado

## Métodos Privados de Detecção

### `_get_ram_gb()`

Detecta RAM total usando APIs nativas:
- **Windows**: `GlobalMemoryStatusEx` via ctypes
- **Linux**: Leitura de `/proc/meminfo`
- **macOS**: `sysctl hw.memsize`
- **Fallback**: 8.0 GB

### `_get_vram_gb()`

Detecta VRAM via `nvidia-smi`:
- Executa `nvidia-smi --query-gpu=memory.total`
- Soma VRAM de todas GPUs se múltiplas
- **Fallback**: 0.0 GB

### `_get_cpu_threads()`

Detecta threads CPU:
- Usa `os.cpu_count()`
- **Fallback**: 4 threads

### `_has_cuda_available()`

Verifica disponibilidade de CUDA:
1. Tenta `gpu_detector.is_cuda_available()`
2. Tenta carregar DLLs `cudart64_*` (Windows)
3. Tenta carregar `libcudart.so` (Linux)
- **Retorno**: True/False

## Testes Unitários

Os testes estão em `tests/unit/test_hardware_detector.py`:

```bash
python -m pytest tests/unit/test_hardware_detector.py -v
```

### Cobertura de Testes

- ✅ `test_detect_returns_hardware_info()`
- ✅ `test_detect_classification_low_medium_high()`
- ✅ `test_get_recommended_config_low_hardware()`
- ✅ `test_get_recommended_config_medium_hardware()`
- ✅ `test_get_recommended_config_high_hardware()`
- ✅ `test_get_ram_gb_windows()` (mock)
- ✅ `test_get_ram_gb_linux()` (mock)
- ✅ `test_get_vram_gb_with_nvidia_smi()` (mock)
- ✅ `test_get_vram_gb_without_nvidia_smi()`
- ✅ `test_has_cuda_available_with_cuda()` (mock)
- ✅ `test_has_cuda_available_without_cuda()`

## Logging

O componente usa logging estruturado:

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
```

Logs de exemplo:
```
INFO: HardwareDetector:Inicializando HardwareDetector...
INFO: HardwareDetector:Detectando hardware...
INFO: HardwareDetector:Hardware detectado: RAM=8.0GB, VRAM=2.0GB, CPU Threads=8, CUDA=True, Class=high
INFO: HardwareDetector:Configurando parâmetros baseados em hardware...
INFO: HardwareDetector:  → Hardware classificado como ALTO (8GB+)
```

## Dependências

- **Python**: 3.8+
- **Bibliotecas**: Apenas stdlib (os, platform, ctypes, logging, dataclasses)
- **Opcional**: `nvidia-smi` na PATH para detecção de VRAM

## Compatibilidade

- **Windows**: ✅ Suportado (GlobalMemoryStatusEx, nvidia-smi)
- **Linux**: ✅ Suportado (/proc/meminfo, nvidia-smi)
- **macOS**: ✅ Suportado (sysctl, sem VRAM)

## Exemplo Completo

```python
#!/usr/bin/env python3
"""Exemplo completo de uso do HardwareDetector."""

from inference_pio.models.qwen3_vl_2b.utils import HardwareDetector

def main():
    # Criar detector
    detector = HardwareDetector()
    
    # Detectar hardware
    info = detector.detect()
    
    print("=" * 50)
    print("DETECÇÃO DE HARDWARE")
    print("=" * 50)
    print(f"RAM:           {info.ram_gb:.1f} GB")
    print(f"VRAM:          {info.vram_gb:.1f} GB")
    print(f"CPU Threads:   {info.cpu_threads}")
    print(f"CUDA:          {'Sim' if info.has_cuda else 'Não'}")
    print(f"Classificação: {info.classification.upper()}")
    
    # Obter configuração
    config = detector.get_recommended_config()
    
    print("\n" + "=" * 50)
    print("CONFIGURAÇÃO RECOMENDADA")
    print("=" * 50)
    print(f"Batch Size:        {config.batch_size}")
    print(f"Speculative K:     {config.speculative_k}")
    print(f"KV Cache Size:     {config.kv_cache_size}")
    print(f"Token Cache Size:  {config.token_cache_size}")
    print(f"Flash Attention:   {'Ativado' if config.enable_flash_attn else 'Desativado'}")
    print(f"GQA:               {'Ativado' if config.enable_gqa else 'Desativado'}")
    print("=" * 50)

if __name__ == "__main__":
    main()
```

## Migração

### Antes (código duplicado no Qwen3VLGenerator)

```python
# No Qwen3VLGenerator
@dataclass
class HardwareInfo:
    ram_gb: float
    vram_gb: float
    cpu_threads: int
    has_cuda: bool
    classification: str

def _detect_hardware(self):
    # ... implementação ...
```

### Depois (componente reutilizável)

```python
# Importar do módulo utils
from inference_pio.models.qwen3_vl_2b.utils import HardwareInfo, HardwareConfig

# Usar detector especializado
detector = HardwareDetector()
info = detector.detect()
config = detector.get_recommended_config()
```

## Arquitetura

```
src/inference_pio/models/qwen3_vl_2b/
├── utils/
│   ├── __init__.py              # Exporta HardwareDetector
│   └── hardware_detector.py     # Componente principal
├── qwen3vl_generator.py         # Usa HardwareDetector
└── tests/
    └── unit/
        └── test_hardware_detector.py  # Testes unitários
```

## Princípios de Design

1. **Single Responsibility**: Apenas detecção de hardware
2. **DRY (Don't Repeat Yourself)**: Código extraído do generator
3. **Testability**: Métodos privados testáveis via mocks
4. **Zero Dependencies**: Apenas Python stdlib
5. **Backward Compatible**: Qwen3VLGenerator continua funcionando

## Futuro

Possíveis melhorias:
- [ ] Suporte para AMD GPUs (via rocm-smi)
- [ ] Detecção de Apple Silicon (Metal)
- [ ] Cache de resultados de detecção
- [ ] Detecção em tempo real de mudanças de hardware
- [ ] Configurações customizáveis por usuário

## Licença

Apache License 2.0 (mesma do projeto principal)
