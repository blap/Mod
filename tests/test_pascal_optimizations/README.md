# Suite TDD - Otimizações Pascal (Registers & Occupancy)

## Visão Geral

Suite de testes TDD completa para validar otimizações de CUDA kernels para arquitetura Pascal (sm_61).

## Estrutura de Arquivos

```
tests/test_pascal_optimizations/
├── conftest.py              # Fixtures reutilizáveis
├── test_registers.py        # Testes de register usage
├── test_occupancy.py        # Testes de occupancy
├── test_shared_memory.py    # Testes de shared memory
├── test_performance.py      # Testes de performance
├── test_numerical.py        # Testes de validação numérica
└── README.md                # Esta documentação
```

## Requisitos

- **CUDA**: 11.8+
- **PyTorch**: 2.0+
- **pytest**: 7.0+
- **pytest-cov**: Para cobertura de código
- **NVCC**: Compilador CUDA

## Instalação

```bash
# Instalar dependências
pip install pytest pytest-cov numpy torch

# Verificar instalação CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

## Executando os Testes

### Todos os testes

```bash
pytest tests/test_pascal_optimizations/ -v
```

### Testes específicos

```bash
# Registers
pytest tests/test_pascal_optimizations/test_registers.py -v

# Occupancy
pytest tests/test_pascal_optimizations/test_occupancy.py -v

# Shared Memory
pytest tests/test_pascal_optimizations/test_shared_memory.py -v

# Performance
pytest tests/test_pascal_optimizations/test_performance.py -v -s

# Validação Numérica
pytest tests/test_pascal_optimizations/test_numerical.py -v
```

### Com cobertura

```bash
pytest tests/test_pascal_optimizations/ -v --cov=. --cov-report=html
```

### Testes marcados

```bash
# Apenas testes Pascal
pytest -m pascal -v

# Apenas testes de performance
pytest -m performance -v

# Apenas testes numéricos
pytest -m numerical -v
```

## Critérios de Aceite

### Registers

| Critério | Target | Status |
|----------|--------|--------|
| Registers por thread | < 64 | ✓ |
| Registers mínimo | >= 24 | ✓ |
| Compilação verbose | Output extraído | ✓ |

### Occupancy

| Critério | Target | Status |
|----------|--------|--------|
| Occupancy mínimo | > 50% | ✓ |
| Occupancy ótimo | > 75% | ✓ |
| Warps por SM | <= máximo | ✓ |

### Shared Memory

| Critério | Target | Status |
|----------|--------|--------|
| Shared memory | < 48KB | ✓ |
| Margem segurança | 20% | ✓ |
| Double buffering | Suportado | ✓ |

### Performance

| Critério | Target | Status |
|----------|--------|--------|
| Speedup vs baseline | > 3x | ⚠ |
| Throughput | > 1M tokens/s | ⚠ |
| Latency | < 10ms | ⚠ |

> ⚠ **Nota**: Métricas de performance requerem kernel Pascal compilado

### Validação Numérica

| Critério | Target | Status |
|----------|--------|--------|
| Sem NaN | 100% | ✓ |
| Sem Inf | 100% | ✓ |
| Precisão | < 1e-5 | ✓ |
| Causal mask | Funcional | ✓ |

## Fixtures Disponíveis

### Device

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `cuda_available` | CUDA disponível | bool |
| `cuda_device` | Device ID | int |
| `device_properties` | Propriedades do device | DeviceProperties |
| `is_pascal_gpu` | É GPU Pascal | bool |
| `compute_capability` | Compute capability | str |

### Compilação

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `nvcc_path` | Caminho NVCC | str |
| `nvcc_compiler` | Config compilação | dict |
| `pascal_kernel_path` | Caminho kernel | Path |
| `compile_kernel` | Função compilação | callable |
| `extract_register_count` | Extrai registers | callable |

### Registers

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `target_registers_min` | Mínimo registers | 24 |
| `target_registers_max` | Máximo registers | 63 |
| `optimal_registers` | Registers ótimos | 32 |

### Occupancy

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `target_occupancy_min` | Occupancy mínimo | 0.50 |
| `optimal_occupancy` | Occupancy ótimo | 0.75 |
| `threads_per_block` | Threads por block | 512 |
| `blocks_per_sm` | Blocks por SM | 2 |
| `calculate_occupancy` | Calcula occupancy | callable |

### Shared Memory

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `shared_memory_limit` | Limite shared mem | 48KB |
| `shared_memory_optimal` | Shared mem ótima | 32KB |
| `tile_sizes` | Tile sizes | dict |

### Performance

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `performance_warmup` | Warmup iterations | 5 |
| `performance_iterations` | Benchmark iterations | 10 |
| `target_speedup` | Speedup target | 3.0x |
| `flash_attention_shapes` | Shapes para teste | list |

### Validação Numérica

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `numerical_tolerance` | Tolerância padrão | 1e-5 |
| `loose_tolerance` | Tolerância ampla | 1e-3 |
| `strict_tolerance` | Tolerância estrita | 1e-7 |

## Marks Disponíveis

| Mark | Descrição |
|------|-----------|
| `cuda` | Requer CUDA |
| `pascal` | Específico Pascal (sm_61) |
| `registers` | Testes de registers |
| `occupancy` | Testes de occupancy |
| `shared_memory` | Testes de shared memory |
| `performance` | Testes de performance |
| `numerical` | Testes numéricos |
| `slow` | Testes lentos |

## Exemplo de Teste

```python
import pytest
from conftest import DeviceProperties

@pytest.mark.registers
@pytest.mark.pascal
@pytest.mark.cuda
def test_registers_per_thread(
    pascal_kernel_path: Path,
    nvcc_compiler: dict,
    compile_kernel: callable,
    extract_register_count: callable,
    target_registers_min: int,
    target_registers_max: int
):
    """Testar que registers < 64 por thread."""
    if not pascal_kernel_path.exists():
        pytest.skip(f"Kernel file not found: {pascal_kernel_path}")
    
    # Compilar com verbose
    flags = nvcc_compiler["base_flags"]
    success, stdout, stderr = compile_kernel(pascal_kernel_path, flags)
    
    # Extrair register count
    registers = extract_register_count(stderr)
    
    if registers is None:
        pytest.skip("Não foi possível extrair register count")
    
    # Validar
    assert registers < target_registers_max
    assert registers >= target_registers_min
    
    print(f"✓ Registers: {registers}")
```

## Troubleshooting

### CUDA não disponível

```bash
# Verificar drivers
nvidia-smi

# Verificar CUDA
nvcc --version

# Verificar PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### NVCC não encontrado

```bash
# Adicionar ao PATH (Windows)
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%

# Ou Linux
export PATH=/usr/local/cuda/bin:$PATH
```

### Testes de performance falhando

Os testes de performance requerem o kernel Pascal compilado. Se estiver usando torch como proxy:

```python
# Teste será informativo, não falha
print("⚠ Usando torch como proxy para kernel Pascal")
```

## Relatório de Cobertura

Gerar relatório HTML:

```bash
pytest tests/test_pascal_optimizations/ --cov=. --cov-report=html
```

Abrir relatório:

```bash
# Windows
start htmlcov\index.html

# Linux
xdg-open htmlcov/index.html
```

## Integração Contínua

Exemplo de workflow GitHub Actions:

```yaml
name: CUDA Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: self-hosted
    steps:
      - uses: actions/checkout@v2
      
      - name: Setup CUDA
        uses: Jimver/cuda-toolkit@v0.2.11
      
      - name: Install dependencies
        run: pip install pytest pytest-cov torch
      
      - name: Run tests
        run: pytest tests/test_pascal_optimizations/ -v --cov
```

## Referências

- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA Occupancy Calculator](https://docs.nvidia.com/cuda/cuda-occupancy-calculator/)
- [Flash Attention Paper](https://arxiv.org/abs/2205.14135)
- [PyTorch CUDA API](https://pytorch.org/docs/stable/cuda.html)

## Contribuição

1. Criar branch feature
2. Adicionar testes
3. Validar cobertura > 90%
4. Submit PR

## License

Apache 2.0 - Inference PIO Team
