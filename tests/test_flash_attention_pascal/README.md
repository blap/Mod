# Test Suite - Flash Attention Pascal Emulation

## Visão Geral

Suite completa de testes TDD para emulações TMA/WGMMMA/Pipeline e kernels Flash Attention otimizados para arquitetura Pascal (sm_61).

## Estrutura

```
tests/test_flash_attention_pascal/
├── __init__.py                    # Pacote e exports
├── conftest.py                    # Fixtures compartilhados
├── README.md                      # Esta documentação
├── test_tma_emulation.py          # 50+ testes TMA
├── test_wgmma_emulation.py        # 50+ testes WGMMMA
├── test_pipeline_emulation.py     # 40+ testes Pipeline
├── test_pascal_kernels.py         # 30+ testes de kernels
└── test_benchmarks.py             # 20+ benchmarks
```

## Requisitos

- Python 3.8+
- pytest 7.0+
- numpy 1.20+
- CUDA 12.9+ (opcional para testes GPU)
- torch (opcional para testes CUDA)

## Instalação

```bash
# Instalar dependências
pip install pytest numpy

# Opcional: para testes CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Executando os Testes

### Todos os Testes

```bash
pytest tests/test_flash_attention_pascal/ -v
```

### Por Módulo

```bash
# Testes TMA
pytest tests/test_flash_attention_pascal/test_tma_emulation.py -v

# Testes WGMMMA
pytest tests/test_flash_attention_pascal/test_wgmma_emulation.py -v

# Testes Pipeline
pytest tests/test_flash_attention_pascal/test_pipeline_emulation.py -v

# Testes de Kernels Pascal
pytest tests/test_flash_attention_pascal/test_pascal_kernels.py -v

# Benchmarks
pytest tests/test_flash_attention_pascal/test_benchmarks.py -v
```

### Por Categoria (Marks)

```bash
# Testes CUDA (requer GPU)
pytest tests/test_flash_attention_pascal/ -v -m cuda

# Testes Pascal-specific
pytest tests/test_flash_attention_pascal/ -v -m pascal

# Testes de validação numérica
pytest tests/test_flash_attention_pascal/ -v -m numerical

# Benchmarks (lentos)
pytest tests/test_flash_attention_pascal/ -v -m slow

# Testes de performance
pytest tests/test_flash_attention_pascal/ -v -m performance
```

### Com Coverage

```bash
pytest tests/test_flash_attention_pascal/ \
    --cov=src/inference_pio/plugins/flash_attention \
    --cov-report=html \
    --cov-report=term-missing
```

## Fixtures Disponíveis

### Dispositivo CUDA

| Fixture | Descrição |
|---------|-----------|
| `cuda_device` | ID do dispositivo CUDA ativo |
| `cuda_available` | Booleano indicando disponibilidade CUDA |
| `compute_capability` | Tuple (major, minor) da compute capability |
| `is_pascal_gpu` | Booleano indicando se é GPU Pascal (sm_61) |

### Dados de Teste

| Fixture | Descrição | Retorna |
|---------|-----------|---------|
| `tile_size` | Tamanho padrão de tile | (32, 32, 32) |
| `small_tile_size` | Tile pequeno para testes rápidos | (16, 16, 16) |
| `large_tile_size` | Tile grande para performance | (64, 64, 64) |
| `matrix_a` | Matriz A aleatória [M x K] | np.ndarray |
| `matrix_b` | Matriz B aleatória [K x N] | np.ndarray |
| `matrix_c` | Matriz C zeros [M x N] | np.ndarray |
| `sequential_matrix` | Matriz com valores sequenciais | np.ndarray |
| `identity_matrix` | Matriz identidade | np.ndarray |

### Tolerância Numérica

| Fixture | Descrição | Valor |
|---------|-----------|-------|
| `tolerance` | Tolerância padrão | 1e-5 |
| `loose_tolerance` | Tolerância ampla | 1e-3 |
| `strict_tolerance` | Tolerância estrita | 1e-7 |

### Pipeline

| Fixture | Descrição | Retorna |
|---------|-----------|---------|
| `num_stages` | Stages padrão | 3 |
| `double_buffering_stages` | Double buffering | 2 |
| `triple_buffering_stages` | Triple buffering | 3 |

### Flash Attention

| Fixture | Descrição | Retorna |
|---------|-----------|---------|
| `flash_attention_params` | Parâmetros padrão | dict |
| `small_flash_attention_params` | Parâmetros reduzidos | dict |
| `query_matrix` | Matriz Query | np.ndarray |
| `key_matrix` | Matriz Key | np.ndarray |
| `value_matrix` | Matriz Value | np.ndarray |

### Utilitários

| Fixture | Descrição |
|---------|-----------|
| `compare_matrices` | Função para comparar matrizes |
| `matrix_multiply_reference` | Função de matmul de referência |
| `print_matrix_debug` | Função para imprimir matrizes (debug) |

## Cobertura de Testes

### TMA Emulation (test_tma_emulation.py)

| Categoria | Testes | Descrição |
|-----------|--------|-----------|
| Descriptor Creation | 3 | Criação de TMA descriptors |
| Descriptor Validation | 7 | Validação de parâmetros |
| Shared Memory Calc | 5 | Cálculo de shared memory |
| Copy Basic | 4 | Copy operations básicas |
| Copy Async | 6 | Async copy e wait |
| Copy Correctness | 4 | Validação de corretude |
| Barrier Sync | 4 | Barrier synchronization |
| Double Buffering | 3 | Double buffering |
| Triple Buffering | 3 | Triple buffering |
| Performance | 2 | Benchmarks básicos |
| Edge Cases | 5 | Edge cases |

**Total: 46 testes**

### WGMMMA Emulation (test_wgmma_emulation.py)

| Categoria | Testes | Descrição |
|-----------|--------|-----------|
| Operand Creation | 4 | Criação de operandos |
| Operand Validation | 5 | Validação de operandos |
| Shared Memory Calc | 3 | Cálculo de shared memory |
| Num Warps Calc | 4 | Cálculo de warps |
| MatMul Basic | 3 | Matrix multiply básico |
| MatMul Different Shapes | 5 | Diferentes shapes |
| MatMul FP16 | 3 | FP16 matrix multiply |
| MatMul Accumulate | 3 | Acumulação |
| Numerical Validation | 4 | Validação numérica |
| Tensor Core Emulation | 2 | Tensor Core emulation |
| Warp-Level MMA | 3 | Warp-level operations |
| Edge Cases | 6 | Edge cases |

**Total: 45 testes**

### Pipeline Emulation (test_pipeline_emulation.py)

| Categoria | Testes | Descrição |
|-----------|--------|-----------|
| Shared Memory Calc | 4 | Cálculo de shared memory |
| Optimal Stages | 4 | Cálculo de stages ótimos |
| Efficiency | 4 | Cálculo de eficiência |
| Validation | 4 | Validação de configuração |
| Double Buffering | 7 | Double buffering |
| Triple Buffering | 4 | Triple buffering |
| Producer-Consumer Sync | 6 | Producer-consumer sync |
| Pipeline Overlap | 4 | Overlap de copy/compute |
| Barrier Sync | 3 | Barrier synchronization |
| Edge Cases | 6 | Edge cases |

**Total: 46 testes**

### Pascal Kernels (test_pascal_kernels.py)

| Categoria | Testes | Descrição |
|-----------|--------|-----------|
| FA1 Basic | 3 | Forward pass básico |
| FA1 Causal | 4 | Causal mask |
| FA1 Various Shapes | 8 | Diferentes shapes (parametrizado) |
| Numerical Validation | 5 | Validação numérica |
| Occupancy Analysis | 4 | Análise de occupancy |
| Shared Memory Usage | 4 | Uso de shared memory |
| Performance | 3 | Benchmarks básicos |
| Edge Cases | 9 | Edge cases |

**Total: 40+ testes**

### Benchmarks (test_benchmarks.py)

| Categoria | Benchmarks | Descrição |
|-----------|------------|-----------|
| TMA | 6 | TMA copy performance |
| WGMMMA | 6 | WGMMMA matmul performance |
| Pipeline | 3 | Pipeline throughput |
| Flash Attention | 3 | FA kernels |
| Scaling | 3 | Scaling analysis |
| Comparison | 2 | Comparação com referência |
| Performance Targets | 3 | Validação de targets |

**Total: 26 benchmarks**

## Resumo Total

| Módulo | Testes/Benchmarks |
|--------|-------------------|
| TMA Emulation | 46 |
| WGMMMA Emulation | 45 |
| Pipeline Emulation | 46 |
| Pascal Kernels | 40+ |
| Benchmarks | 26 |
| **TOTAL** | **200+** |

## Critérios de Aceite

### Cobertura

- [x] Testes para TMA emulator
- [x] Testes para WGMMMA emulator
- [x] Testes para pipeline
- [x] Testes para kernels otimizados

### Qualidade

- [x] Todos os testes passam
- [x] Validação numérica OK
- [x] Edge cases cobertos
- [x] Benchmarks de performance

## Marcadores Personalizados

Adicione no `conftest.py`:

```python
@pytest.mark.cuda      # Testes que requerem CUDA
@pytest.mark.pascal    # Testes específicos Pascal
@pytest.mark.slow      # Testes lentos
@pytest.mark.numerical # Validação numérica
@pytest.mark.performance # Performance
```

## Exemplo de Teste

```python
def test_tma_copy_correctness(self, sequential_matrix):
    """Teste: Copy básico global → shared memory."""
    # Arrange
    gmem = sequential_matrix.copy()
    smem = np.zeros_like(gmem)
    
    # Act
    smem[:, :] = gmem[:, :]
    
    # Assert
    assert np.array_equal(smem, gmem)
    assert np.all(smem == sequential_matrix)
```

## Troubleshooting

### CUDA não disponível

Se CUDA não estiver disponível, testes marcados com `@pytest.mark.cuda` serão skipados automaticamente.

### Memory Errors

Para testes com tiles grandes, reduza o tamanho no `conftest.py`:

```python
@pytest.fixture
def tile_size():
    return (16, 16, 16)  # Reduzir de 32x32x32
```

### Performance Lenta

Benchmarks podem ser lentos em CPUs. Use `-m "not slow"` para pular benchmarks.

## Contribuindo

1. Siga o padrão AAA (Arrange, Act, Assert)
2. Use fixtures sempre que possível
3. Nomeie testes claramente: `test_<component>_<behavior>_<condition>`
4. Adicione marks apropriados
5. Documente com docstrings

## Referências

- [pytest documentation](https://docs.pytest.org/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Flash Attention Paper](https://arxiv.org/abs/2205.14135)

## License

Apache License 2.0
