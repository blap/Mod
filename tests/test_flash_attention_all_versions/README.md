# Testes Flash Attention - Todas as Versões (V1, V2, V3, V4)

## Visão Geral

Esta suíte de testes valida as 4 versões do Flash Attention com 15 otimizações cada:
- **V1**: Implementação básica tiled com otimizações nível básico
- **V2**: Tiling otimizado com register sharing
- **V3**: Warp specialization avançado
- **V4**: Hopper/Blackwell emulado para Pascal (sm_61)

## Estrutura dos Testes

```
test_flash_attention_all_versions/
├── README.md                           # Este arquivo
├── test_correctness_v1_v2_v3_v4.py     # Testes Python com ctypes
├── test_correctness_cuda.cu            # Testes CUDA nativos
├── test_equivalence.py                 # Valida equivalência entre versões
├── test_edge_cases.py                  # Casos de borda
└── test_optimizations.py               # Valida 15 otimizações individualmente
```

## Pré-requisitos

- CUDA Toolkit 12.9+
- Python 3.8+
- unittest (built-in)
- numpy (opcional, para referência)
- DLLs compiladas em `build/`:
  - `flash_attention_pascal.dll` (V1)
  - `flash_attention_pascal_optimized.dll` (V2)
  - `flash_attention_pascal_v3.dll` (V3)
  - `flash_attention_pascal_optimized_v4.dll` (V4)

## Execução dos Testes

### Testes Python (unittest)

```bash
# Executar todos os testes Python
cd tests/test_flash_attention_all_versions
python -m unittest discover -v

# Executar teste específico
python test_correctness_v1_v2_v3_v4.py
python test_equivalence.py
python test_edge_cases.py
python test_optimizations.py
```

### Testes CUDA Nativos

```bash
# Compilar testes CUDA
nvcc -o test_correctness_cuda.exe test_correctness_cuda.cu ^
     -IC:\Users\Admin\Documents\GitHub\Mod\src ^
     -LC:\Users\Admin\Documents\GitHub\Mod\build ^
     -lflash_attention_pascal ^
     -lcudart -lcublas

# Executar
./test_correctness_cuda.exe
```

### Execução Completa

```bash
# Script de execução completa (Windows)
python run_all_tests.py

# Ou manualmente:
python -m unittest test_correctness_v1_v2_v3_v4.TestCorrectnessV1V2V3V4 -v
python -m unittest test_equivalence.TestEquivalence -v
python -m unittest test_edge_cases.TestEdgeCases -v
python -m unittest test_optimizations.TestOptimizations -v
```

## Tolerâncias Numéricas

| Precisão | Erro Relativo | Erro Absoluto |
|----------|---------------|---------------|
| FP32     | < 1e-5        | < 1e-6        |
| FP16     | < 1e-3        | < 1e-4        |
| FP8      | < 1e-2        | < 1e-3        |

## Casos de Teste

### 1. Corretude Funcional (`test_correctness_v1_v2_v3_v4.py`)

- **test_v1_forward_basic**: Forward pass V1 com shapes básicos
- **test_v2_forward_basic**: Forward pass V2 com shapes básicos
- **test_v3_forward_basic**: Forward pass V3 com shapes básicos
- **test_v4_forward_basic**: Forward pass V4 com shapes básicos
- **test_all_versions_output_valid**: Valida que output não contém NaN/Inf

### 2. Equivalência Entre Versões (`test_equivalence.py`)

- **test_v1_v2_equivalence**: V1 ≈ V2 dentro de tolerância
- **test_v2_v3_equivalence**: V2 ≈ V3 dentro de tolerância
- **test_v3_v4_equivalence**: V3 ≈ V4 dentro de tolerância
- **test_all_versions_equivalence**: Todas versões produzem resultados similares

### 3. Casos de Borda (`test_edge_cases.py`)

- **test_small_seq_len**: Seq len = 1, 2, 4
- **test_large_seq_len**: Seq len = 1024, 2048
- **test_head_dim_variations**: Head dim = 32, 64, 128, 256
- **test_batch_size_variations**: Batch = 1, 8, 16, 32
- **test_causal_mask**: Causal vs non-causal
- **test_gqa_mqa**: Grouped-Query e Multi-Query Attention
- **test_non_power_of_two**: Seq len não potência de 2

### 4. Estresse (`test_edge_cases.py`)

- **test_large_batch_stress**: Batch = 64, seq = 512
- **test_long_sequence_stress**: Seq = 2048, 4096
- **test_max_head_dim**: Head dim = 256

### 5. Otimizações Individuais (`test_optimizations.py`)

Para cada uma das 15 otimizações:

1. **TMA emulado**: Valida prefetch não altera resultados
2. **WGMMA emulado**: Valida register blocking correto
3. **Pipeline assíncrono**: Valida 2/3/4 estágios funcionam
4. **FP8 emulado**: Valida erro de quantização dentro do esperado
5. **Warp specialization**: Valida warps dedicados funcionam
6. **Circular buffer**: Valida wrap-around correto
7. **Async copy**: Valida overlap I/O e compute
8. **Block-sparse**: Valida padrões de sparsity
9. **Sliding window**: Valida janela deslizante
10. **Register blocking**: Valida blocking M/N/K
11. **Double/triple buffering**: Valida buffering múltiplo
12. **Prefetch assíncrono**: Valida prefetch distance
13. **Warp group specialization**: Valida grupos de warp
14. **Shared memory banking**: Valida padding anti-bank-conflict
15. **Causal mask otimizada**: Valida mask por thread

## Expected Outputs

### Sucesso

```
[TEST] test_v1_forward_basic... [PASS]
[TEST] test_v2_forward_basic... [PASS]
[TEST] test_v3_forward_basic... [PASS]
[TEST] test_v4_forward_basic... [PASS]
[TEST] test_v1_v2_equivalence... [PASS] (max_diff=1.2e-06 < 1e-05)
[TEST] test_v2_v3_equivalence... [PASS] (max_diff=2.3e-06 < 1e-05)
[TEST] test_v3_v4_equivalence... [PASS] (max_diff=3.4e-06 < 1e-05)
...
----------------------------------------------------------------------
Ran 45 tests in 12.345s

OK
```

### Falha

```
[TEST] test_v1_v2_equivalence... [FAIL]
  Expected: max_diff < 1e-05
  Actual: max_diff = 0.00234
  Details:
    V1 output mean: 0.123456
    V2 output mean: 0.125796
    Max diff at index 1234: V1=0.5678, V2=0.5701
...
----------------------------------------------------------------------
Ran 45 tests in 11.234s

FAILED (failures=1)
```

## Validação das 15 Otimizações

### Metodologia

Cada otimização é validada através de:

1. **Teste de corretude**: A otimização não altera resultados finais
2. **Teste de performance**: A otimização melhora performance (opcional)
3. **Teste de bounds**: Parâmetros da otimização dentro de limites válidos

### Exemplo: TMA Emulado

```python
def test_tma_emulation_correctness():
    """TMA emulado: prefetch não deve alterar resultados."""
    # Arrange: Criar inputs
    q, k, v = generate_qkv(batch=2, heads=4, seq=128, dim=64)
    
    # Act: Executar com e sem prefetch
    output_no_prefetch = run_v4(q, k, v, use_prefetch=False)
    output_with_prefetch = run_v4(q, k, v, use_prefetch=True)
    
    # Assert: Diferença < tolerância
    max_diff = np.max(np.abs(output_no_prefetch - output_with_prefetch))
    assert max_diff < 1e-5, f"TMA prefetch alterou resultados: {max_diff}"
```

## Troubleshooting

### DLL não encontrada

```
ERROR: DLL não encontrada: build/flash_attention_pascal.dll
```

**Solução**: Compilar DLLs:
```bash
cd src/inference_pio/plugins/flash_attention
.\build_flash_attention.bat
```

### CUDA out of memory

```
CUDA Error: out of memory
```

**Solução**: Reduzir batch size ou seq len nos testes de estresse.

### Erro numérico grande

```
[FAIL] test_v1_v2_equivalence - max_diff = 0.00234 > 1e-05
```

**Solução**:
1. Verificar se inputs são idênticos entre versões
2. Validar scale factor (1/sqrt(head_dim))
3. Checar causal mask implementation

## Integração CI/CD

```yaml
# .github/workflows/test-flash-attention.yml
name: Test Flash Attention

on: [push, pull_request]

jobs:
  test:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v3
      - name: Setup CUDA
        uses: Jimver/cuda-toolkit@v0.2.11
      - name: Build DLLs
        run: .\build_flash_attention.bat
      - name: Run Tests
        run: |
          cd tests/test_flash_attention_all_versions
          python -m unittest discover -v
```

## Referências

- [Flash Attention Paper](https://arxiv.org/abs/2205.14135)
- [Flash Attention 2 Paper](https://arxiv.org/abs/2307.08691)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Hopper Architecture](https://resources.nvidia.com/en-us-hopper-architecture)

## Autor

Inference PIO Team - 2026-03-17
