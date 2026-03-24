# TDD Tests - Flash Attention (Pure C++)

Framework de testes TDD em C++ puro para Flash Attention, sem dependências externas.

## Requisitos

- **CUDA Toolkit**: 12.9+
- **Compilador**: NVCC
- **GPU**: Compatível com sm_61 ou superior
- **Sistema**: Windows, Linux, ou macOS

## Estrutura de Arquivos

```
test_flash_attention_pure/
├── test_flash_attention.cu    # Código fonte dos testes
├── build_tests.bat            # Script de build (Windows)
├── build_tests.sh             # Script de build (Linux/macOS)
└── README.md                  # Esta documentação
```

## Categorias de Testes

### 1. Memory Allocation Tests (4 testes)
- `test_memory_allocation_basic` - Alocação básica de memória CUDA
- `test_memory_allocation_zero` - Alocação com zero-initialization
- `test_memory_allocation_large` - Alocação de grandes buffers (10MB)
- `test_memory_allocation_multiple` - Múltiplas alocações simultâneas

### 2. Kernel Launch Tests (4 testes)
- `test_kernel_launch_simple` - Lançamento de kernel simples
- `test_kernel_launch_add` - Kernel de soma de vetores
- `test_kernel_launch_scale` - Kernel de multiplicação por escalar
- `test_kernel_launch_multi_block` - Lançamento com múltiplos blocks

### 3. Numerical Correctness Tests (4 testes)
- `test_numerical_softmax_basic` - Softmax numérico básico
- `test_numerical_attention_simple` - Atenção simples 2x2
- `test_numerical_float_precision` - Precisão de ponto flutuante
- `test_numerical_zero_operations` - Operações com zeros

### 4. Performance Tests (3 testes)
- `test_performance_kernel_simple` - Performance de kernel simples
- `test_performance_vector_add` - Performance de soma de vetores
- `test_performance_memory_throughput` - Throughput de memória H2D/D2H

### 5. Edge Case Tests (5 testes)
- `test_edge_case_empty_tensor` - Tensor vazio (size = 0)
- `test_edge_case_single_element` - Tensor de tamanho 1
- `test_edge_case_extreme_values` - Valores extremos de float
- `test_edge_case_multiple_streams` - Múltiplos CUDA streams
- `test_edge_case_kernel_error_handling` - Tratamento de erro de kernel

### 6. Integration Tests (2 testes)
- `test_integration_full_pipeline` - Pipeline completo de operações
- `test_integration_multiple_iterations` - Múltiplas iterações

## Build (Windows)

```batch
cd tests\test_flash_attention_pure
build_tests.bat
```

## Build (Linux/macOS)

```bash
cd tests/test_flash_attention_pure
chmod +x build_tests.sh
./build_tests.sh
```

## Build Manual

### Windows

```batch
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set PATH=%CUDA_PATH%\bin;%PATH%

nvcc -arch=sm_61 -O3 --use_fast_math -o test_flash_attention.exe test_flash_attention.cu
```

### Linux/macOS

```bash
export CUDA_PATH=/usr/local/cuda
export PATH=$CUDA_PATH/bin:$PATH

nvcc -arch=sm_61 -O3 --use_fast_math -o test_flash_attention test_flash_attention.cu
```

## Execução

```bash
# Windows
test_flash_attention.exe

# Linux/macOS
./test_flash_attention
```

## Saída Esperada

```
======================================================================
TDD TESTS - Flash Attention (Pure C++)
======================================================================
CUDA Runtime Version: 12090
Total Tests: 22
======================================================================

Device: NVIDIA GeForce RTX 3090
Compute Capability: 8.6
Total Global Memory: 24.00 GB
======================================================================


============================================================
CATEGORY: Memory
============================================================
[TEST] test_memory_allocation_basic...
[PASS]
[TEST] test_memory_allocation_zero...
[PASS]
...

======================================================================
SUMMARY
======================================================================
Total:  22
Passed: 22
Failed: 0
======================================================================

[SUCCESS] All tests passed!
```

## Macros de Teste

### TEST_ASSERT
```cpp
TEST_ASSERT(condition, message)
```
Falha se `condition` for falso.

### TEST_ASSERT_NEAR
```cpp
TEST_ASSERT_NEAR(a, b, eps, message)
```
Falha se `|a - b| > eps`.

### TEST_ASSERT_CUDA
```cpp
TEST_ASSERT_CUDA(err, message)
```
Falha se `err` não for `cudaSuccess`.

### TEST_BEGIN / TEST_END
```cpp
TEST_BEGIN("test_name")
// ... código do teste ...
TEST_END
```

## Adicionando Novos Testes

1. Crie uma função de teste seguindo o padrão:
```cpp
int test_my_new_test() {
    TEST_BEGIN("test_my_new_test");
    
    // Setup
    // ...
    
    // Test assertions
    TEST_ASSERT(condition, "message");
    TEST_ASSERT_NEAR(a, b, eps, "message");
    TEST_ASSERT_CUDA(err, "message");
    
    // Cleanup
    // ...
    
    TEST_END;
}
```

2. Adicione o teste à lista `test_cases[]`:
```cpp
TestCase test_cases[] = {
    // ...
    {"test_my_new_test", test_my_new_test, "Category"},
};
```

3. Atualize o número de categorias se necessário.

## Configuração de Arquitetura

Ajuste a arquitetura CUDA conforme sua GPU:

| GPU | Arquitetura | Flag NVCC |
|-----|-------------|-----------|
| GTX 10xx | sm_61 | `-arch=sm_61` |
| RTX 20xx | sm_75 | `-arch=sm_75` |
| A100 | sm_80 | `-arch=sm_80` |
| RTX 30xx | sm_86 | `-arch=sm_86` |
| RTX 40xx | sm_89 | `-arch=sm_89` |
| H100 | sm_90 | `-arch=sm_90` |

## Troubleshooting

### Erro: "nvcc not found"
- Verifique se o CUDA Toolkit está instalado
- Adicione o binário do CUDA ao PATH

### Erro: "no CUDA device available"
- Verifique se há uma GPU NVIDIA instalada
- Verifique se os drivers estão atualizados

### Erro: "shared memory exceeds device limit"
- Reduza o tamanho do tile ou block
- Verifique as especificações da sua GPU

### Testes falhando com erro de precisão
- Ajuste `FA_EPSILON` para valores menos rigorosos
- Verifique se a GPU está usando precisão correta

## Limitações Conhecidas

1. **Sem testes de backward pass** - Apenas forward pass é testado
2. **Sem testes de causal mask** - Mask causal não é testada
3. **Sem testes multi-GPU** - Apenas single-GPU é suportado

## Próximos Passos

- [ ] Adicionar testes para Flash Attention V2
- [ ] Adicionar testes para Flash Attention V3
- [ ] Adicionar testes de backward pass
- [ ] Adicionar testes de causal mask
- [ ] Adicionar testes multi-GPU
- [ ] Adicionar testes de precisão mista (FP16)

## Licença

Apache License 2.0 - Inference PIO Team

## Autor

Desenvolvido por Inference PIO Team
Data: 2026-03-16
