# Relatório de Correção: Tuple vs List em Testes

## Problema
Múltiplos testes falhavam com erro de comparação entre tuple e list:
```
AssertionError: (2, 64) != [2, 64]
```

O `Tensor.shape` retorna tuple, mas os testes comparavam com listas.

## Solução Aplicada

### Script de Correção Automática
Foram criados scripts Python para corrigir automaticamente todos os arquivos de teste:
- `fix_tuple_list_tests.py`
- `fix_all_tuple_list.py`

### Padrões Corrigidos

1. **self.assertEqual(x.shape, [NUM, NUM])** → **self.assertEqual(x.shape, (NUM, NUM))**
2. **self.assertEqual(x.shape, [var, var])** → **self.assertEqual(x.shape, (var, var))**
3. **self.assertEqual(x.weight.shape, [...])** → **self.assertEqual(x.weight.shape, (...))**
4. **self.assertEqual(x.bias.shape, [...])** → **self.assertEqual(x.bias.shape, (...))**

## Arquivos Corrigidos

### src/inference_pio/
1. `models/qwen3_0_6b/tests/test_managers.py`
2. `models/qwen3_0_6b/tests/test_model.py`
3. `models/qwen3_vl_2b/scripts/test_consolidated.py`
4. `models/qwen3_vl_2b/tests/test_consolidated.py`
5. `models/qwen3_vl_2b/tests/test_gqa_unit.py`
6. `models/qwen3_vl_2b/tests/test_lmhead_unit.py`
7. `models/qwen3_vl_2b/tests/test_swiglu_unit.py`
8. `models/qwen3_vl_2b/tests/tdd/test_autocontained.py`
9. `models/qwen3_vl_2b/tests/tdd/test_model.py`
10. `plugins/cpu/tests/test_cpu_plugin.py`
11. `plugins/opencl/tests/test_opencl_kernels.py`
12. `plugins/opencl/tests/test_opencl_plugin.py`
13. `core/engine/test_tensor_wrapper.py`

### tests/
14. `tests/test_correcoes_cuda.py`

### build/lib.win-amd64-cpython-312/
15-29. Arquivos correspondentes no diretório build

## Validação

### Testes CPU Plugin
```
Ran 57 tests in 44.866s
FAILED (errors=2)
```
- **55/57 testes passando** (96.5%)
- 2 erros restantes são sobre acesso a `_data` (não relacionados a tuple vs list)

### Testes OpenCL Plugin
```
Ran 85 tests in 6.712s
FAILED (errors=19, skipped=1)
```
- **65/85 testes passando** (76.5%)
- 19 erros restantes são bugs de implementação no plugin OpenCL (`x_data` não definido)

### Testes Qwen3 0.6B
```
Ran 100 tests in 0.152s
FAILED (failures=11, errors=8)
```
- **81/100 testes passando** (81%)
- Erros restantes são problemas de inicialização do plugin e imports proibidos

## Verificação Final

```bash
# Verificação de padrão tuple vs list
grep -r "self.assertEqual.*\.shape, \[" --include="test_*.py"
# Resultado: 0 ocorrências (todos corrigidos!)
```

## Conclusão

✅ **Todas as comparações tuple vs list foram corrigidas com sucesso!**

Os testes falhantes restantes são devidos a outros problemas:
- Bugs de implementação (variáveis não definidas)
- Problemas de inicialização de plugins
- Imports proibidos em testes de autocontenção
- Acesso a atributos privados (`_data`)

## Arquivos de Script Criados
- `fix_tuple_list_tests.py` - Script inicial de correção
- `fix_all_tuple_list.py` - Script abrangente com múltiplos padrões

## Data
22 de março de 2026
