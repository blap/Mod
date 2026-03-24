# TDD Test Report - Validação de ndim >= 3

## Resumo

**Data:** 2026-03-17  
**Arquivo de Teste:** `tests/test_qwen3_vl_2b/test_ndim_validation.py`  
**Status:** ❌ FAIL (0/5 testes passaram)

## Bug Detectado

O código C++ em `lazy_model_loader.cpp` acessa campos do tensor de input sem validar primeiro se:
1. O ponteiro `input` não é NULL
2. O ponteiro `input->shape` não é NULL
3. O valor `input->ndim` é >= 3

### Localização do Bug

**Arquivo:** `src/inference_pio/plugins/common/lazy_model_loader.cpp`  
**Linha:** ~867

### Código Atual (BUG)

```cpp
EXPORT Tensor* lazy_model_loader_forward_layer(LazyModelLoader* loader,
                                                int layer_idx,
                                                Tensor* input) {
    // LAYER DEBUG - Logging detalhado para debug de crash
    fprintf(stderr, "\n[==================================================]\n");
    fprintf(stderr, "[LAYER %d] INICIANDO FORWARD\n", layer_idx);

    // ❌ BUG: Acessa input->shape[0], input->shape[1] SEM validar ndim
    fprintf(stderr, "[LAYER %d] Input: batch=%d, seq_len=%d, hidden=%d\n",
            layer_idx, input->shape[0], input->shape[1], QWEN3_HIDDEN_SIZE);
```

### Código Corrigido (FIX)

```cpp
EXPORT Tensor* lazy_model_loader_forward_layer(LazyModelLoader* loader,
                                                int layer_idx,
                                                Tensor* input) {
    fprintf(stderr, "\n[==================================================]\n");
    fprintf(stderr, "[LAYER %d] INICIANDO FORWARD\n", layer_idx);

    // ✅ FIX: Validação COMPLETA antes de acessar qualquer campo
    if (!input) {
        fprintf(stderr, "[LAYER %d] ERROR: input is NULL!\n", layer_idx);
        return nullptr;
    }

    if (!input->shape) {
        fprintf(stderr, "[LAYER %d] ERROR: input->shape is NULL!\n", layer_idx);
        return nullptr;
    }

    if (input->ndim < 3) {
        fprintf(stderr, "[LAYER %d] ERROR: Invalid input ndim=%d (expected >= 3)!\n",
                layer_idx, input->ndim);
        return nullptr;
    }

    // ✅ AGORA SEGURO: acessar campos do input
    fprintf(stderr, "[LAYER %d] Input: batch=%d, seq_len=%d, hidden=%d\n",
            layer_idx, input->shape[0], input->shape[1], input->shape[2]);
```

## Resultados dos Testes

| Teste | Status | Descrição |
|-------|--------|-----------|
| 2D Input Rejection | ❌ FAIL | Access violation ao acessar shape[] sem validar ndim |
| 3D Input Acceptance | ❌ FAIL | Access violation em input 3D válido (loader NULL) |
| NULL Input Handling | ❌ FAIL | Access violation ao acessar input NULL |
| 1D Input Rejection | ❌ FAIL | Access violation ao acessar shape[] sem validar ndim |
| 4D Input Edge Case | ❌ FAIL | Access violation em input 4D válido (loader NULL) |

## Análise dos Resultados

### Testes de Validação de ndim (1D, 2D)

Os testes falham com "access violation reading 0x0000000000000068" porque:
1. O código imprime `input->shape[0]` e `input->shape[1]` sem validar ndim
2. Para input 2D, `shape[2]` seria acessado indevidamente
3. O código continua para o path de CPU execution e tenta acessar o loader (NULL)

### Teste NULL Input

Falha com "access violation reading 0x0000000000000008" porque:
1. O código tenta acessar `input->shape` ou `input->ndim` sem verificar se `input != NULL`
2. Offset 0x8 corresponde ao primeiro campo após o ponteiro `data` na struct

### Testes 3D e 4D

Falham não por validação de ndim, mas porque:
1. O handle do loader é NULL nos testes
2. O código tenta acessar `loader->current_layer` sem validar
3. Isso causa access violation em `0x0000000000000068` (offset do campo loader)

## Fix Necessário

### Prioridade 1: Validação de Input NULL

Adicionar como PRIMEIRA checagem:

```cpp
if (!input) {
    fprintf(stderr, "[LAYER %d] ERROR: input is NULL!\n", layer_idx);
    return nullptr;
}
```

### Prioridade 2: Validação de shape NULL

```cpp
if (!input->shape) {
    fprintf(stderr, "[LAYER %d] ERROR: input->shape is NULL!\n", layer_idx);
    return nullptr;
}
```

### Prioridade 3: Validação de ndim >= 3

```cpp
if (input->ndim < 3) {
    fprintf(stderr, "[LAYER %d] ERROR: Invalid input ndim=%d (expected >= 3)!\n",
            layer_idx, input->ndim);
    return nullptr;
}
```

### Prioridade 4: Validação de Loader NULL

```cpp
if (!loader) {
    fprintf(stderr, "[LAYER %d] ERROR: loader is NULL!\n", layer_idx);
    return nullptr;
}
```

## Como Executar os Testes

```batch
cd C:\Users\Admin\Documents\GitHub\Mod
python tests/test_qwen3_vl_2b/test_ndim_validation.py
```

## Critérios de Aceite para Fix

Após aplicar o fix no código C++, os testes devem:

- [ ] **2D Input Rejection:** PASS - retornar None graciosamente
- [ ] **3D Input Acceptance:** PASS - não crashar na validação de ndim
- [ ] **NULL Input Handling:** PASS - retornar None graciosamente
- [ ] **1D Input Rejection:** PASS - retornar None graciosamente
- [ ] **4D Input Edge Case:** PASS - não crashar na validação de ndim

## Prevenção de Regressão

Este arquivo de teste deve ser executado:
1. Antes de cada merge para a branch principal
2. Após qualquer modificação em `lazy_model_loader.cpp`
3. Como parte do pipeline de CI/CD

## Arquivos Relacionados

- **Teste:** `tests/test_qwen3_vl_2b/test_ndim_validation.py`
- **Código:** `src/inference_pio/plugins/common/lazy_model_loader.cpp`
- **Header:** `src/inference_pio/plugins/common/lazy_model_loader.h`
- **Struct Tensor:** `src/inference_pio/plugins/common/tensor.h`

## Próximos Passos

1. Aplicar o fix no código C++ conforme descrito acima
2. Recompilar a DLL `lazy_model_loader.dll`
3. Reexecutar os testes para validar o fix
4. Adicionar teste ao pipeline de CI/CD

---

**Autor:** Testing Specialist  
**Data:** 2026-03-17
