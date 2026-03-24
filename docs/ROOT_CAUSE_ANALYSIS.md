# Root Cause Analysis: create_tensor Bug

## Status: ROOT CAUSE IDENTIFIED

## Resumo do Problema

A funcao create_tensor() da tensor_ops.dll esta retornando NULL/None no forward pass
do Qwen3-VL-2B devido a assinatura incorreta configurada no benchmark_real_generation.py.

## Evidencias

### 1. Assinatura Correta (do tensor.cpp)

EXPORT Tensor* create_tensor(int* shape, int ndim, int device_id)

Parametros:
1. int* shape - array com dimensoes do tensor
2. int ndim - numero de dimensoes
3. int device_id - device (-1=CPU, >=0=CUDA)

Retorno: Tensor* - ponteiro para struct Tensor

### 2. Assinatura Errada (benchmark_real_generation.py linha 130-131)

tensor.create_tensor.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

### 3. Chamada Errada (benchmark_real_generation.py linha 239)

handle = tensor.create_tensor(c_data, c_shape, len(shape))

### 4. Teste de Confirmacao

Assinatura CORRETA:
  create_tensor(c_shape, len(shape), -1)
  Resultado: Handle: 1327461354016 - SUCCESS

Assinatura ERRADA (como esta no benchmark):
  create_tensor(c_data, c_shape, len(shape))
  Resultado: Handle: None - FAIL (BUG CONFIRMED)

## Causa Raiz

A funcao create_tensor NAO recebe dados como parametro. Ela apenas:
1. Aloca memoria para o tensor com o shape especificado
2. Inicializa a memoria com zeros
3. Retorna o handle do tensor

Os dados sao carregados separadamente via tensor_load_data().

No codigo atual, esta passando c_data (ponteiro para dados) como primeiro parametro,
mas a funcao espera int* shape (array de dimensoes).

## Correcao Necessaria

### Arquivo: benchmark_real_generation.py

#### 1. Corrigir signature setup (linha ~130)

DE:
  tensor.create_tensor.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

PARA:
  tensor.create_tensor.argtypes = [
      ctypes.POINTER(ctypes.c_int),  # shape (int*)
      ctypes.c_int,                   # ndim (int)
      ctypes.c_int                    # device_id (int, -1=CPU)
  ]

#### 2. Corrigir create_input_tensor() (linha ~239)

DE:
  handle = tensor.create_tensor(c_data, c_shape, len(shape))

PARA:
  # 1. Criar tensor (SEM dados - apenas aloca memoria zerada)
  handle = tensor.create_tensor(c_shape, len(shape), -1)  # -1 = CPU

  if not handle:
      raise RuntimeError("create_tensor returned NULL")

  # 2. Carregar dados separadamente via tensor_load_data
  FloatArray = ctypes.c_float * len(input_ids)
  c_data = FloatArray(*[float(x) for x in input_ids])
  tensor.tensor_load_data(handle, c_data, len(input_ids))

## Arquivos Analisados

| Arquivo | Status |
|---------|--------|
| src/inference_pio/plugins/common/tensor.cpp | OK |
| src/inference_pio/plugins/common/tensor.h | OK |
| src/inference_pio/core/engine/tensor_wrapper.py | OK |
| benchmark_real_generation.py | ERRO |

## Proximos Passos

1. Aplicar correcao no benchmark_real_generation.py
2. Testar forward pass completo
3. Verificar geracao de tokens
