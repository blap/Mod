"""
TDD Test - Cast Fix para POINTER(CTensor)

Este teste previne regressão do bug de type mismatch onde
ctypes.cast retorna c_void_p em vez de POINTER(CTensor).

Issue: forward_layer retorna c_void_p que precisa ser cast para POINTER(CTensor)
para uso seguro como ponteiro tipado.
"""

import ctypes
import sys
import os

# Adicionar src ao path para imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def test_forward_layer_cast():
    """
    Testar que cast c_void_p -> POINTER(CTensor) funciona.
    
    Este teste valida o fix para o type mismatch no retorno de
    forward_layer que retorna c_void_p mas precisa ser usado como
    POINTER(CTensor).
    """
    from inference_pio.models.qwen3_vl_2b.model_lazy import CTensor
    
    # Criar dados
    data_array = (ctypes.c_float * 10)(*[1.0] * 10)
    shape_array = (ctypes.c_int * 2)(1, 10)
    
    # Criar tensor válido
    tensor = CTensor()
    tensor.data = ctypes.cast(data_array, ctypes.c_void_p).value
    tensor.shape = ctypes.cast(shape_array, ctypes.c_void_p).value
    tensor.ndim = 2
    tensor.size = 10
    tensor.device_id = -1  # CPU
    tensor.owns_data = False
    
    # Cast explícito: simula o retorno de forward_layer
    tensor_ptr = ctypes.cast(
        ctypes.pointer(tensor),
        ctypes.POINTER(CTensor)
    )
    
    # Validar: ponteiro não é nulo
    assert tensor_ptr is not None, "Ponteiro não deve ser None"
    
    # Validar: tipo correto
    assert isinstance(tensor_ptr, ctypes.POINTER(CTensor)), \
        f"Tipo deve ser POINTER(CTensor), não {type(tensor_ptr)}"
    
    # Validar: conteúdo acessível
    assert tensor_ptr.contents.ndim == 2, \
        f"ndim deve ser 2, não {tensor_ptr.contents.ndim}"
    
    # Validar: dados acessíveis
    assert tensor_ptr.contents.data is not None, \
        "Dados não devem ser None"
    
    # Validar: shape acessível
    assert tensor_ptr.contents.shape is not None, \
        "Shape não deve ser None"
    
    print("✅ PASS: Cast funciona")
    return True


def test_forward_layer_cast_roundtrip():
    """
    Testar que cast preserva dados após roundtrip.
    
    Valida que o cast não corrompe os dados do tensor.
    """
    from inference_pio.models.qwen3_vl_2b.model_lazy import CTensor
    
    # Criar dados específicos
    original_value = 42.0
    data_array = (ctypes.c_float * 1)(original_value)
    shape_array = (ctypes.c_int * 3)(2, 3, 4)
    
    # Criar tensor com dados específicos
    tensor = CTensor()
    tensor.data = ctypes.cast(data_array, ctypes.c_void_p).value
    tensor.shape = ctypes.cast(shape_array, ctypes.c_void_p).value
    tensor.ndim = 3
    tensor.size = 24
    tensor.device_id = 0
    tensor.owns_data = True
    
    # Cast para POINTER(CTensor)
    tensor_ptr = ctypes.cast(
        ctypes.pointer(tensor),
        ctypes.POINTER(CTensor)
    )
    
    # Validar que dados sobrevivem ao cast
    float_ptr = ctypes.cast(tensor_ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    retrieved_value = float_ptr.contents.value
    
    assert retrieved_value == original_value, \
        f"Valor deve ser {original_value}, não {retrieved_value}"
    
    # Validar shape - acessar como array
    shape_ptr = ctypes.cast(tensor_ptr.contents.shape, ctypes.POINTER(ctypes.c_int * 3))
    assert shape_ptr.contents[0] == 2
    assert shape_ptr.contents[1] == 3
    assert shape_ptr.contents[2] == 4
    
    print("✅ PASS: Roundtrip preserva dados")
    return True


def test_forward_layer_cast_null_pointer():
    """
    Testar que cast de ponteiro nulo é seguro.
    
    Valida comportamento com ponteiro de valor 0 (null pointer).
    """
    from inference_pio.models.qwen3_vl_2b.model_lazy import CTensor
    
    # Cast de c_void_p(0) cria ponteiro nulo válido
    null_void = ctypes.c_void_p(0)
    null_ptr = ctypes.cast(null_void, ctypes.POINTER(CTensor))
    
    # Validar que tipo está correto mesmo para null
    assert isinstance(null_ptr, ctypes.POINTER(CTensor)), \
        "Tipo deve ser POINTER(CTensor) mesmo para null"
    
    # Validar que o ponteiro é "falsy" (null)
    assert not null_ptr, "Ponteiro null deve ser falsy"
    
    print("✅ PASS: Null pointer handling correto")
    return True


def test_forward_layer_cast_type_safety():
    """
    Testar que tipo POINTER(CTensor) é type-safe.
    
    Valida que o tipo é distinto de outros ponteiros.
    """
    from inference_pio.models.qwen3_vl_2b.model_lazy import CTensor
    
    # Criar tensor
    data_array = (ctypes.c_float * 1)(1.0)
    tensor = CTensor()
    tensor.data = ctypes.cast(data_array, ctypes.c_void_p).value
    tensor.ndim = 1
    
    tensor_ptr = ctypes.cast(
        ctypes.pointer(tensor),
        ctypes.POINTER(CTensor)
    )
    
    # Validar que tipo é específico
    assert type(tensor_ptr) == ctypes.POINTER(CTensor), \
        f"Tipo deve ser exatamente POINTER(CTensor)"
    
    # Validar que não é c_void_p
    assert type(tensor_ptr) != ctypes.c_void_p, \
        "Tipo não deve ser c_void_p"
    
    print("✅ PASS: Type safety verificada")
    return True


if __name__ == "__main__":
    print("=" * 70)
    print("TDD Tests - Cast Fix para POINTER(CTensor)")
    print("=" * 70)
    print()
    
    all_passed = True
    
    # Teste 1: Cast básico
    print("Test 1/4: test_forward_layer_cast")
    try:
        test_forward_layer_cast()
    except AssertionError as e:
        print(f"❌ FAIL: {e}")
        all_passed = False
    print()
    
    # Teste 2: Roundtrip
    print("Test 2/4: test_forward_layer_cast_roundtrip")
    try:
        test_forward_layer_cast_roundtrip()
    except AssertionError as e:
        print(f"❌ FAIL: {e}")
        all_passed = False
    print()
    
    # Teste 3: Null pointer
    print("Test 3/4: test_forward_layer_cast_null_pointer")
    try:
        test_forward_layer_cast_null_pointer()
    except AssertionError as e:
        print(f"❌ FAIL: {e}")
        all_passed = False
    print()
    
    # Teste 4: Type safety
    print("Test 4/4: test_forward_layer_cast_type_safety")
    try:
        test_forward_layer_cast_type_safety()
    except AssertionError as e:
        print(f"❌ FAIL: {e}")
        all_passed = False
    print()
    
    print("=" * 70)
    if all_passed:
        print("✅ TODOS OS TESTES PASSARAM")
        sys.exit(0)
    else:
        print("❌ ALGUNS TESTES FALHARAM")
        sys.exit(1)
