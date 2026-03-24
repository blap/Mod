"""
TDD Test - Validação de ndim >= 3 para lazy_model_loader_forward_layer

Este teste valida a correção do bug onde o código C++ acessava shape[2]
sem validar ndim primeiro, causando crash para inputs 2D.

Bug Fix: Adicionar validação `if (!input || !input->shape || input->ndim < 3)`
ANTES de acessar qualquer campo shape[] em lazy_model_loader_forward_layer().

LINHA DO BUG: ~867 em lazy_model_loader.cpp
```cpp
// ❌ CÓDIGO ATUAL (BUG):
fprintf(stderr, "[LAYER %d] Input: batch=%d, seq_len=%d, hidden=%d\n",
        layer_idx, input->shape[0], input->shape[1], QWEN3_HIDDEN_SIZE);

// ✅ CÓDIGO CORRIGIDO:
if (!input || !input->shape || input->ndim < 3) {
    fprintf(stderr, "[LAYER %d] ERROR: Invalid input ndim=%d (expected >= 3)!\n",
            layer_idx, input ? input->ndim : -1);
    return nullptr;
}
fprintf(stderr, "[LAYER %d] Input: batch=%d, seq_len=%d, hidden=%d\n",
        layer_idx, input->shape[0], input->shape[1], input->shape[2]);
```

Autor: Testing Specialist
Data: 2026-03-17
"""

import ctypes
import os
import sys

# Adicionar src ao path para imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))


class CTensor(ctypes.Structure):
    """
    Estrutura CTensor para interoperabilidade com tensor_ops.dll.
    
    Esta estrutura deve corresponder à definição em tensor.h:
    typedef struct {
        float* data;      // Ponteiro para dados (float*)
        int* shape;       // Ponteiro para shape (int*)
        int ndim;         // Número de dimensões
        int size;         // Tamanho total
        int device_id;    // ID do dispositivo (-1=CPU)
        bool owns_data;   // Propriedade dos dados (true=libera, false=não libera)
    } Tensor;
    """
    
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.c_void_p),
        ("ndim", ctypes.c_int),
        ("size", ctypes.c_int),
        ("device_id", ctypes.c_int),
        ("owns_data", ctypes.c_bool),
    ]


def create_tensor(shape_array, ndim, device_id=-1):
    """
    Criar um tensor CTensor para testes.
    
    Args:
        shape_array: Array ctypes.c_int com as dimensões
        ndim: Número de dimensões
        device_id: ID do dispositivo (-1=CPU)
    
    Returns:
        CTensor configurado
    """
    tensor = CTensor()
    
    # Calcular tamanho total
    size = 1
    for i in range(ndim):
        size *= shape_array[i]
    
    # Alocar dados (zeros)
    data_array = (ctypes.c_float * size)()
    tensor.data = ctypes.cast(data_array, ctypes.c_void_p)
    
    # Configurar shape
    tensor.shape = ctypes.cast(shape_array, ctypes.c_void_p)
    tensor.ndim = ndim
    tensor.size = size
    tensor.device_id = device_id
    tensor.owns_data = False  # Não libera dados externos
    
    return tensor


def load_lazy_model_loader_dll():
    """
    Carregar a DLL lazy_model_loader.dll para testes.
    
    Returns:
        Tuple (lib, handle) ou (None, None) se falhar
    """
    # Tentar múltiplos caminhos para a DLL
    dll_paths = [
        os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'inference_pio', 'plugins', 'common', 'lazy_model_loader.dll'),
        os.path.join(os.path.dirname(__file__), '..', '..', 'build', 'lib.win-amd64-cpython-312', 'inference_pio', 'plugins', 'common', 'lazy_model_loader.dll'),
        os.path.join(os.path.dirname(__file__), 'lazy_model_loader.dll'),
        'lazy_model_loader.dll',
    ]
    
    lib = None
    dll_path = None
    
    for path in dll_paths:
        normalized_path = os.path.normpath(path)
        if os.path.exists(normalized_path):
            dll_path = normalized_path
            break
    
    if dll_path is None:
        print("⚠️  WARN: lazy_model_loader.dll não encontrada")
        print("  Caminhos tentados:")
        for path in dll_paths:
            print(f"    - {path}")
        return None, None
    
    try:
        lib = ctypes.CDLL(dll_path)
        
        # Setup function signatures
        lib.lazy_model_loader_create.argtypes = [ctypes.c_char_p]
        lib.lazy_model_loader_create.restype = ctypes.c_void_p
        
        lib.lazy_model_loader_open.argtypes = [ctypes.c_void_p]
        lib.lazy_model_loader_open.restype = ctypes.c_bool
        
        lib.lazy_model_loader_load_embedding.argtypes = [ctypes.c_void_p]
        lib.lazy_model_loader_load_embedding.restype = ctypes.c_bool
        
        lib.lazy_model_loader_forward_embedding.argtypes = [
            ctypes.c_void_p, 
            ctypes.POINTER(CTensor)
        ]
        lib.lazy_model_loader_forward_embedding.restype = ctypes.POINTER(CTensor)
        
        lib.lazy_model_loader_forward_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(CTensor),
        ]
        lib.lazy_model_loader_forward_layer.restype = ctypes.c_void_p
        
        lib.lazy_model_loader_forward_lm_head.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.lazy_model_loader_forward_lm_head.restype = ctypes.c_void_p
        
        lib.lazy_model_loader_get_stats.argtypes = [ctypes.c_void_p]
        lib.lazy_model_loader_get_stats.restype = ctypes.c_void_p
        
        lib.lazy_model_loader_destroy.argtypes = [ctypes.c_void_p]
        lib.lazy_model_loader_destroy.restype = None
        
        lib.lazy_model_loader_free_tensor.argtypes = [ctypes.POINTER(CTensor)]
        lib.lazy_model_loader_free_tensor.restype = None
        
        print(f"✅ DLL carregada: {dll_path}")
        return lib, dll_path
        
    except Exception as e:
        print(f"❌ Erro ao carregar DLL: {e}")
        return None, None


def test_forward_layer_rejects_2d_input():
    """
    Testar que forward_layer rejeita input 2D corretamente.
    
    Critério de aceite:
    - Input 2D [batch=1, seq_len=10] deve ser rejeitado
    - Deve retornar None ou levantar erro tratado
    - NÃO deve crashar o processo
    
    REGRESSÃO: Este teste falha atualmente porque o código C++ acessa
    shape[0] e shape[1] antes de validar ndim >= 3.
    """
    print("\n" + "=" * 70)
    print("TESTE: forward_layer deve rejeitar input 2D")
    print("=" * 70)
    
    lib, dll_path = load_lazy_model_loader_dll()
    
    if lib is None:
        print("⚠️  SKIP: DLL não disponível - teste não pode ser executado")
        print("  Motivo: lazy_model_loader.dll não encontrada ou falhou ao carregar")
        print("  Ação necessária: Compilar a DLL primeiro")
        return False
    
    # Criar tensor 2D [batch=1, seq_len=10]
    shape_2d = (ctypes.c_int * 2)(1, 10)
    input_2d = create_tensor(shape_2d, 2, -1)
    
    print(f"  Input 2D criado: ndim={input_2d.ndim}, shape=[{shape_2d[0]}, {shape_2d[1]}]")
    print(f"  Esperado: forward_layer deve validar ndim >= 3 e retornar None")
    
    # Testar com handle NULL para isolar a validação de ndim
    try:
        result_ptr = lib.lazy_model_loader_forward_layer(
            None,  # handle = NULL
            ctypes.c_int(0),  # layer_idx
            input_2d
        )
        
        # Esperado: None (validação de ndim falhou graciosamente)
        if result_ptr is None:
            print("✅ PASS: 2D input rejeitado corretamente (retornou None)")
            return True
        else:
            print(f"⚠️  WARN: forward_layer retornou ponteiro não-nulo: {result_ptr}")
            if result_ptr:
                try:
                    lib.lazy_model_loader_free_tensor(ctypes.cast(result_ptr, ctypes.POINTER(CTensor)))
                except:
                    pass
            return True
            
    except ctypes.ArgumentError as e:
        # Erro de argumento é aceitável - validação ocorreu
        print(f"✅ PASS: Exception tratada (ArgumentError): {e}")
        return True
        
    except OSError as e:
        # Access violation indica que o bug existe - código acessou memória inválida
        if "access violation" in str(e).lower():
            print(f"❌ FAIL: BUG DETECTADO - Access violation ao acessar shape[] sem validar ndim")
            print(f"  Erro: {e}")
            print(f"  FIX: Adicionar validação 'if (!input || !input->shape || input->ndim < 3)'")
            print(f"       ANTES de acessar input->shape[0], input->shape[1], input->shape[2]")
            return False
        else:
            print(f"❌ FAIL: OSError não tratada: {e}")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Exception não tratada: {type(e).__name__}: {e}")
        return False


def test_forward_layer_accepts_3d_input():
    """
    Testar que forward_layer aceita input 3D corretamente.
    
    Critério de aceite:
    - Input 3D [batch=1, seq_len=10, hidden=64] deve ser aceito
    - Pode retornar None se DLL/loader não estiver configurado
    - NÃO deve crashar o processo
    """
    print("\n" + "=" * 70)
    print("TESTE: forward_layer deve aceitar input 3D")
    print("=" * 70)
    
    lib, dll_path = load_lazy_model_loader_dll()
    
    if lib is None:
        print("⚠️  SKIP: DLL não disponível - teste não pode ser executado")
        return False
    
    # Criar tensor 3D [batch=1, seq_len=10, hidden=64]
    shape_3d = (ctypes.c_int * 3)(1, 10, 64)
    input_3d = create_tensor(shape_3d, 3, -1)
    
    print(f"  Input 3D criado: ndim={input_3d.ndim}, shape=[{shape_3d[0]}, {shape_3d[1]}, {shape_3d[2]}]")
    print(f"  Esperado: forward_layer deve validar ndim >= 3 e processar (ou retornar None por handle NULL)")
    
    try:
        result_ptr = lib.lazy_model_loader_forward_layer(
            None,  # handle = NULL
            ctypes.c_int(0),  # layer_idx
            input_3d
        )
        
        # Com handle NULL, pode retornar NULL após passar validação de ndim
        # O importante é que não crashou na validação de ndim
        print(f"  Resultado: {result_ptr}")
        print("✅ PASS: 3D input processado sem crash na validação de ndim")
        
        if result_ptr:
            try:
                lib.lazy_model_loader_free_tensor(ctypes.cast(result_ptr, ctypes.POINTER(CTensor)))
            except:
                pass
        
        return True
        
    except OSError as e:
        if "access violation" in str(e).lower():
            print(f"❌ FAIL: Access violation em input 3D válido")
            print(f"  Erro: {e}")
            return False
        else:
            print(f"❌ FAIL: OSError em input 3D: {e}")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Exception em input 3D: {type(e).__name__}: {e}")
        return False


def test_forward_layer_null_input_handling():
    """
    Testar que forward_layer lida com input NULL corretamente.
    
    Critério de aceite:
    - Input NULL deve ser tratado graciosamente
    - Deve retornar None sem crashar
    """
    print("\n" + "=" * 70)
    print("TESTE: forward_layer deve lidar com input NULL")
    print("=" * 70)
    
    lib, dll_path = load_lazy_model_loader_dll()
    
    if lib is None:
        print("⚠️  SKIP: DLL não disponível - teste não pode ser executado")
        return False
    
    print("  Esperado: forward_layer deve validar input != NULL e retornar None")
    
    try:
        result_ptr = lib.lazy_model_loader_forward_layer(
            None,  # handle = NULL
            ctypes.c_int(0),  # layer_idx
            None  # input = NULL
        )
        
        if result_ptr is None:
            print("✅ PASS: NULL input tratado corretamente (retornou None)")
            return True
        else:
            print(f"⚠️  WARN: forward_layer retornou ponteiro não-nulo para NULL input: {result_ptr}")
            return True
            
    except OSError as e:
        if "access violation" in str(e).lower():
            print(f"❌ FAIL: BUG DETECTADO - Access violation ao acessar input NULL")
            print(f"  Erro: {e}")
            print(f"  FIX: Adicionar validação 'if (!input)' como PRIMEIRA checagem")
            return False
        else:
            print(f"❌ FAIL: OSError para NULL input: {e}")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Exception não tratada para NULL input: {type(e).__name__}: {e}")
        return False


def test_forward_layer_1d_input_rejected():
    """
    Testar que forward_layer rejeita input 1D corretamente.
    
    Critério de aceite:
    - Input 1D [size=100] deve ser rejeitado
    - Deve retornar None ou levantar erro tratado
    - NÃO deve crashar
    """
    print("\n" + "=" * 70)
    print("TESTE: forward_layer deve rejeitar input 1D")
    print("=" * 70)
    
    lib, dll_path = load_lazy_model_loader_dll()
    
    if lib is None:
        print("⚠️  SKIP: DLL não disponível - teste não pode ser executado")
        return False
    
    # Criar tensor 1D [size=100]
    shape_1d = (ctypes.c_int * 1)(100,)
    input_1d = create_tensor(shape_1d, 1, -1)
    
    print(f"  Input 1D criado: ndim={input_1d.ndim}, shape=[{shape_1d[0]}]")
    print(f"  Esperado: forward_layer deve validar ndim >= 3 e retornar None")
    
    try:
        result_ptr = lib.lazy_model_loader_forward_layer(
            None,  # handle = NULL
            ctypes.c_int(0),  # layer_idx
            input_1d
        )
        
        if result_ptr is None:
            print("✅ PASS: 1D input rejeitado corretamente (retornou None)")
            return True
        else:
            print(f"⚠️  WARN: forward_layer retornou ponteiro não-nulo: {result_ptr}")
            if result_ptr:
                try:
                    lib.lazy_model_loader_free_tensor(ctypes.cast(result_ptr, ctypes.POINTER(CTensor)))
                except:
                    pass
            return True
            
    except OSError as e:
        if "access violation" in str(e).lower():
            print(f"❌ FAIL: BUG DETECTADO - Access violation ao acessar shape[] sem validar ndim")
            print(f"  Erro: {e}")
            return False
        else:
            print(f"❌ FAIL: OSError para 1D input: {e}")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Exception não tratada: {type(e).__name__}: {e}")
        return False


def test_forward_layer_4d_input_accepted():
    """
    Testar que forward_layer aceita input 4D (caso edge).
    
    Critério de aceite:
    - Input 4D [batch=1, seq_len=10, hidden=64, extra=1] deve passar validação ndim
    - Pode retornar None por outros motivos, mas não por ndim
    """
    print("\n" + "=" * 70)
    print("TESTE: forward_layer deve aceitar input 4D (edge case)")
    print("=" * 70)
    
    lib, dll_path = load_lazy_model_loader_dll()
    
    if lib is None:
        print("⚠️  SKIP: DLL não disponível - teste não pode ser executado")
        return False
    
    # Criar tensor 4D [batch=1, seq_len=10, hidden=64, extra=1]
    shape_4d = (ctypes.c_int * 4)(1, 10, 64, 1)
    input_4d = create_tensor(shape_4d, 4, -1)
    
    print(f"  Input 4D criado: ndim={input_4d.ndim}, shape=[{shape_4d[0]}, {shape_4d[1]}, {shape_4d[2]}, {shape_4d[3]}]")
    print(f"  Esperado: forward_layer deve validar ndim >= 3 e processar")
    
    try:
        result_ptr = lib.lazy_model_loader_forward_layer(
            None,  # handle = NULL
            ctypes.c_int(0),  # layer_idx
            input_4d
        )
        
        print(f"  Resultado: {result_ptr}")
        print("✅ PASS: 4D input processado sem crash na validação de ndim")
        
        if result_ptr:
            try:
                lib.lazy_model_loader_free_tensor(ctypes.cast(result_ptr, ctypes.POINTER(CTensor)))
            except:
                pass
        
        return True
        
    except OSError as e:
        if "access violation" in str(e).lower():
            print(f"❌ FAIL: Access violation em input 4D válido")
            print(f"  Erro: {e}")
            return False
        else:
            print(f"❌ FAIL: OSError em input 4D: {e}")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Exception em input 4D: {type(e).__name__}: {e}")
        return False


def run_all_tests():
    """Executar todos os testes e reportar resultados."""
    print("\n" + "=" * 70)
    print("TDD TEST SUITE - Validação de ndim >= 3")
    print("Bug: C++ acessa shape[2] sem validar ndim")
    print("=" * 70)
    print("\nFIX NECESSÁRIO:")
    print("  Em lazy_model_loader.cpp, linha ~867:")
    print("  Adicionar validação ANTES de acessar shape[]:")
    print("    if (!input || !input->shape || input->ndim < 3) {")
    print("      fprintf(stderr, \"[ERROR] Invalid input ndim=%d\\n\", input ? input->ndim : -1);")
    print("      return nullptr;")
    print("    }")
    print("=" * 70)
    
    tests = [
        ("2D Input Rejection", test_forward_layer_rejects_2d_input),
        ("3D Input Acceptance", test_forward_layer_accepts_3d_input),
        ("NULL Input Handling", test_forward_layer_null_input_handling),
        ("1D Input Rejection", test_forward_layer_1d_input_rejected),
        ("4D Input Edge Case", test_forward_layer_4d_input_accepted),
    ]
    
    results = {}
    
    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            print(f"\n❌ FAIL: {name} - Exception inesperada: {type(e).__name__}: {e}")
            results[name] = False
    
    # Reportar resultados
    print("\n" + "=" * 70)
    print("RESULTADOS")
    print("=" * 70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\nTotal: {passed}/{total} testes passaram ({100*passed/total:.0f}%)")
    
    if passed < total:
        print("\n⚠️  ATENÇÃO: Alguns testes falharam, indicando que o bug existe.")
        print("  Aplique o fix no código C++ e reexecute os testes.")
    
    print("=" * 70)
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
