"""
Script de validação das assinaturas V1/V2/V3/V4.
"""

import ctypes
import sys
from pathlib import Path

# Adicionar paths
TEST_DIR = Path(__file__).parent
PROJECT_ROOT = TEST_DIR.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"

print("=" * 70)
print("VALIDACAO DAS ASSINATURAS V1/V2/V3/V4")
print("=" * 70)

# Verificar DLLs
dll_paths = {
    'V1': BUILD_DIR / 'flash_attention_pascal.dll',
    'V2': BUILD_DIR / 'flash_attention_pascal_optimized.dll',
    'V3': BUILD_DIR / 'flash_attention_pascal_v3.dll',
    'V4': BUILD_DIR / 'flash_attention_pascal_optimized_v4.dll'
}

print("\n[INFO] Verificando DLLs:")
dlls_found = {}
for name, path in dll_paths.items():
    exists = path.exists()
    dlls_found[name] = exists
    print(f"  {name}: {'EXISTS' if exists else 'NOT FOUND'} - {path}")

# Carregar DLLs disponíveis
print("\n[INFO] Carregando DLLs:")
loaded_dlls = {}
for name, path in dll_paths.items():
    if dlls_found[name]:
        try:
            dll = ctypes.CDLL(str(path))
            loaded_dlls[name] = dll
            print(f"  {name}: LOADED")
        except OSError as e:
            print(f"  {name}: FAILED - {e}")

# Configurar assinaturas
print("\n[INFO] Configurando assinaturas:")

# V1 - 13 parâmetros
if 'V1' in loaded_dlls:
    try:
        func = loaded_dlls['V1'].flash_attention_v1_forward
        func.argtypes = [
            ctypes.c_void_p,  # Q
            ctypes.c_void_p,  # K
            ctypes.c_void_p,  # V
            ctypes.c_void_p,  # O
            ctypes.c_void_p,  # L (pode ser NULL)
            ctypes.c_int,     # batch_size
            ctypes.c_int,     # num_heads
            ctypes.c_int,     # seq_len
            ctypes.c_int,     # head_dim
            ctypes.c_bool,    # causal
            ctypes.c_int,     # sliding_window_size
            ctypes.c_int,     # sparsity_pattern
            ctypes.c_void_p,  # stream
        ]
        func.restype = ctypes.c_int
        print("  V1: OK (13 parâmetros)")
    except AttributeError:
        print("  V1: FAILED - função não encontrada")

# V2 - 12 parâmetros
if 'V2' in loaded_dlls:
    try:
        func = loaded_dlls['V2'].flash_attention_v2_forward
        func.argtypes = [
            ctypes.c_void_p,  # Q
            ctypes.c_void_p,  # K
            ctypes.c_void_p,  # V
            ctypes.c_void_p,  # O
            ctypes.c_int,     # batch_size
            ctypes.c_int,     # num_heads
            ctypes.c_int,     # seq_len
            ctypes.c_int,     # head_dim
            ctypes.c_bool,    # causal
            ctypes.c_int,     # sliding_window_size
            ctypes.c_int,     # sparsity_pattern
            ctypes.c_void_p,  # stream
        ]
        func.restype = ctypes.c_int
        print("  V2: OK (12 parâmetros)")
    except AttributeError:
        print("  V2: FAILED - função não encontrada")

# V3 - 12 parâmetros
if 'V3' in loaded_dlls:
    try:
        func = loaded_dlls['V3'].flash_attention_v3_forward
        func.argtypes = [
            ctypes.c_void_p,  # Q
            ctypes.c_void_p,  # K
            ctypes.c_void_p,  # V
            ctypes.c_void_p,  # O
            ctypes.c_int,     # batch_size
            ctypes.c_int,     # num_heads
            ctypes.c_int,     # seq_len
            ctypes.c_int,     # head_dim
            ctypes.c_bool,    # causal
            ctypes.c_int,     # sliding_window_size
            ctypes.c_int,     # sparsity_pattern
            ctypes.c_void_p,  # stream
        ]
        func.restype = ctypes.c_int
        print("  V3: OK (12 parâmetros)")
    except AttributeError:
        print("  V3: FAILED - função não encontrada")

# V4 - 10 parâmetros
if 'V4' in loaded_dlls:
    try:
        func = loaded_dlls['V4'].flash_attention_v4_forward
        func.argtypes = [
            ctypes.c_void_p,  # Q
            ctypes.c_void_p,  # K
            ctypes.c_void_p,  # V
            ctypes.c_void_p,  # O
            ctypes.c_int,     # batch_size
            ctypes.c_int,     # num_heads
            ctypes.c_int,     # seq_len
            ctypes.c_int,     # head_dim
            ctypes.c_void_p,  # config (FA4Config* - NULL para teste)
            ctypes.c_void_p,  # stream
        ]
        func.restype = ctypes.c_int
        print("  V4: OK (10 parâmetros)")
    except AttributeError:
        print("  V4: FAILED - função não encontrada")

# Verificar arquivos Python
print("\n[INFO] Verificando arquivos Python:")
test_correctness = TEST_DIR / 'test_correctness_v1_v2_v3_v4.py'
test_edge_cases = TEST_DIR / 'test_edge_cases.py'

print(f"  test_correctness_v1_v2_v3_v4.py: {'EXISTS' if test_correctness.exists() else 'NOT FOUND'}")
print(f"  test_edge_cases.py: {'EXISTS' if test_edge_cases.exists() else 'NOT FOUND'}")

# Verificar conteúdo dos arquivos
if test_correctness.exists():
    with open(test_correctness, 'r', encoding='utf-8') as f:
        content = f.read()
    
    v1_with_L = content.count('ctypes.c_void_p,  # L (pode ser NULL)')
    v4_with_config = content.count('ctypes.c_void_p,  # config (FA4Config* - NULL para teste)')
    stream_null = content.count('ctypes.c_void_p(0)  # stream')
    
    print(f"\n[INFO] Conteúdo test_correctness_v1_v2_v3_v4.py:")
    print(f"  V1 com parametro L: {v1_with_L} ocorrencias")
    print(f"  V4 com parametro config: {v4_with_config} ocorrencias")
    print(f"  Stream NULL: {stream_null} ocorrencias")

if test_edge_cases.exists():
    with open(test_edge_cases, 'r', encoding='utf-8') as f:
        content = f.read()
    
    v4_config = content.count('ctypes.c_void_p,  # config (NULL)')
    
    print(f"\n[INFO] Conteúdo test_edge_cases.py:")
    print(f"  V4 com parametro config: {v4_config} ocorrencias")

print("\n" + "=" * 70)
print("RESUMO:")
print("=" * 70)

# Resumo
v1_ok = 'V1' in loaded_dlls and hasattr(loaded_dlls['V1'], 'flash_attention_v1_forward')
v2_ok = 'V2' in loaded_dlls and hasattr(loaded_dlls['V2'], 'flash_attention_v2_forward')
v3_ok = 'V3' in loaded_dlls and hasattr(loaded_dlls['V3'], 'flash_attention_v3_forward')
v4_ok = 'V4' in loaded_dlls and hasattr(loaded_dlls['V4'], 'flash_attention_v4_forward')

print(f"  V1: {v1_ok}")
print(f"  V2: {v2_ok}")
print(f"  V3: {v3_ok}")
print(f"  V4: {v4_ok}")

if all([v1_ok, v2_ok, v3_ok, v4_ok]):
    print("\n[SUCCESS] Todas as versões estão disponíveis e configuradas!")
else:
    print("\n[WARN] Algumas versões não estão disponíveis (DLLs não compiladas?)")

print("\n" + "=" * 70)
print("VALIDACAO CONCLUIDA")
print("=" * 70)
