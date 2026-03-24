#!/usr/bin/env python3
"""Teste isolado do KV Cache."""

import ctypes
import os
import sys

# Adicionar caminho para DLLs
dll_dir = os.path.join(
    os.path.dirname(__file__),
    '..', 'src', 'inference_pio', 'plugins', 'common'
)
dll_dir = os.path.abspath(dll_dir)
os.add_dll_directory(dll_dir)
os.chdir(dll_dir)  # Mudar para diretório das DLLs

# Carregar memory_guardian primeiro
print("Loading memory_guardian.dll...")
mg_path = os.path.join(dll_dir, 'memory_guardian.dll')
try:
    mg_lib = ctypes.CDLL(mg_path)
    print(f"[OK] memory_guardian.dll loaded")
    # Testar função
    mg_lib.is_allocation_safe.argtypes = [ctypes.c_uint64]
    mg_lib.is_allocation_safe.restype = ctypes.c_int
    result = mg_lib.is_allocation_safe(1024)
    print(f"  is_allocation_safe(1024) = {result}")
except Exception as e:
    print(f"[WARN] Could not load memory_guardian.dll: {e}")

# Carregar DLL diretamente
dll_path = os.path.join(dll_dir, 'libkv_cache_manager.dll')
print(f"\nLoading DLL: {dll_path}")
print(f"DLL exists: {os.path.exists(dll_path)}")
print(f"Current directory: {os.getcwd()}")

try:
    lib = ctypes.CDLL(dll_path)
    print(f"[OK] libkv_cache_manager.dll loaded")
except Exception as e:
    print(f"[FAIL] Could not load DLL: {e}")
    sys.exit(1)

# Setup signatures
print("\nSetting up function signatures...")
lib.kv_cache_allocate.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
]
lib.kv_cache_allocate.restype = ctypes.c_int

# Test allocation com parametros menores
cache_ptr = ctypes.c_void_p()
print(f"\nCalling kv_cache_allocate (small config)...")
print(f"  Parameters:")
print(f"    num_layers: 1")
print(f"    batch_size: 1")
print(f"    max_seq_len: 32")
print(f"    num_kv_heads: 2")
print(f"    head_dim: 64")
print(f"  cache_ptr before: {cache_ptr.value}")

try:
    result = lib.kv_cache_allocate(
        ctypes.byref(cache_ptr),
        1,   # num_layers (menor)
        1,   # batch_size
        32,  # max_seq_len (menor)
        2,   # num_kv_heads (menor)
        64   # head_dim (menor)
    )
    
    print(f"  cache_ptr after: {cache_ptr.value}")
    print(f"  result: {result}")
    
    if result == 0 and cache_ptr.value:
        print("\n[OK] KV Cache allocated successfully!")
        
        # Test free
        lib.kv_cache_free.argtypes = [ctypes.c_void_p]
        lib.kv_cache_free.restype = None
        lib.kv_cache_free(cache_ptr)
        print("[OK] KV Cache freed successfully!")
    else:
        print(f"\n[FAIL] Allocation failed: result={result}, handle={cache_ptr.value}")
except Exception as e:
    print(f"\n[FAIL] Exception during allocation: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
