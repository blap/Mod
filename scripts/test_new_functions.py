#!/usr/bin/env python3
"""
Teste das novas funções adicionadas às DLLs.
"""

import os
import sys
from pathlib import Path

# Caminho absoluto para as DLLs
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_DIR = SCRIPT_DIR.parent
DLL_DIR = PROJECT_DIR / "src" / "inference_pio" / "plugins" / "common"

# Adicionar diretório das DLLs ao PATH
os.environ['PATH'] = str(DLL_DIR) + os.pathsep + os.environ.get('PATH', '')
os.add_dll_directory(str(DLL_DIR))

import ctypes

print("=" * 70)
print("=== Teste das Novas Funções ===")
print("=" * 70)
print()

# ============================================================================
# Testar memory_guardian.dll - print_hardware_info()
# ============================================================================
print("1. Testando memory_guardian.dll - print_hardware_info()")
print("-" * 70)
mg = ctypes.CDLL('memory_guardian.dll')
mg.print_hardware_info()
print()

# ============================================================================
# Testar memory_guardian.dll - raise_memory_error()
# ============================================================================
print("2. Testando memory_guardian.dll - raise_memory_error()")
print("-" * 70)
mg.raise_memory_error.argtypes = [ctypes.c_char_p]
print("  Função registrada corretamente (não executando - terminaria o programa)")
print()

# ============================================================================
# Testar token_cache.dll - rolling_hash()
# ============================================================================
print("3. Testando token_cache.dll - rolling_hash()")
print("-" * 70)
tc = ctypes.CDLL('token_cache.dll')
tc.rolling_hash.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int]
tc.rolling_hash.restype = ctypes.c_uint64

# Criar array de tokens de teste
tokens = (ctypes.c_int32 * 5)(1, 2, 3, 4, 5)
hash_result = tc.rolling_hash(tokens, 5, 5)
print(f"  Hash de [1,2,3,4,5] com window_size=5: {hash_result} (0x{hash_result:X})")
print()

# ============================================================================
# Testar libkv_cache_manager.dll - kv_cache_set_slice()
# ============================================================================
print("4. Testando libkv_cache_manager.dll - kv_cache_set_slice()")
print("-" * 70)
kv = ctypes.CDLL('libkv_cache_manager.dll')

# Apenas validar que a função está exportada
try:
    func = getattr(kv, 'kv_cache_set_slice')
    print(f"  kv_cache_set_slice exportada: {func}")
    print(f"  Função disponível (teste de alocação omitido - requer estrutura complexa)")
except AttributeError:
    print(f"  [ERRO] kv_cache_set_slice não encontrada!")

print()
print("=" * 70)
print("=== Todos os testes concluídos ===")
print("=" * 70)
