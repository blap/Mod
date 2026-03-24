#!/usr/bin/env python3
"""
Teste de carregamento das DLLs compiladas.

Valida que todas as DLLs foram compiladas corretamente e podem ser carregadas.
"""

import os
import sys
from pathlib import Path

# Adicionar diretório das DLLs ao PATH do Windows
DLL_DIR = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"
os.add_dll_directory(str(DLL_DIR))

import ctypes

print("=" * 70)
print("=== DLL Loading Test ===")
print("=" * 70)
print(f"Directory: {DLL_DIR}")
print()

DLLS = [
    ('memory_guardian.dll', ['print_memory_status', 'get_process_memory_mb', 'is_allocation_safe', 'safe_malloc', 'print_hardware_info', 'raise_memory_error']),
    ('libswiglu_tensor_direct.dll', ['qwen3_swiglu_mlp_forward', 'qwen3_swiglu_mlp_forward_tensor', 'get_swiglu_mlp_version']),
    ('attention_tensor_direct.dll', ['attention_tensor_direct', 'softmax_tensor_direct', 'get_attention_tensor_direct_version']),
    ('libkv_cache_manager.dll', ['kv_cache_allocate', 'kv_cache_free', 'kv_cache_slice', 'kv_cache_set_slice', 'get_kv_cache_version']),
    ('libtoken_cache.dll', ['rolling_hash', 'fnv1a_hash', 'find_prefix_match', 'get_token_cache_version']),
    ('libspeculative_decode.dll', ['generate_draft_tokens', 'verify_draft_tokens', 'get_speculative_version']),
]

loaded = 0
failed = 0
handles = {}

for dll_name, expected_exports in DLLS:
    dll_path = DLL_DIR / dll_name
    
    if not dll_path.exists():
        print(f"[MISSING] {dll_name}")
        failed += 1
        continue
    
    try:
        handle = ctypes.CDLL(str(dll_path))
        handles[dll_name] = handle
        
        # Verificar exports
        exports_found = 0
        exports_missing = 0
        
        for export in expected_exports:
            try:
                getattr(handle, export)
                exports_found += 1
            except AttributeError:
                print(f"  [WARN] Export '{export}' not found")
                exports_missing += 1
        
        size_mb = dll_path.stat().st_size / (1024 * 1024)
        status = "OK" if exports_missing == 0 else "PARTIAL"
        print(f"[OK] {dll_name} ({size_mb:.2f} MB) - {status} ({exports_found}/{len(expected_exports)} exports)")
        loaded += 1
        
    except Exception as e:
        print(f"[FAIL] {dll_name} failed: {e}")
        failed += 1

print()
print("=" * 70)
print("=== Summary ===")
print("=" * 70)
print(f"Loaded: {loaded}/{len(DLLS)}")
print(f"Failed: {failed}/{len(DLLS)}")
print()

# Testar função básica do memory_guardian
if 'memory_guardian.dll' in handles:
    print("=== Testing memory_guardian Functions ===")
    mg = handles['memory_guardian.dll']
    
    try:
        # Testar get_process_memory_mb
        mg.get_process_memory_mb.restype = ctypes.c_uint64
        mem_usage = mg.get_process_memory_mb()
        print(f"  Current process memory: {mem_usage} MB")
        
        # Testar print_memory_status
        print("  Calling print_memory_status():")
        mg.print_memory_status()
        
    except Exception as e:
        print(f"  Error testing functions: {e}")

print()
if failed > 0:
    print("[FAIL] Some DLLs failed to load")
    sys.exit(1)
else:
    print("[SUCCESS] All DLLs loaded successfully!")
    sys.exit(0)
