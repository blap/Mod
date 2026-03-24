#!/usr/bin/env python3
"""Verificar dependências faltando usando ctypes."""

import ctypes
from pathlib import Path
import os

dll_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"
cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"

# Adicionar diretórios
os.add_dll_directory(str(dll_dir))
if os.path.exists(cuda_bin):
    os.add_dll_directory(cuda_bin)

# Lista completa de DLLs que podem ser dependências
all_dlls = [
    # Nossas DLLs
    'memory_guardian.dll',
    'libswiglu_tensor_direct.dll',
    'attention_tensor_direct.dll',
    'libkv_cache_manager.dll',
    'liblm_head_matmul_tensor.dll',
    'gqa.dll',
    'tensor_ops.dll',
    'cuda_kernels.dll',
    'cuda_norm.dll',
    'cuda_attention.dll',
    'cudart64_12.dll',
    # System DLLs that might be needed
    'MSVCP140.dll',
    'VCRUNTIME140.dll',
    'VCRUNTIME140_1.dll',
]

print("Carregando todas as dependências conhecidas...")
for dll in all_dlls:
    try:
        ctypes.CDLL(dll, winmode=0)
    except:
        pass

print()
print("Tentando carregar lazy_model_loader.dll com winmode=0x00000008 (LOAD_WITH_ALTERED_SEARCH_PATH)...")

lazy_path = dll_dir / "lazy_model_loader.dll"

# Try with different flags
try:
    # LOAD_WITH_ALTERED_SEARCH_PATH
    handle = ctypes.CDLL(str(lazy_path), winmode=0x00000008)
    print("[OK] lazy_model_loader.dll carregada com LOAD_WITH_ALTERED_SEARCH_PATH")
except Exception as e:
    print(f"[FAIL] LOAD_WITH_ALTERED_SEARCH_PATH: {e}")

try:
    # Default
    handle = ctypes.CDLL(str(lazy_path))
    print("[OK] lazy_model_loader.dll carregada com default")
except Exception as e:
    print(f"[FAIL] Default: {e}")
