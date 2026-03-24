#!/usr/bin/env python3
"""Carregar dependências antes da lazy_model_loader.dll."""

import ctypes
from pathlib import Path
import os

dll_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"
cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"

print("=" * 60)
print("Carregando dependências...")
print("=" * 60)

# Adicionar diretórios
os.add_dll_directory(str(dll_dir))
if os.path.exists(cuda_bin):
    os.add_dll_directory(cuda_bin)

# Carregar dependências na ordem correta
deps = [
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
]

loaded = []
for dep in deps:
    dep_path = dll_dir / dep
    if dep_path.exists():
        try:
            handle = ctypes.CDLL(str(dep_path), winmode=0)
            print(f"[OK] {dep}")
            loaded.append(dep)
        except Exception as e:
            print(f"[SKIP] {dep}: {e}")
    else:
        print(f"[MISSING] {dep}")

# Tentar carregar CUDA runtime (nome correto para CUDA 12)
cuda_runtime_names = ['cudart64_12.dll', 'cudart.dll', 'cudart64_11.dll', 'cudart64_10.dll']
for rt_name in cuda_runtime_names:
    try:
        ctypes.CDLL(rt_name, winmode=0)
        print(f"[OK] {rt_name}")
        break
    except Exception as e:
        print(f"[SKIP] {rt_name}: {e}")

print()
print("=" * 60)
print("Carregando lazy_model_loader.dll...")
print("=" * 60)

try:
    lazy_path = dll_dir / "lazy_model_loader.dll"
    handle = ctypes.CDLL(str(lazy_path), winmode=0)
    print("[OK] lazy_model_loader.dll carregada!")
    
    # Testar função
    if hasattr(handle, 'lazy_model_loader_create'):
        print("[OK] lazy_model_loader_create encontrada")
    else:
        print("[WARN] lazy_model_loader_create não encontrada")
        
except Exception as e:
    print(f"[FAIL] Erro: {e}")
