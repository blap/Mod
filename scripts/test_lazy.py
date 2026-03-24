#!/usr/bin/env python3
"""Teste específico para lazy_model_loader.dll."""

import ctypes
import os
from pathlib import Path

dll_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"
cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"

# Adicionar diretórios ao DLL search path
os.add_dll_directory(str(dll_dir))
if os.path.exists(cuda_bin):
    os.add_dll_directory(cuda_bin)

# Adicionar ao PATH do Windows também
os.environ['PATH'] = str(dll_dir) + os.pathsep + cuda_bin + os.pathsep + os.environ.get('PATH', '')

print("Diretório das DLLs:", dll_dir)
print("CUDA bin:", cuda_bin)
print()

# Carregar dependências na ordem exata
deps = [
    'memory_guardian.dll',
    'libswiglu_tensor_direct.dll',
    'liblm_head_matmul_tensor.dll',
    'libgqa.dll',
    'tensor_ops.dll',
    'cudart64_12.dll',
]

print("Carregando dependências...")
for dep in deps:
    try:
        handle = ctypes.CDLL(dep, winmode=0)
        print(f"  [OK] {dep}")
    except Exception as e:
        print(f"  [FAIL] {dep}: {e}")

print()
print("Carregando lazy_model_loader.dll...")

# Tentar carregar apenas pelo nome (sem path)
try:
    handle = ctypes.CDLL('lazy_model_loader.dll', winmode=0)
    print("[OK] lazy_model_loader.dll carregada pelo nome!")
except Exception as e:
    print(f"[FAIL] Pelo nome: {e}")

# Tentar com path absoluto
try:
    lazy_path = dll_dir / "lazy_model_loader.dll"
    handle = ctypes.CDLL(str(lazy_path), winmode=0)
    print("[OK] lazy_model_loader.dll carregada pelo path!")
except Exception as e:
    print(f"[FAIL] Pelo path: {e}")

# Verificar se a DLL existe e seu tamanho
lazy_path = dll_dir / "lazy_model_loader.dll"
if lazy_path.exists():
    print(f"\nDLL existe: {lazy_path}")
    print(f"Tamanho: {lazy_path.stat().st_size / 1024:.1f} KB")
else:
    print(f"\nDLL NÃO existe: {lazy_path}")
