#!/usr/bin/env python3
"""Verificar dependências da lazy_model_loader.dll."""

import ctypes
from pathlib import Path
import os

dll_path = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common" / "lazy_model_loader.dll"

print(f"Verificando: {dll_path}")
print(f"Existe: {dll_path.exists()}")
print(f"Tamanho: {dll_path.stat().st_size / 1024:.1f} KB")
print()

# Adicionar diretório ao PATH para dependências
dll_dir = dll_path.parent
os.add_dll_directory(str(dll_dir))

# Adicionar diretório CUDA ao PATH
cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
if os.path.exists(cuda_bin):
    os.add_dll_directory(cuda_bin)
    print(f"Adicionado ao PATH: {cuda_bin}")

print()
print("Tentando carregar...")

try:
    handle = ctypes.CDLL(str(dll_path), winmode=0)
    print("[OK] lazy_model_loader.dll carregada com sucesso")
except Exception as e:
    print(f"[FAIL] Erro: {e}")
