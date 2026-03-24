#!/usr/bin/env python3
"""Copiar DLLs CUDA para diretório common."""

import shutil
from pathlib import Path

cuda_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "cuda"
common_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"

dlls_to_copy = [
    'cuda_kernels.dll',
    'cuda_norm.dll',
    'cuda_attention.dll',
]

print(f"Origem: {cuda_dir}")
print(f"Destino: {common_dir}")
print()

for dll in dlls_to_copy:
    src = cuda_dir / dll
    dst = common_dir / dll
    if src.exists():
        shutil.copy(src, dst)
        print(f"[OK] {dll} copiada ({dst.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"[MISSING] {dll}")

print()
print("DLLs copiadas com sucesso!")
