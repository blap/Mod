#!/usr/bin/env python3
"""Copiar cudart.dll do CUDA para diretório common."""

import shutil
from pathlib import Path

cuda_bin = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin")
common_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"

dlls_to_copy = [
    'cudart64_12.dll',  # CUDA 12 runtime
    'cudart.dll',
]

print(f"Origem: {cuda_bin}")
print(f"Destino: {common_dir}")
print()

for dll in dlls_to_copy:
    src = cuda_bin / dll
    dst = common_dir / dll
    if src.exists():
        shutil.copy(src, dst)
        print(f"[OK] {dll} copiada ({dst.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"[MISSING] {dll} não encontrada em {src}")
