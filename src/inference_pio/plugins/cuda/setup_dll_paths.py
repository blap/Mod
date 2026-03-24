#!/usr/bin/env python3
"""
Setup DLL Paths - Corrige paths das DLLs CUDA

Este script copia as DLLs do diretório atual para native_src
para compatibilidade com o código existente.
"""

import os
import shutil
from pathlib import Path

def setup_dll_paths():
    """Copiar DLLs para native_src."""
    # Diretório atual das DLLs
    plugins_cuda = Path(__file__).parent
    
    # Verificar se DLLs existem aqui
    if not (plugins_cuda / "cuda_norm.dll").exists():
        print(f"ERRO: DLLs não encontradas em {plugins_cuda}")
        return
    
    native_src = plugins_cuda / "native_src"
    
    # Criar native_src se não existir
    native_src.mkdir(exist_ok=True)
    
    # DLLs para copiar
    dlls = [
        "cuda_norm.dll",
        "cuda_attention.dll",
        "cuda_kernels.dll",
        "cuda_matmul.dll",
        "cuda_mlp.dll",
        "cuda_softmax.dll",
        "libtensor_ops.dll",
        "libcuda_optimizations.dll",
    ]
    
    copied = 0
    for dll in dlls:
        src = plugins_cuda / dll
        dst = native_src / dll
        
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"✓ Copiado: {dll}")
            copied += 1
        elif dst.exists():
            print(f"  Já existe: {dll}")
        else:
            print(f"  Não encontrado: {dll}")
    
    print(f"\nSetup completo! {copied} DLLs copiadas para native_src/")

if __name__ == "__main__":
    setup_dll_paths()
