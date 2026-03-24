#!/usr/bin/env python3
"""
Script de validação de DLLs - Inference PIO

Verifica se todas as DLLs críticas foram compiladas e podem ser carregadas.
"""

import os
import sys
import ctypes
from pathlib import Path

def validate_dlls():
    """Validar todas as DLLs críticas."""
    
    # Diretório das DLLs
    project_root = Path(__file__).parent.parent
    common_dir = project_root / "src" / "inference_pio" / "plugins" / "common"
    
    # DLLs críticas para testar
    dlls_criticas = [
        "libtensor_ops.dll",       # Operações básicas de tensor
        "cpp_tensor_ops.dll",      # Wrapper de operações C++
        "libactivations.dll",      # ReLU, Sigmoid, SiLU, GELU
        "librms_norm.dll",         # RMSNorm
        "libsoftmax_cpp.dll",      # Softmax
        "libsmall_matmul.dll",     # MatMul otimizado
        "attention_tensor_direct.dll",  # Attention
        "libmrope.dll",            # RoPE multi-dimensional
        "libswiglu_mlp.dll",       # SwiGLU MLP
    ]
    
    print("=" * 70)
    print("=== VALIDACAO DE DLLS - INFERENCE PIO ===")
    print("=" * 70)
    print(f"\nDiretório: {common_dir.absolute()}")
    print()
    
    # Verificar se diretório existe
    if not common_dir.exists():
        print(f"[ERRO] Diretório não encontrado: {common_dir}")
        return 1
    
    # Adicionar diretórios ao PATH para carregamento
    strawberry_dir = r"C:\Strawberry\c\bin"
    
    os.add_dll_directory(str(common_dir.absolute()))
    if os.path.exists(strawberry_dir):
        os.add_dll_directory(strawberry_dir)
    
    os.environ["PATH"] = str(common_dir.absolute()) + os.pathsep + strawberry_dir + os.pathsep + os.environ.get("PATH", "")
    
    # Verificar existência e carregamento
    resultados = {
        "exists": 0,
        "missing": 0,
        "loaded": 0,
        "failed": 0,
    }
    
    print("-" * 70)
    print("Verificando DLLs:")
    print("-" * 70)
    
    for dll in dlls_criticas:
        dll_path = common_dir / dll
        
        if not dll_path.exists():
            print(f"  [MISSING] {dll}")
            resultados["missing"] += 1
            continue
        
        resultados["exists"] += 1
        size_mb = dll_path.stat().st_size / (1024 * 1024)
        
        try:
            handle = ctypes.CDLL(str(dll_path))
            print(f"  [OK] {dll} ({size_mb:.2f} MB) - CARREGADA")
            resultados["loaded"] += 1
        except Exception as e:
            error_msg = str(e)[:60]
            print(f"  [FAIL] {dll} ({size_mb:.2f} MB) - ERRO: {error_msg}")
            resultados["failed"] += 1
    
    # Resumo
    print()
    print("=" * 70)
    print("=== RESUMO ===")
    print("=" * 70)
    print(f"Total DLLs críticas: {len(dlls_criticas)}")
    print(f"  - Existem: {resultados['exists']}/{len(dlls_criticas)}")
    print(f"  - Faltando: {resultados['missing']}/{len(dlls_criticas)}")
    print(f"  - Carregadas: {resultados['loaded']}/{len(dlls_criticas)}")
    print(f"  - Falha: {resultados['failed']}/{len(dlls_criticas)}")
    print("=" * 70)
    
    # Status final
    if resultados["missing"] == 0 and resultados["failed"] == 0:
        print()
        print("[SUCCESS] Todas as DLLs compiladas e carregadas com sucesso!")
        print()
        return 0
    else:
        print()
        print(f"[FAIL] {resultados['missing'] + resultados['failed']} DLLs com problemas")
        print()
        return 1


if __name__ == "__main__":
    sys.exit(validate_dlls())
