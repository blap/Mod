#!/usr/bin/env python3
"""
Build script para compilar todas DLLs C++ com Memory Guardian atualizado.

Este script recompila:
1. memory_guardian.dll - Base (atualizado)
2. libswiglu_tensor_direct.dll - Usa memory_guardian.h
3. attention_tensor_direct.dll - Usa memory_guardian.h
4. libkv_cache_manager.dll - Usa memory_guardian.h (dynamic load)
5. libtoken_cache.dll - Usa memory_guardian.h (dynamic load)
6. libspeculative_decode.dll - Usa memory_guardian.h (dynamic load)

Requisitos:
- MSVC (Visual Studio) no PATH
- Executar do prompt do Developer Command Prompt for VS

Uso:
    python scripts/build_all_dlls.py
"""

import os
import subprocess
import sys
from pathlib import Path

# Diretório das DLLs
DLL_DIR = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "common"

# Comando do compilador MSVC
CL_CMD = "cl"

# Lista de DLLs para compilar
# Formato: (arquivo_source, nome_dll, flags_adicionais)
DLLS = [
    ("memory_guardian.cpp", "memory_guardian.dll", []),
    ("swiglu_mlp.cpp", "libswiglu_tensor_direct.dll", ["/openmp"]),
    ("attention_tensor_direct.cpp", "attention_tensor_direct.dll", ["/openmp"]),
    ("kv_cache_manager.cpp", "libkv_cache_manager.dll", []),
    ("token_cache.cpp", "libtoken_cache.dll", []),
    ("speculative_decode.cpp", "libspeculative_decode.dll", []),
]


def setup_msvc_env():
    """Configurar ambiente MSVC se necessário."""
    # Verificar se estamos no Developer Command Prompt
    if "VSINSTALLDIR" not in os.environ and "VCINSTALLDIR" not in os.environ:
        print("[AVISO] Variaveis de ambiente do Visual Studio nao encontradas.")
        print("Execute este script no 'Developer Command Prompt for VS'.")
        print("Tentando continuar mesmo assim...\n")
        return False
    return True


def build_dll(src, dst, extra_flags):
    """
    Compilar uma DLL.
    
    Args:
        src: Nome do arquivo fonte (.cpp)
        dst: Nome da DLL de saida
        extra_flags: Flags adicionais para o compilador
    
    Returns:
        True se sucesso, False se falha
    """
    # Comando de compilacao
    flags = ["/LD", "/O2", "/I.", "/std:c++17", "/utf-8"]
    flags.extend(extra_flags)
    
    # Adicionar flags de otimizacao para Windows
    flags.append("/DNDEBUG")
    
    cmd_parts = [CL_CMD] + flags + [src, f"/Fe{dst}"]
    cmd = " ".join(cmd_parts)
    
    print(f"Building {dst}...")
    print(f"  Command: {cmd}")
    
    result = subprocess.run(
        cmd,
        shell=True,
        cwd=str(DLL_DIR),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace'
    )
    
    if result.returncode == 0:
        print(f"  [OK] {dst} built successfully")
        return True
    else:
        print(f"  [FAIL] {dst} failed:")
        if result.stdout:
            print("  STDOUT:")
            for line in result.stdout.strip().split('\n'):
                print(f"    {line}")
        if result.stderr:
            print("  STDERR:")
            for line in result.stderr.strip().split('\n'):
                print(f"    {line}")
        return False


def validate_dlls():
    """
    Validar que todas as DLLs foram criadas.
    
    Returns:
        Lista de DLLs que existem no diretorio
    """
    existing = []
    missing = []
    
    for _, dst, _ in DLLS:
        dll_path = DLL_DIR / dst
        if dll_path.exists():
            size_mb = dll_path.stat().st_size / (1024 * 1024)
            print(f"  [OK] {dst} ({size_mb:.2f} MB)")
            existing.append(dst)
        else:
            print(f"  [MISSING] {dst} NOT FOUND")
            missing.append(dst)
    
    return existing, missing


def test_dll_loading():
    """
    Testar carregamento basico das DLLs.
    
    Returns:
        True se todas carregarem, False se alguma falhar
    """
    print("\n" + "=" * 70)
    print("=== Testing DLL Loading ===")
    print("=" * 70 + "\n")
    
    import ctypes
    
    dlls_to_test = [
        'memory_guardian.dll',
        'libswiglu_tensor_direct.dll',
        'attention_tensor_direct.dll',
        'libkv_cache_manager.dll',
        'libtoken_cache.dll',
        'libspeculative_decode.dll',
    ]
    
    loaded = 0
    failed = 0
    
    for dll_name in dlls_to_test:
        dll_path = DLL_DIR / dll_name
        try:
            handle = ctypes.CDLL(str(dll_path))
            print(f"  [OK] {dll_name} loaded")
            loaded += 1
        except Exception as e:
            print(f"  [FAIL] {dll_name} failed: {e}")
            failed += 1
    
    print(f"\nLoading: {loaded}/{len(dlls_to_test)} successful")
    return failed == 0


def main():
    """Funcao principal."""
    print("=" * 70)
    print("=== Building All DLLs with Updated Memory Guardian ===")
    print("=" * 70)
    print()
    
    # Verificar ambiente MSVC
    msvc_ready = setup_msvc_env()
    
    # Verificar se diretorio existe
    if not DLL_DIR.exists():
        print(f"ERRO: Diretorio nao encontrado: {DLL_DIR}")
        sys.exit(1)
    
    print(f"Source directory: {DLL_DIR}")
    print()
    
    # Build de cada DLL
    success = 0
    failed = 0
    build_order = []
    
    for src, dst, extra_flags in DLLS:
        print("-" * 70)
        build_order.append(dst)
        if build_dll(src, dst, extra_flags):
            success += 1
        else:
            failed += 1
        print()
    
    # Resumo do build
    print("=" * 70)
    print("=== Build Summary ===")
    print("=" * 70)
    print(f"Success: {success}/{len(DLLS)}")
    print(f"Failed: {failed}/{len(DLLS)}")
    print()
    
    # Validar DLLs criadas
    print("=== Validating Created DLLs ===")
    existing, missing = validate_dlls()
    print()
    
    if failed > 0 or len(missing) > 0:
        print("[FAIL] Build completed with errors")
        sys.exit(1)
    else:
        print("[SUCCESS] All DLLs built successfully!")
        
        # Testar carregamento
        test_dll_loading()
        
        sys.exit(0)


if __name__ == "__main__":
    main()
