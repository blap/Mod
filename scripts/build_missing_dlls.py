#!/usr/bin/env python3
"""
Build script para compilar DLLs faltantes para aumentar cobertura de testes.

DLLs para compilar:
1. libtensor_ops.dll - Operações básicas de tensor (já existe em cpu/, copiar para common/)
2. libactivations.dll - ReLU, Sigmoid, SiLU, GELU
3. librms_norm.dll - RMSNorm
4. libsoftmax_cpp.dll - Softmax
5. libsmall_matmul.dll - MatMul otimizado
6. libmrope.dll - RoPE multi-dimensional

Uso:
    python scripts/build_missing_dlls.py
"""

import os
import subprocess
import sys
import shutil
from pathlib import Path

# Diretórios
PROJECT_ROOT = Path(__file__).parent.parent
COMMON_DIR = PROJECT_ROOT / "src" / "inference_pio" / "plugins" / "common"
CPU_DIR = PROJECT_ROOT / "src" / "inference_pio" / "plugins" / "cpu"

# Compilador (priorizar Strawberry Perl para compatibilidade)
COMPILER = r"C:\Strawberry\c\bin\g++.exe"
if not os.path.exists(COMPILER):
    COMPILER = "g++"

# Flags de compilação (compatibilidade universal - sem SIMD flags)
COMPILE_FLAGS = [
    "-O3",  # Maximum optimization
    "-std=c++17",
    "-fopenmp",  # OpenMP for parallelization
    "-shared",  # Build shared library
    "-Wall",
    "-Wextra",
    "-DWIN32_LEAN_AND_MEAN",
    "-D_CRT_SECURE_NO_WARNINGS",
]


def build_dll(source_file: str, output_name: str, extra_flags=None) -> bool:
    """
    Compilar uma DLL.

    Args:
        source_file: Nome do arquivo fonte (.cpp)
        output_name: Nome da DLL de saída
        extra_flags: Flags adicionais para o compilador

    Returns:
        True se sucesso, False se falha
    """
    source_path = COMMON_DIR / source_file
    output_path = COMMON_DIR / output_name

    if not source_path.exists():
        print(f"  [ERRO] Fonte não encontrada: {source_path}")
        return False

    # Flags de compilação
    flags = COMPILE_FLAGS.copy()
    if extra_flags:
        flags.extend(extra_flags)

    # Comando de compilação
    cmd = [COMPILER] + flags + ["-o", str(output_path), str(source_path)]

    print(f"Building {output_name}...")
    print(f"  Source: {source_file}")
    print(f"  Command: {' '.join(cmd)}")

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace'
    )

    if result.returncode == 0:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"  [OK] {output_name} built successfully ({size_mb:.2f} MB)")
        return True
    else:
        print(f"  [FAIL] {output_name} failed:")
        if result.stdout:
            print("  STDOUT:")
            for line in result.stdout.strip().split('\n')[:10]:
                print(f"    {line}")
        if result.stderr:
            print("  STDERR:")
            for line in result.stderr.strip().split('\n')[:10]:
                print(f"    {line}")
        return False


def copy_dll(source: str, dest: str) -> bool:
    """Copiar DLL de um diretório para outro."""
    src_path = source
    dst_path = dest

    if not os.path.exists(src_path):
        print(f"  [ERRO] Fonte não encontrada: {src_path}")
        return False

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copy2(src_path, dst_path)
    size_mb = os.path.getsize(dst_path) / (1024 * 1024)
    print(f"  [OK] Copied {os.path.basename(src_path)} ({size_mb:.2f} MB)")
    return True


def validate_dlls():
    """Validar que todas as DLLs foram criadas."""
    dlls_needed = [
        "libtensor_ops.dll",
        "cpp_tensor_ops.dll",
        "libactivations.dll",
        "librms_norm.dll",
        "libsoftmax_cpp.dll",
        "libsmall_matmul.dll",
        "attention_tensor_direct.dll",
        "libmrope.dll",
        "libswiglu_mlp.dll",
    ]

    print("\n" + "=" * 70)
    print("=== Validating DLLs ===")
    print("=" * 70)

    existing = []
    missing = []

    for dll_name in dlls_needed:
        dll_path = COMMON_DIR / dll_name
        if dll_path.exists():
            size_mb = dll_path.stat().st_size / (1024 * 1024)
            print(f"  [OK] {dll_name} ({size_mb:.2f} MB)")
            existing.append(dll_name)
        else:
            print(f"  [MISSING] {dll_name} NOT FOUND")
            missing.append(dll_name)

    return existing, missing


def test_dll_loading():
    """Testar carregamento básico das DLLs."""
    print("\n" + "=" * 70)
    print("=== Testing DLL Loading ===")
    print("=" * 70)

    import ctypes

    dlls_to_test = [
        'libtensor_ops.dll',
        'cpp_tensor_ops.dll',
        'libactivations.dll',
        'librms_norm.dll',
        'libsoftmax_cpp.dll',
        'libsmall_matmul.dll',
        'attention_tensor_direct.dll',
        'libmrope.dll',
        'libswiglu_mlp.dll',
    ]

    loaded = 0
    failed = 0

    for dll_name in dlls_to_test:
        dll_path = COMMON_DIR / dll_name
        if not dll_path.exists():
            print(f"  [SKIP] {dll_name} (not found)")
            continue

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
    """Função principal."""
    print("=" * 70)
    print("=== Building Missing DLLs for Test Coverage ===")
    print("=" * 70)
    print()

    # Verificar se diretório existe
    if not COMMON_DIR.exists():
        print(f"ERRO: Diretório não encontrado: {COMMON_DIR}")
        sys.exit(1)

    print(f"Common directory: {COMMON_DIR}")
    print(f"Compiler: {COMPILER}")
    print()

    results = {}

    # ========================================================================
    # 1. libtensor_ops.dll - Copiar de cpu/ para common/
    # ========================================================================

    print("-" * 70)
    print("STEP 1: Copy libtensor_ops.dll from cpu/ to common/")
    print("-" * 70)

    tensor_ops_src = CPU_DIR / "libtensor_ops.dll"
    tensor_ops_dst = COMMON_DIR / "libtensor_ops.dll"
    results["libtensor_ops"] = copy_dll(str(tensor_ops_src), str(tensor_ops_dst))
    print()

    # ========================================================================
    # 2. libactivations.dll
    # ========================================================================

    print("-" * 70)
    print("STEP 2: Building libactivations.dll")
    print("-" * 70)
    results["libactivations"] = build_dll("activations.cpp", "libactivations.dll")
    print()

    # ========================================================================
    # 3. librms_norm.dll
    # ========================================================================

    print("-" * 70)
    print("STEP 3: Building librms_norm.dll")
    print("-" * 70)
    results["librms_norm"] = build_dll("rms_norm.cpp", "librms_norm.dll")
    print()

    # ========================================================================
    # 4. libsoftmax_cpp.dll
    # ========================================================================

    print("-" * 70)
    print("STEP 4: Building libsoftmax_cpp.dll")
    print("-" * 70)
    results["libsoftmax_cpp"] = build_dll("softmax_cpp.cpp", "libsoftmax_cpp.dll")
    print()

    # ========================================================================
    # 5. libsmall_matmul.dll
    # ========================================================================

    print("-" * 70)
    print("STEP 5: Building libsmall_matmul.dll")
    print("-" * 70)
    results["libsmall_matmul"] = build_dll("small_matmul.cpp", "libsmall_matmul.dll")
    print()

    # ========================================================================
    # 6. libmrope.dll
    # ========================================================================

    print("-" * 70)
    print("STEP 6: Building libmrope.dll")
    print("-" * 70)
    results["libmrope"] = build_dll("mrope.cpp", "libmrope.dll")
    print()

    # ========================================================================
    # DLLs já existentes (apenas verificar)
    # ========================================================================

    print("-" * 70)
    print("STEP 7: Verifying existing DLLs")
    print("-" * 70)

    existing_dlls = {
        "cpp_tensor_ops": COMMON_DIR / "cpp_tensor_ops.dll",
        "attention_tensor_direct": COMMON_DIR / "attention_tensor_direct.dll",
        "libswiglu_mlp": COMMON_DIR / "libswiglu_mlp.dll",
    }

    for name, path in existing_dlls.items():
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  [OK] {name} exists ({size_mb:.2f} MB)")
            results[name] = True
        else:
            print(f"  [MISSING] {name} NOT FOUND")
            results[name] = False
    print()

    # ========================================================================
    # BUILD SUMMARY
    # ========================================================================

    print("=" * 70)
    print("=== BUILD SUMMARY ===")
    print("=" * 70)

    success_count = sum(1 for v in results.values() if v)
    total_count = len(results)

    for lib_name, success in results.items():
        status = "[SUCCESS]" if success else "[FAILED]"
        print(f"  {lib_name}: {status}")

    print()
    print(f"Total: {success_count}/{total_count} DLLs built successfully")
    print()

    # Validar DLLs criadas
    existing, missing = validate_dlls()

    print()
    print("=" * 70)
    print("=== CPU COMPATIBILITY ===")
    print("=" * 70)
    print("These libraries work on ALL x86-64 CPUs:")
    print("  - Intel: Core 2 Duo, i3, i5, i7, i9, Xeon (all generations)")
    print("  - AMD: Athlon 64, Phenom, Ryzen, Threadripper (all generations)")
    print("  - No AVX required - portable fallback always available")
    print("  - AVX2/AVX512 used automatically when detected at runtime")
    print("=" * 70)

    # Testar carregamento
    if success_count == total_count:
        print("\n[SUCCESS] All DLLs built successfully!")
        test_dll_loading()
        sys.exit(0)
    else:
        print(f"\n[FAIL] Build completed with {total_count - success_count} errors")
        sys.exit(1)


if __name__ == "__main__":
    main()
