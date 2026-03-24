#!/usr/bin/env python3
"""
Validação de Benchmarks - Inference PIO

Verifica:
- Zero numpy/pytest imports
- Zero FlashAttention v4
- Imports padronizados

Usage:
    python validar_benchmarks.py
"""

import ast
from pathlib import Path
from typing import List, Tuple


def validate_benchmark(file_path: Path) -> Tuple[bool, List[str]]:
    """
    Validar um arquivo de benchmark.

    Args:
        file_path: Caminho do arquivo

    Returns:
        (is_valid, violations)
    """
    violations = []

    try:
        content = file_path.read_text(encoding='utf-8')
        tree = ast.parse(content)

        for node in ast.walk(tree):
            # Zero numpy
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ('numpy', 'np'):
                        violations.append(f"import numpy proibido")

            # Zero pytest
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ('pytest',):
                        violations.append(f"import pytest proibido")

            # Zero v4
            if isinstance(node, ast.ImportFrom):
                if node.module and 'v4' in node.module.lower():
                    violations.append(f"FlashAttention v4 detectado em {node.module}")

        return len(violations) == 0, violations

    except SyntaxError as e:
        return False, [f"Erro de sintaxe: {e}"]
    except Exception as e:
        return False, [f"Erro inesperado: {e}"]


def main():
    """Validar todos os benchmarks."""
    print("="*70)
    print("VALIDAÇÃO DE BENCHMARKS - INFERENCE PIO")
    print("="*70)
    print()

    # Diretórios de benchmarks
    benchmark_dirs = [
        Path("benchmarks"),
        Path("models/qwen3_vl_2b/benchmarks"),
        Path("plugins/flash_attention/benchmarks"),
    ]

    all_violations = []
    files_checked = 0
    files_passed = 0

    for dir_path in benchmark_dirs:
        if not dir_path.exists():
            print(f"[SKIP] {dir_path} não existe")
            continue

        print(f"\nVerificando {dir_path}...")

        for bench_file in dir_path.rglob("*.py"):
            # Ignorar __pycache__ e resultados
            if "__pycache__" in str(bench_file) or "results" in str(bench_file):
                continue

            files_checked += 1
            is_valid, violations = validate_benchmark(bench_file)

            if is_valid:
                files_passed += 1
                print(f"  ✅ {bench_file.name}")
            else:
                print(f"  ❌ {bench_file.name}")
                for v in violations:
                    print(f"     - {v}")
                    all_violations.append(f"{bench_file}: {v}")

    # Resumo
    print("\n" + "="*70)
    print("RESUMO")
    print("="*70)
    print(f"Arquivos verificados: {files_checked}")
    print(f"Aprovados: {files_passed}")
    print(f"Reprovados: {files_checked - files_passed}")

    if all_violations:
        print(f"\n❌ {len(all_violations)} violações encontradas:")
        for v in all_violations:
            print(f"  - {v}")
        return 1
    else:
        print("\n✅ Todos os benchmarks estão atualizados!")
        return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
