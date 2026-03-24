#!/usr/bin/env python3
"""
Script Completo para Eliminação do Diretório common/

Este script:
1. Verifica dependências externas
2. Elimina o diretório common/
3. Valida a eliminação
4. Executa testes de validação

Uso:
    python scripts/eliminate_common_final.py
"""

import ast
import os
import re
import shutil
import sys
import unittest
from pathlib import Path
from typing import List, Tuple


# ============================================================================
# FASE 1: VERIFICAÇÃO
# ============================================================================

def check_external_dependencies(src_dir: Path) -> List[Tuple[str, int, str]]:
    """Verificar imports externos de common/ usando AST parsing"""
    violations = []

    for py_file in src_dir.rglob("*.py"):
        # Ignorar __pycache__ e próprio common
        if "__pycache__" in str(py_file):
            continue
        rel_path = str(py_file.relative_to(src_dir))
        if rel_path.startswith("common" + os.sep) or rel_path == "common":
            continue

        try:
            with open(py_file, "r", encoding="utf-8") as f:
                content = f.read()

            # Usar AST para encontrar imports reais (ignora strings e comentários)
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        if node.module:
                            # Bloquear apenas inference_pio.common.* (não plugins.common)
                            if node.module.startswith("inference_pio.common.") or \
                               node.module == "inference_pio.common":
                                violations.append((str(py_file), node.lineno, f"from {node.module} import ..."))
                            # Bloquear imports relativos do tipo ...common (mas não ...plugins.common)
                            elif node.module == "common" or \
                                 (node.module.endswith(".common") and "plugins" not in node.module):
                                violations.append((str(py_file), node.lineno, f"from {node.module} import ..."))
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            # Apenas inference_pio.common.* (não plugins.common)
                            if alias.name.startswith("inference_pio.common."):
                                violations.append((str(py_file), node.lineno, f"import {alias.name}"))
            except SyntaxError:
                # Fallback regex apenas se AST falhar
                for i, line in enumerate(content.split("\n"), 1):
                    if re.search(r"^\s*from\s+inference_pio\.common\.", line):
                        violations.append((str(py_file), i, line.strip()))
        except Exception:
            pass

    return violations


def count_files(directory: Path) -> Tuple[int, int]:
    """Contar arquivos totais e Python"""
    all_files = list(directory.rglob("*"))
    py_files = [f for f in all_files if f.suffix == ".py"]
    return len(all_files), len(py_files)


# ============================================================================
# FASE 2: ELIMINAÇÃO
# ============================================================================

def delete_directory(directory: Path) -> bool:
    """Eliminar diretório recursivamente"""
    try:
        shutil.rmtree(directory)
        return True
    except Exception as e:
        print(f"Erro ao eliminar: {e}")
        return False


# ============================================================================
# FASE 3: VALIDAÇÃO
# ============================================================================

def validate_elimination(src_dir: Path) -> bool:
    """Validar que diretório foi eliminado"""
    common_dir = src_dir / "common"
    return not common_dir.exists()


def check_zero_common_imports(src_dir: Path) -> List[Tuple[str, List[Tuple[int, str]]]]:
    """Verificar zero imports de common/ em arquivos fora do common/"""
    violations = {}

    for py_file in src_dir.rglob("*.py"):
        # Ignorar __pycache__ e common
        if "__pycache__" in str(py_file):
            continue
        rel_path = str(py_file.relative_to(src_dir))
        if rel_path.startswith("common" + os.sep) or rel_path == "common":
            continue

        try:
            with open(py_file, "r", encoding="utf-8") as f:
                content = f.read()

            file_violations = []

            # AST parsing
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        # Apenas inference_pio.common.* (não plugins.common)
                        if node.module and node.module.startswith("inference_pio.common."):
                            file_violations.append((node.lineno, f"from {node.module} import ..."))
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.startswith("inference_pio.common."):
                                file_violations.append((node.lineno, f"import {alias.name}"))
            except SyntaxError:
                # Fallback regex
                for i, line in enumerate(content.split("\n"), 1):
                    if re.search(r"from\s+inference_pio\.common\.", line):
                        file_violations.append((i, line.strip()))

            if file_violations:
                violations[str(py_file)] = file_violations

        except Exception:
            pass

    return violations


def test_imports(module_paths: List[str], src_dir: Path) -> List[Tuple[str, str]]:
    """Testar import de módulos"""
    sys.path.insert(0, str(src_dir.parent))
    failures = []

    for module_path in module_paths:
        try:
            __import__(module_path)
            print(f"  ✅ {module_path}")
        except ImportError as e:
            if "common" in str(e):
                failures.append((module_path, str(e)))
                print(f"  ❌ {module_path}: {e}")
            else:
                print(f"  ⚠️  {module_path}: {e} (não relacionado a common)")

    return failures


# ============================================================================
# MAIN
# ============================================================================

def main():
    base_dir = Path(r"C:\Users\Admin\Documents\GitHub\Mod")
    src_dir = base_dir / "src" / "inference_pio"
    common_dir = src_dir / "common"

    print("=" * 70)
    print("ELIMINAÇÃO DO DIRETÓRIO common/")
    print("=" * 70)

    # FASE 1: Verificação
    print("\n[FASE 1/3] Verificando dependências externas...")

    if not common_dir.exists():
        print("  ⚠️  Diretório common/ já não existe")
        print("\nValidação direta...")
        violations = check_zero_common_imports(src_dir)
        if violations:
            print(f"  ❌ {len(violations)} arquivos com imports de common/")
            for fp, vios in violations.items():
                print(f"\n    {fp}:")
                for ln, code in vios:
                    print(f"      Linha {ln}: {code}")
            return 1
        else:
            print("  ✅ Zero imports de common/")
            print("\n✅ JÁ ELIMINADO - VALIDAÇÃO PASSOU")
            return 0

    violations = check_external_dependencies(src_dir)

    if violations:
        print(f"  ❌ {len(violations)} dependências externas encontradas:\n")
        for fp, ln, code in violations[:10]:
            print(f"    {fp}:{ln}: {code}")
        if len(violations) > 10:
            print(f"    ... e mais {len(violations) - 10} violações")
        print("\n  Não é seguro eliminar o diretório common/")
        return 1

    print("  ✅ Zero dependências externas")

    # Contar arquivos
    total, py_count = count_files(common_dir)
    print(f"\n📁 Diretório common/:")
    print(f"     Total arquivos: {total}")
    print(f"     Arquivos Python: {py_count}")

    # FASE 2: Eliminação
    print("\n[FASE 2/3] Eliminando diretório common/...")

    if delete_directory(common_dir):
        print("  ✅ Diretório eliminado")
    else:
        print("  ❌ Falha ao eliminar")
        return 1

    # FASE 3: Validação
    print("\n[FASE 3/3] Validando eliminação...")

    if not validate_elimination(src_dir):
        print("  ❌ Diretório ainda existe")
        return 1

    print("  ✅ Diretório não existe mais")

    # Verificar imports
    print("\n  Verificando imports de common/...")
    violations = check_zero_common_imports(src_dir)

    if violations:
        print(f"  ❌ {len(violations)} arquivos com imports de common/")
        for fp, vios in violations.items():
            print(f"\n    {fp}:")
            for ln, code in vios:
                print(f"      Linha {ln}: {code}")
        return 1

    print("  ✅ Zero imports de common/")

    # Testar imports de plugins e modelos
    print("\n  Testando imports de plugins...")
    plugin_failures = test_imports([
        "inference_pio.plugins.cpu.plugin",
        "inference_pio.plugins.cuda.plugin",
    ], src_dir)

    print("\n  Testando imports de modelos...")
    model_failures = test_imports([
        "inference_pio.models.qwen3_vl_2b.model",
        "inference_pio.models.qwen3_0_6b.model",
    ], src_dir)

    if plugin_failures or model_failures:
        print("\n  ❌ Alguns imports falharam")
        return 1

    print("\n" + "=" * 70)
    print("✅ ELIMINAÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 70)
    print("\nPróximos passos:")
    print("  1. Execute: python tests/test_common_elimination.py")
    print("  2. Execute: python -m pytest tests/ -v")
    print("  3. Verifique CHANGELOG.md")

    return 0


if __name__ == "__main__":
    sys.exit(main())
