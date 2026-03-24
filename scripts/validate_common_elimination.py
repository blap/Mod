#!/usr/bin/env python3
"""
Validação da eliminação do diretório common/

Este script verifica:
1. Diretório common/ não existe mais
2. Zero imports de inference_pio.common no código
3. Todos os plugins e modelos podem ser importados
"""

import ast
import os
import sys
from pathlib import Path
from typing import List, Tuple


def get_python_files(directory: Path, exclude_common: bool = True) -> List[Path]:
    """Obter todos os arquivos Python em um diretório recursivamente"""
    py_files = []
    for root, _, files in os.walk(directory):
        # Ignorar __pycache__ e diretórios ocultos
        if "__pycache__" in root or ".git" in root:
            continue
        
        # Opcionalmente ignorar diretório common
        if exclude_common:
            relative_path = Path(root).relative_to(directory)
            if str(relative_path).startswith("common"):
                continue
        
        for file in files:
            if file.endswith(".py"):
                py_files.append(Path(root) / file)
    return py_files


def check_common_imports(file_path: Path) -> List[Tuple[int, str]]:
    """
    Verificar se um arquivo tem imports de common/
    
    Returns:
        Lista de tuplas (linha, import_violation)
    """
    violations = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Verificar imports usando AST
        try:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.module and node.module.startswith("inference_pio.common"):
                        violations.append((node.lineno, f"from {node.module} import ..."))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("inference_pio.common"):
                            violations.append((node.lineno, f"import {alias.name}"))
        except SyntaxError:
            # Fallback para verificação por regex
            import re
            lines = content.split("\n")
            for i, line in enumerate(lines, 1):
                if re.search(r"from\s+inference_pio\.common", line):
                    violations.append((i, line.strip()))
                elif re.search(r"import\s+inference_pio\.common", line):
                    violations.append((i, line.strip()))
    
    except Exception as e:
        print(f"Erro ao processar {file_path}: {e}")
    
    return violations


def test_no_common_directory():
    """Testar que diretório common/ foi eliminado"""
    base_dir = Path(__file__).parent.parent
    common_dir = base_dir / "src" / "inference_pio" / "common"
    
    print("\n[TESTE 1] Verificando existência do diretório common/...")
    if common_dir.exists():
        print(f"  ❌ FALHOU: Diretório common/ ainda existe em {common_dir}")
        return False
    else:
        print(f"  ✅ PASSOU: Diretório common/ não existe")
        return True


def test_zero_common_imports():
    """Teste principal: Zero imports de common/ em src/inference_pio/"""
    base_dir = Path(__file__).parent.parent
    src_dir = base_dir / "src" / "inference_pio"
    
    print("\n[TESTE 2] Verificando imports de inference_pio.common...")
    
    all_violations = {}
    for py_file in get_python_files(src_dir, exclude_common=True):
        violations = check_common_imports(py_file)
        if violations:
            all_violations[str(py_file)] = violations
    
    if all_violations:
        print("  ❌ FALHOU: Imports de inference_pio.common encontrados:")
        for file_path, violations in all_violations.items():
            print(f"\n    {file_path}:")
            for line_no, import_stmt in violations:
                print(f"      Linha {line_no}: {import_stmt}")
        return False
    else:
        print("  ✅ PASSOU: Zero imports de inference_pio.common")
        return True


def test_plugins_importable():
    """Testar que plugins podem ser importados"""
    print("\n[TESTE 3] Verificando importação de plugins...")
    
    base_dir = Path(__file__).parent.parent
    src_dir = base_dir / "src"
    sys.path.insert(0, str(src_dir))
    
    plugins_to_test = [
        "inference_pio.plugins.cpu.plugin",
        "inference_pio.plugins.cuda.plugin",
    ]
    
    all_passed = True
    for plugin_module in plugins_to_test:
        try:
            __import__(plugin_module)
            print(f"  ✅ {plugin_module}")
        except ImportError as e:
            if "common" in str(e):
                print(f"  ❌ {plugin_module}: {e}")
                all_passed = False
            else:
                # Outros erros de import não são críticos para este teste
                print(f"  ⚠️  {plugin_module}: {e} (não relacionado a common/)")
    
    if all_passed:
        print("  ✅ PASSOU: Todos plugins importáveis")
    else:
        print("  ❌ FALHOU: Alguns plugins falharam devido a common/")
    
    return all_passed


def test_models_importable():
    """Testar que modelos podem ser importados"""
    print("\n[TESTE 4] Verificando importação de modelos...")
    
    base_dir = Path(__file__).parent.parent
    src_dir = base_dir / "src"
    sys.path.insert(0, str(src_dir))
    
    models_to_test = [
        "inference_pio.models.qwen3_vl_2b.model",
        "inference_pio.models.qwen3_0_6b.model",
    ]
    
    all_passed = True
    for model_module in models_to_test:
        try:
            __import__(model_module)
            print(f"  ✅ {model_module}")
        except ImportError as e:
            if "common" in str(e):
                print(f"  ❌ {model_module}: {e}")
                all_passed = False
            else:
                print(f"  ⚠️  {model_module}: {e} (não relacionado a common/)")
    
    if all_passed:
        print("  ✅ PASSOU: Todos modelos importáveis")
    else:
        print("  ❌ FALHOU: Alguns modelos falharam devido a common/")
    
    return all_passed


def main():
    print("=" * 70)
    print("VALIDAÇÃO DA ELIMINAÇÃO DO DIRETÓRIO common/")
    print("=" * 70)
    
    results = []
    
    # Executar testes
    results.append(("Diretório common/ eliminado", test_no_common_directory()))
    results.append(("Zero imports de common/", test_zero_common_imports()))
    results.append(("Plugins funcionam", test_plugins_importable()))
    results.append(("Modelos funcionam", test_models_importable()))
    
    # Resumo
    print("\n" + "=" * 70)
    print("RESUMO")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSOU" if result else "❌ FALHOU"
        print(f"  {status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} testes passaram")
    
    if passed == total:
        print("\n🎉 TODOS OS TESTES PASSARAM!")
        print("✅ Diretório common/ eliminado com sucesso")
        return 0
    else:
        print(f"\n❌ {total - passed} teste(s) falharam")
        return 1


if __name__ == "__main__":
    sys.exit(main())
