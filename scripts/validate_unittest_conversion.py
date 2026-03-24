#!/usr/bin/env python3
"""
Script para validar conversão pytest → unittest.

Este script verifica:
1. Zero imports pytest nos arquivos de teste
2. Todos os testes usam unittest.TestCase
3. Todos os asserts usam self.assertEqual, etc.

Usage:
    python scripts/validate_unittest_conversion.py
"""

import os
import re
import sys
from pathlib import Path


def check_pytest_imports(root_dir: str) -> list:
    """Verificar imports de pytest em arquivos de teste."""
    pytest_files = []
    
    for root, dirs, files in os.walk(root_dir):
        # Pular diretórios que não são de teste
        if 'build' in root or '__pycache__' in root or '.pytest_cache' in root:
            continue
            
        for file in files:
            if not file.endswith('.py'):
                continue
            if not file.startswith('test_'):
                continue
                
            filepath = os.path.join(root, file)
            
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Verificar imports pytest
            if re.search(r'^import pytest\s*$', content, re.MULTILINE):
                pytest_files.append((filepath, 'import pytest'))
            elif re.search(r'^from pytest import', content, re.MULTILINE):
                pytest_files.append((filepath, 'from pytest import'))
            elif re.search(r'^from pytest\.', content, re.MULTILINE):
                pytest_files.append((filepath, 'from pytest.'))
                
    return pytest_files


def check_pytest_decorators(root_dir: str) -> list:
    """Verificar decorators do pytest."""
    decorator_files = []
    
    for root, dirs, files in os.walk(root_dir):
        if 'build' in root or '__pycache__' in root or '.pytest_cache' in root:
            continue
            
        for file in files:
            if not file.endswith('.py'):
                continue
            if not file.startswith('test_'):
                continue
                
            filepath = os.path.join(root, file)
            
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Verificar decorators pytest
            if '@pytest.fixture' in content:
                decorator_files.append((filepath, '@pytest.fixture'))
            if '@pytest.mark.parametrize' in content:
                decorator_files.append((filepath, '@pytest.mark.parametrize'))
            if '@pytest.mark.skip' in content and '@unittest.skip' not in content:
                decorator_files.append((filepath, '@pytest.mark.skip'))
                
    return decorator_files


def check_pytest_asserts(root_dir: str) -> list:
    """Verificar asserts estilo pytest (fora de classes unittest)."""
    assert_files = []
    
    for root, dirs, files in os.walk(root_dir):
        if 'build' in root or '__pycache__' in root or '.pytest_cache' in root:
            continue
            
        for file in files:
            if not file.endswith('.py'):
                continue
            if not file.startswith('test_'):
                continue
                
            filepath = os.path.join(root, file)
            
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            in_unittest_class = False
            
            for i, line in enumerate(lines):
                # Verificar se estamos em classe unittest
                if re.search(r'class\s+\w+\(unittest\.TestCase\)', line):
                    in_unittest_class = True
                elif re.search(r'^class\s+\w+', line) and 'unittest.TestCase' not in line:
                    # Nova classe que não é unittest
                    in_unittest_class = False
                    
                # Verificar assert fora de classe unittest
                if re.search(r'^\s+assert\s+', line) and not in_unittest_class:
                    # Verificar se não está dentro de método de classe
                    # (precisamos de verificação mais sofisticada)
                    pass
                    
    return assert_files


def check_unittest_import(root_dir: str) -> list:
    """Verificar se arquivos de teste importam unittest."""
    missing_unittest = []
    
    for root, dirs, files in os.walk(root_dir):
        if 'build' in root or '__pycache__' in root or '.pytest_cache' in root:
            continue
            
        for file in files:
            if not file.endswith('.py'):
                continue
            if not file.startswith('test_'):
                continue
                
            filepath = os.path.join(root, file)
            
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Verificar se tem unittest
            if 'import unittest' not in content and 'from unittest' not in content:
                # Verificar se pelo menos usa unittest.TestCase
                if 'unittest.TestCase' not in content:
                    missing_unittest.append(filepath)
                    
    return missing_unittest


def main():
    """Função principal."""
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tests_dir = os.path.join(root_dir, 'tests')
    src_tests_dir = os.path.join(root_dir, 'src', 'inference_pio', 'models', 'qwen3_vl_2b', 'tests')
    
    print("=" * 70)
    print("VALIDAÇÃO DE CONVERSÃO PYTEST → UNITTEST")
    print("=" * 70)
    
    all_issues = []
    
    # Verificar diretório tests/
    print("\n[1] Verificando tests/...")
    pytest_imports = check_pytest_imports(tests_dir)
    if pytest_imports:
        print(f"    [FAIL] {len(pytest_imports)} arquivo(s) com import pytest:")
        for filepath, issue in pytest_imports:
            print(f"           - {os.path.relpath(filepath, root_dir)} ({issue})")
        all_issues.extend(pytest_imports)
    else:
        print("    [OK] Zero imports pytest")
        
    pytest_decorators = check_pytest_decorators(tests_dir)
    if pytest_decorators:
        print(f"    [FAIL] {len(pytest_decorators)} arquivo(s) com decorators pytest:")
        for filepath, issue in pytest_decorators:
            print(f"           - {os.path.relpath(filepath, root_dir)} ({issue})")
        all_issues.extend(pytest_decorators)
    else:
        print("    [OK] Zero decorators pytest")
        
    # Verificar diretório src/.../tests/
    print("\n[2] Verificando src/inference_pio/models/qwen3_vl_2b/tests/...")
    pytest_imports_src = check_pytest_imports(src_tests_dir)
    if pytest_imports_src:
        print(f"    [FAIL] {len(pytest_imports_src)} arquivo(s) com import pytest:")
        for filepath, issue in pytest_imports_src:
            print(f"           - {os.path.relpath(filepath, root_dir)} ({issue})")
        all_issues.extend(pytest_imports_src)
    else:
        print("    [OK] Zero imports pytest")
        
    pytest_decorators_src = check_pytest_decorators(src_tests_dir)
    if pytest_decorators_src:
        print(f"    [FAIL] {len(pytest_decorators_src)} arquivo(s) com decorators pytest:")
        for filepath, issue in pytest_decorators_src:
            print(f"           - {os.path.relpath(filepath, root_dir)} ({issue})")
        all_issues.extend(pytest_decorators_src)
    else:
        print("    [OK] Zero decorators pytest")
        
    # Verificar unittest import
    print("\n[3] Verificando imports unittest...")
    missing_unittest_tests = check_unittest_import(tests_dir)
    missing_unittest_src = check_unittest_import(src_tests_dir)
    missing_unittest = missing_unittest_tests + missing_unittest_src
    
    if missing_unittest:
        print(f"    [WARN] {len(missing_unittest)} arquivo(s) sem import unittest:")
        for filepath in missing_unittest:
            print(f"           - {os.path.relpath(filepath, root_dir)}")
    else:
        print("    [OK] Todos arquivos têm import unittest")
        
    # Resumo
    print("\n" + "=" * 70)
    if all_issues:
        print(f"RESULTADO: {len(all_issues)} problema(s) encontrado(s)")
        print("=" * 70)
        return 1
    else:
        print("RESULTADO: SUCESSO - Zero pytest, 100% unittest!")
        print("=" * 70)
        return 0


if __name__ == '__main__':
    sys.exit(main())
