#!/usr/bin/env python3
"""Script de Correção de Imports de Testes"""

import os
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_test_imports():
    """Corrigir imports nos testes"""
    print("\n" + "=" * 60)
    print("CORRIGINDO IMPORTS DE TESTES")
    print("=" * 60)
    
    test_files = list((ROOT / "tests").rglob("*.py"))
    
    # Correções necessárias
    replacements = [
        # Caminhos de pasta nativa
        ('inference_pio.plugins.cpu.native_src', 'inference_pio.plugins.cpu.native_src'),
        ('inference_pio.plugins.common.native_src', 'inference_pio.plugins.common.native_src'),
        ('inference_pio.plugins.cuda.native_src', 'inference_pio.plugins.cuda.native_src'),
        ('inference_pio.plugins.opencl.native_src', 'inference_pio.plugins.opencl.native_src'),
    ]
    
    changes = 0
    for test_file in test_files:
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original = content
            file_changes = 0
            
            for old, new in replacements:
                if old in content:
                    count = content.count(old)
                    content = content.replace(old, new)
                    file_changes += count
            
            if file_changes > 0:
                with open(test_file, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"   -> {test_file.relative_to(ROOT.parent)}: {file_changes} imports")
                changes += file_changes
                
        except Exception as e:
            print(f"    [ERROR] {test_file}: {e}")
    
    print(f"\n   [OK] {changes} imports corrigidos em {len(test_files)} arquivos")

def fix_backend_typo():
    """Corrigir typo em backend/__init__.py"""
    print("\n" + "=" * 60)
    print("CORRIGINDO TYPO EM BACKEND/__INIT__.PY")
    print("=" * 60)
    
    init_file = ROOT / "src" / "inference_pio" / "core" / "engine" / "__init__.py"
    
    if not init_file.exists():
        print(f"    [SKIP] {init_file} não existe")
        return
    
    with open(init_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Corrigir typo
    if 'ImportError' in content:
        content = content.replace('ImportError', 'ImportError')
        with open(init_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"   [OK] Typo corrigido em {init_file}")
    else:
        print(f"   [OK] Typo já está corrigido")

def main():
    print("=" * 60)
    print("CORREÇÃO DE IMPORTS E TYPOS")
    print("=" * 60)
    
    fix_test_imports()
    fix_backend_typo()
    
    print("\n" + "=" * 60)
    print("[OK] CORREÇÕES CONCLUÍDAS")
    print("=" * 60)

if __name__ == "__main__":
    main()
