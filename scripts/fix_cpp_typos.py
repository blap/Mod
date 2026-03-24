#!/usr/bin/env python3
"""Corrigir typos C++ restantes"""

import os
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_cpp_typos():
    """Corrigir typos em arquivos C++"""
    print("=" * 60)
    print("CORRIGINDO TYPOS C++")
    print("=" * 60)
    
    typos = {
        'system_errorr': 'system_error',
        'GetLastErrorr': 'GetLastError',
        'errorrs.h': 'errors.h',
        'cpu_errorr.h': 'cpu_error.h',
    }
    
    cpp_files = list((ROOT / "src").rglob("*.cpp")) + list((ROOT / "src").rglob("*.h"))
    
    total_changes = 0
    for file_path in cpp_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original = content
            file_changes = 0
            
            for typo, fix in typos.items():
                if typo in content:
                    count = content.count(typo)
                    content = content.replace(typo, fix)
                    file_changes += count
            
            if file_changes > 0:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"   -> {file_path.relative_to(ROOT)}: {file_changes} typos")
                total_changes += file_changes
                
        except Exception as e:
            pass
    
    print(f"\n   [OK] {total_changes} typos corrigidos em {len(cpp_files)} arquivos")

if __name__ == "__main__":
    fix_cpp_typos()
