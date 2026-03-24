#!/usr/bin/env python3
"""Script de Correções Finais de Typos e Imports"""

import os
from pathlib import Path

ROOT = Path(__file__).parent.parent

def fix_all_typos():
    """Corrigir todos os typos restantes"""
    print("\n" + "=" * 60)
    print("CORRIGINDO TYPOS RESTANTES")
    print("=" * 60)
    
    # Typos para corrigir
    typos = {
        'ImportError': 'ImportError',
        'native_src': 'native_src',
        'native_src': 'native_src',
    }
    
    # Arquivos para verificar
    files_to_check = (
        list((ROOT / "src").rglob("*.py")) +
        list((ROOT / "tests").rglob("*.py")) +
        list((ROOT / "scripts").rglob("*.py"))
    )
    
    total_changes = 0
    
    for file_path in files_to_check:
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
    
    print(f"\n   [OK] {total_changes} typos corrigidos")

def fix_test_exits():
    """Remover sys.exit() dos testes"""
    print("\n" + "=" * 60)
    print("REMOVENDO sys.exit() DOS TESTES")
    print("=" * 60)
    
    test_files = list((ROOT / "tests").rglob("test_*.py"))
    
    changes = 0
    for test_file in test_files:
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Remover sys.exit no final do arquivo
            if 'sys.exit(' in content:
                # Substituir por return ou comentar
                lines = content.split('\n')
                new_lines = []
                for line in lines:
                    if line.strip().startswith('sys.exit('):
                        # Comentar sys.exit
                        new_lines.append(f'# {line}  # Comentado para pytest')
                    else:
                        new_lines.append(line)
                
                new_content = '\n'.join(new_lines)
                
                if new_content != content:
                    with open(test_file, 'w', encoding='utf-8') as f:
                        f.write(new_content)
                    print(f"   -> {test_file.relative_to(ROOT)}: sys.exit() removido")
                    changes += 1
                    
        except Exception as e:
            pass
    
    print(f"\n   [OK] {changes} arquivos de teste corrigidos")

def fix_opencl_cl_structs():
    """Corrigir exports em cl_structs.py"""
    print("\n" + "=" * 60)
    print("CORRIGINDO CL_STRUCTS.PY")
    print("=" * 60)
    
    cl_structs_file = ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "cl_structs.py"
    
    if not cl_structs_file.exists():
        print(f"    [SKIP] {cl_structs_file.name} não existe")
        return
    
    with open(cl_structs_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Adicionar exports se não existir
    if '__all__' not in content:
        # Encontrar todas as classes
        import re
        classes = re.findall(r'class (Cl\w+)', content)
        
        if classes:
            exports = "', '".join(classes)
            export_line = f"\n__all__ = ['{exports}']\n"
            content += export_line
            print(f"   -> Adicionado __all__ com {len(classes)} classes")
    
    with open(cl_structs_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"   [OK] cl_structs.py atualizado")

def main():
    print("=" * 60)
    print("CORREÇÕES FINAIS DE TYPOS E IMPORTS")
    print("=" * 60)
    
    # 1. Corrigir typos
    fix_all_typos()
    
    # 2. Remover sys.exit dos testes
    fix_test_exits()
    
    # 3. Corrigir cl_structs
    fix_opencl_cl_structs()
    
    print("\n" + "=" * 60)
    print("[OK] CORREÇÕES FINAIS CONCLUÍDAS")
    print("=" * 60)

if __name__ == "__main__":
    main()
