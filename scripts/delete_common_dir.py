#!/usr/bin/env python3
"""
Script direto para eliminar diretório common/
"""

import os
import shutil
import sys
from pathlib import Path


def main():
    # Caminho base
    base_dir = Path(r"C:\Users\Admin\Documents\GitHub\Mod")
    src_dir = base_dir / "src" / "inference_pio"
    common_dir = src_dir / "common"
    
    print("=" * 70)
    print("ELIMINAÇÃO DO DIRETÓRIO common/")
    print("=" * 70)
    
    # Verificar se diretório existe
    print(f"\nDiretório alvo: {common_dir}")
    
    if not common_dir.exists():
        print("❌ ERRO: Diretório common/ não existe")
        return 1
    
    # Contar arquivos
    file_count = sum(1 for _ in common_dir.rglob("*"))
    py_count = sum(1 for _ in common_dir.rglob("*.py"))
    print(f"📁 Diretório contém {file_count} arquivos ({py_count} Python)")
    
    # Verificar dependências externas
    print("\n[1/2] Verificando dependências externas...")
    
    violations = []
    for root, dirs, files in os.walk(src_dir):
        # Ignorar __pycache__ e o próprio common
        if "__pycache__" in root:
            continue
        
        rel_path = Path(root).relative_to(src_dir)
        if str(rel_path).startswith("common"):
            continue
        
        for file in files:
            if not file.endswith(".py"):
                continue
            
            file_path = Path(root) / file
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                if "from inference_pio.common" in content or "from ...common" in content:
                    lines = content.split("\n")
                    for i, line in enumerate(lines, 1):
                        if ("from inference_pio.common" in line or "from ...common" in line):
                            violations.append((str(file_path), i, line.strip()))
            except Exception as e:
                pass
    
    if violations:
        print("❌ ERRO: Dependências externas encontradas:")
        for fp, ln, code in violations[:10]:  # Mostrar primeiros 10
            print(f"  {fp}:{ln}: {code}")
        return 1
    
    print("✅ Zero dependências externas encontradas")
    
    # Eliminar diretório
    print("\n[2/2] Eliminando diretório...")
    try:
        shutil.rmtree(common_dir)
        print("✅ Diretório eliminado com sucesso")
    except Exception as e:
        print(f"❌ ERRO: {e}")
        return 1
    
    # Verificação final
    if not common_dir.exists():
        print("\n" + "=" * 70)
        print("✅ DIRETÓRIO common/ ELIMINADO COM SUCESSO!")
        print("=" * 70)
        return 0
    else:
        print("\n❌ ERRO: Diretório ainda existe")
        return 1


if __name__ == "__main__":
    sys.exit(main())
