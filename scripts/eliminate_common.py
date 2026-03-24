#!/usr/bin/env python3
"""
Script para eliminar o diretório common/ após validação de zero dependências externas.

Este script:
1. Verifica que não há dependências externas de inference_pio.common
2. Elimina o diretório common/ recursivamente
3. Reporta o resultado
"""

import os
import shutil
import sys
from pathlib import Path


def check_external_dependencies(src_dir: Path) -> list:
    """Verificar se há imports externos de inference_pio.common"""
    violations = []
    
    for root, dirs, files in os.walk(src_dir):
        # Ignorar __pycache__ e o próprio diretório common
        if "__pycache__" in root:
            continue
        
        relative_path = Path(root).relative_to(src_dir)
        if str(relative_path).startswith("common") or str(relative_path).startswith("inference_pio\\common"):
            continue
        
        for file in files:
            if not file.endswith(".py"):
                continue
            
            file_path = Path(root) / file
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Verificar imports
                if "from inference_pio.common" in content or "from ...common" in content:
                    # Filtrar imports que são do próprio common
                    lines = content.split("\n")
                    for i, line in enumerate(lines, 1):
                        if ("from inference_pio.common" in line or "from ...common" in line) and \
                           "import" in line:
                            # Verificar se não é um arquivo dentro de common
                            if "common" not in str(file_path):
                                violations.append((str(file_path), i, line.strip()))
            except Exception as e:
                print(f"Erro ao processar {file_path}: {e}")
    
    return violations


def main():
    base_dir = Path(__file__).parent.parent
    src_dir = base_dir / "src" / "inference_pio"
    common_dir = src_dir / "common"
    
    print("=" * 70)
    print("ELIMINAÇÃO DO DIRETÓRIO common/")
    print("=" * 70)
    
    # Passo 1: Verificar dependências externas
    print("\n[1/3] Verificando dependências externas...")
    violations = check_external_dependencies(src_dir)
    
    if violations:
        print("❌ ERRO: Dependências externas encontradas:")
        for file_path, line_no, line in violations:
            print(f"  {file_path}:{line_no}: {line}")
        print("\nNão é seguro eliminar o diretório common/")
        return 1
    
    print("✅ Zero dependências externas encontradas")
    
    # Passo 2: Verificar se diretório existe
    print("\n[2/3] Verificando diretório common/...")
    if not common_dir.exists():
        print("⚠️  Diretório common/ não existe (já foi eliminado?)")
        return 0
    
    file_count = sum(1 for _ in common_dir.rglob("*.py"))
    print(f"📁 Diretório common/ contém {file_count} arquivos Python")
    
    # Passo 3: Eliminar diretório
    print("\n[3/3] Eliminando diretório common/...")
    try:
        shutil.rmtree(common_dir)
        print("✅ Diretório common/ eliminado com sucesso")
    except Exception as e:
        print(f"❌ ERRO ao eliminar diretório: {e}")
        return 1
    
    # Verificação final
    print("\n" + "=" * 70)
    print("VALIDAÇÃO FINAL")
    print("=" * 70)
    
    if not common_dir.exists():
        print("✅ Diretório common/ não existe mais")
        print("\n🎉 ELIMINAÇÃO CONCLUÍDA COM SUCESSO!")
        return 0
    else:
        print("❌ ERRO: Diretório common/ ainda existe")
        return 1


if __name__ == "__main__":
    sys.exit(main())
