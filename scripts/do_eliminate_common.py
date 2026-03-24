#!/usr/bin/env python3
"""
Eliminar diretório common/ e validar
"""

import shutil
import sys
from pathlib import Path


def main():
    base = Path(r"C:\Users\Admin\Documents\GitHub\Mod")
    common_dir = base / "src" / "inference_pio" / "common"
    
    print("=" * 70)
    print("ELIMINAÇÃO DO DIRETÓRIO common/")
    print("=" * 70)
    
    # Verificar existência
    print(f"\n📁 Diretório: {common_dir}")
    print(f"   Existe: {common_dir.exists()}")
    
    if not common_dir.exists():
        print("\n⚠️  Diretório já foi eliminado anteriormente")
        return 0
    
    # Contar arquivos
    all_files = list(common_dir.rglob("*"))
    py_files = [f for f in all_files if f.suffix == ".py"]
    print(f"   Total arquivos: {len(all_files)}")
    print(f"   Arquivos Python: {len(py_files)}")
    
    # Verificar dependências externas
    print("\n🔍 Verificando dependências externas...")
    src_dir = base / "src" / "inference_pio"
    
    violations = []
    for root, dirs, files in (src_dir).rglob("*.py"):
        pass
    
    for py_file in src_dir.rglob("*.py"):
        # Ignorar __pycache__ e próprio common
        if "__pycache__" in str(py_file):
            continue
        if "common" in str(py_file):
            continue
        
        try:
            with open(py_file, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Verificar imports
            if "from inference_pio.common" in content:
                for i, line in enumerate(content.split("\n"), 1):
                    if "from inference_pio.common" in line:
                        violations.append((str(py_file), i, line.strip()))
        except Exception:
            pass
    
    if violations:
        print(f"\n❌ ERRO: {len(violations)} dependências externas encontradas:")
        for fp, ln, code in violations[:5]:
            print(f"   {fp}:{ln}: {code}")
        return 1
    
    print("   ✅ Zero dependências externas")
    
    # Eliminar
    print("\n🗑️  Eliminando diretório...")
    try:
        shutil.rmtree(common_dir)
        print("   ✅ Diretório eliminado")
    except Exception as e:
        print(f"   ❌ ERRO: {e}")
        return 1
    
    # Verificação final
    print("\n" + "=" * 70)
    if not common_dir.exists():
        print("✅ DIRETÓRIO common/ ELIMINADO COM SUCESSO!")
        print("=" * 70)
        return 0
    else:
        print("❌ ERRO: Diretório ainda existe")
        print("=" * 70)
        return 1


if __name__ == "__main__":
    sys.exit(main())
