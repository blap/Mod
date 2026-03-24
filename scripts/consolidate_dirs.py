#!/usr/bin/env python3
"""Script de Consolidacao de Pastas - Fase 1"""

import os
import shutil
from pathlib import Path

# ROOT deve ser o diretorio pai de scripts/
ROOT = Path(__file__).parent.parent

def consolidate_dirs():
    """Consolidar pastas duplicadas"""
    
    # Mapeamento de pastas para consolidar
    consolidations = [
        (ROOT / "src" / "common", ROOT / "src" / "inference_pio" / "common"),
        (ROOT / "src" / "plugins", ROOT / "src" / "inference_pio" / "plugins"),
    ]
    
    for src_dir, dst_dir in consolidations:
        if not src_dir.exists():
            print(f"    [WARN] {src_dir} nao existe, pulando...")
            continue
            
        if not dst_dir.exists():
            print(f"    [ERROR] {dst_dir} nao existe, createsndo...")
            dst_dir.mkdir(parents=True)
        
        print(f"\n[INFO] Consolidando {src_dir} -> {dst_dir}")
        
        # Mover subpastas unicas
        for item in src_dir.iterdir():
            if item.is_dir():
                dst_item = dst_dir / item.name
                if dst_item.exists():
                    print(f"    [WARN] {item.name} ja existe em {dst_dir}, checksndo...")
                    # Checksr se ha arquivos unicos
                    for subitem in item.iterdir():
                        if not (dst_item / subitem.name).exists():
                            print(f"       -> Movendo {subitem.name} (unico)")
                            shutil.move(str(subitem), str(dst_item))
                    # Removesr pasta origem se vazia
                    if not any(item.iterdir()):
                        item.rmdir()
                        print(f"       -> {item.name} removida (vazia)")
                else:
                    print(f"   -> Movendo {item.name}/")
                    shutil.move(str(item), str(dst_dir))
        
        # Removesr pasta origem se vazia
        if src_dir.exists() and not any(src_dir.iterdir()):
            src_dir.rmdir()
            print(f"   [OK] {src_dir} removida")

def move_binaries():
    """Mover binarios para build/"""
    
    print("\n[INFO] Movendo binarios para build/")
    
    # Createsr pastas de build
    build_bin = ROOT / "build" / "bin"
    build_lib = ROOT / "build" / "lib"
    build_obj = ROOT / "build" / "obj"
    
    build_bin.mkdir(parents=True, exist_ok=True)
    build_lib.mkdir(parents=True, exist_ok=True)
    build_obj.mkdir(parents=True, exist_ok=True)
    
    # Padroes de busca
    patterns = {
        "*.dll": build_bin,
        "*.lib": build_lib,
        "*.exp": build_lib,
        "*.obj": build_obj,
    }
    
    # Buscar em plugins
    plugins_dir = ROOT / "src" / "inference_pio" / "plugins"
    
    for pattern, dst_dir in patterns.items():
        for file in plugins_dir.rglob(pattern):
            print(f"   -> Movendo {file.name} para {dst_dir}")
            shutil.move(str(file), str(dst_dir / file.name))

def main():
    print("=" * 60)
    print("CONSOLIDACAO DE PASTAS - FASE 1")
    print("=" * 60)
    
    consolidate_dirs()
    move_binaries()
    
    print("\n" + "=" * 60)
    print("[OK] CONSOLIDACAO CONCLUIDA")
    print("=" * 60)

if __name__ == "__main__":
    main()
