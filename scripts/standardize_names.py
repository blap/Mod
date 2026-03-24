#!/usr/bin/env python3
"""Script de Padronização - Fases 2 e 3"""

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent

def phase2_rename_native_dirs():
    """Fase 2: Padronizar nomes de pastas nativas"""
    print("\n" + "=" * 60)
    print("FASE 2.1: Padronizando pastas nativas")
    print("=" * 60)
    
    # Mapeamento de renomeação
    renames = [
        (ROOT / "src" / "inference_pio" / "plugins" / "common" / "native_src",
         ROOT / "src" / "inference_pio" / "plugins" / "common" / "native_src"),
        (ROOT / "src" / "inference_pio" / "plugins" / "common" / "native_src",
         ROOT / "src" / "inference_pio" / "plugins" / "common" / "native_src"),
        (ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src",
         ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src"),
        (ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src",
         ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src"),
        (ROOT / "src" / "inference_pio" / "plugins" / "cuda" / "native_src",
         ROOT / "src" / "inference_pio" / "plugins" / "cuda" / "native_src"),
        (ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "native_src",
         ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "native_src"),
    ]
    
    for src, dst in renames:
        if src.exists() and not dst.exists():
            print(f"   -> Renomeando {src.name} -> {dst.name}")
            shutil.move(str(src), str(dst))
        elif src.exists() and dst.exists():
            print(f"    [WARN] {dst.name} já existe, mesclando conteúdo...")
            # Mover arquivos individuais
            for item in src.iterdir():
                if not (dst / item.name).exists():
                    shutil.move(str(item), str(dst / item.name))
            # Removesr origem se vazia
            if not any(src.iterdir()):
                src.rmdir()
                print(f"       -> {src.name} removida (vazia)")
        else:
            print(f"    [SKIP] {src.name} não existe")

def phase2_removes_temp_suffixes():
    """Fase 2: Removesr sufixos temporários"""
    print("\n" + "=" * 60)
    print("FASE 2.2: Removesndo sufixos temporários")
    print("=" * 60)
    
    # Arquivos para renomear
    renames = [
        (ROOT / "src" / "inference_pio" / "plugins" / "common" / "cuda_async_prefetch_fixed.py",
         ROOT / "src" / "inference_pio" / "plugins" / "common" / "cuda_async_prefetch.py"),
        (ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src" / "flash_attention_unified.cpp",
         ROOT / "src" / "inference_pio" / "plugins" / "cpu" / "native_src" / "flash_attention.cpp"),
        (ROOT / "src" / "inference_pio" / "plugins" / "common" / "activations_unified.cpp",
         ROOT / "src" / "inference_pio" / "plugins" / "common" / "activations.cpp"),
    ]
    
    for src, dst in renames:
        if src.exists():
            # Backup se destino já existe
            if dst.exists():
                backup = dst.with_suffix(dst.suffix + ".bak")
                print(f"    [BACKUP] {dst.name} -> {backup.name}")
                shutil.move(str(dst), str(backup))
            
            print(f"   -> Renomeando {src.name} -> {dst.name}")
            shutil.move(str(src), str(dst))
        else:
            print(f"    [SKIP] {src.name} não existe")

def phase2_move_tests():
    """Fase 2: Mover testes para pasta tests/"""
    print("\n" + "=" * 60)
    print("FASE 2.3: Movendo testes para tests/")
    print("=" * 60)
    
    # Createsr estrutura tests/
    tests_plugins = ROOT / "tests" / "plugins"
    tests_plugins.mkdir(parents=True, exist_ok=True)
    
    # Mover testes de plugins
    plugins_dir = ROOT / "src" / "inference_pio" / "plugins"
    for test_file in plugins_dir.rglob("test_*.py"):
        # Determinar subpasta (cpu, cuda, opencl, common)
        rel_path = test_file.relative_to(plugins_dir)
        parts = rel_path.parts
        
        if len(parts) > 1:
            # Extrair categoria (cpu, cuda, opencl, common)
            category = parts[0]
            dst_dir = tests_plugins / category
            dst_dir.mkdir(parents=True, exist_ok=True)
            
            dst = dst_dir / test_file.name
            print(f"   -> Movendo {test_file.name} -> tests/plugins/{category}/")
            shutil.move(str(test_file), str(dst))
    
    # Mover testes de models
    models_dir = ROOT / "src" / "inference_pio" / "models"
    tests_models = ROOT / "tests" / "models"
    tests_models.mkdir(parents=True, exist_ok=True)
    
    for test_file in models_dir.rglob("test_*.py"):
        rel_path = test_file.relative_to(models_dir)
        if len(rel_path.parts) > 1:
            model_name = rel_path.parts[0]
            dst_dir = tests_models / model_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            
            dst = dst_dir / test_file.name
            print(f"   -> Movendo {test_file.name} -> tests/models/{model_name}/")
            shutil.move(str(test_file), str(dst))
    
    # Mover testes do core
    core_dir = ROOT / "src" / "inference_pio" / "core"
    tests_core = ROOT / "tests" / "core"
    tests_core.mkdir(parents=True, exist_ok=True)
    
    for test_file in core_dir.glob("test_*.py"):
        print(f"   -> Movendo {test_file.name} -> tests/core/")
        shutil.move(str(test_file), str(tests_core / test_file.name))

def phase3_rename_long_files():
    """Fase 3: Renomear arquivos longos"""
    print("\n" + "=" * 60)
    print("FASE 3.1: Renomeando arquivos longos")
    print("=" * 60)
    
    renames = [
        (ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpp_tensor_ops_c_wrapper.py",
         ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpp_tensor_c_wrapper.py"),
        (ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpp_fused_ops_wrapper.py",
         ROOT / "src" / "inference_pio" / "plugins" / "common" / "cpp_fused_wrapper.py"),
    ]
    
    for src, dst in renames:
        if src.exists() and not dst.exists():
            print(f"   -> Renomeando {src.name} -> {dst.name}")
            shutil.move(str(src), str(dst))
        else:
            print(f"    [SKIP] {src.name}")

def phase3_removes_promotional_prefixes():
    """Fase 3: Removesr prefixos promocionais"""
    print("\n" + "=" * 60)
    print("FASE 3.2: Removesndo prefixos promocionais")
    print("=" * 60)
    
    renames = [
        (ROOT / "src" / "inference_pio" / "core" / "model_loader" / "ultra_fast_loader.py",
         ROOT / "src" / "inference_pio" / "core" / "model_loader" / "fast_weight_loader.py"),
        (ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "opencl_ultra.py",
         ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "opencl_backend.py"),
        (ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "opencl_advanced.py",
         ROOT / "src" / "inference_pio" / "plugins" / "opencl" / "opencl_kernels.py"),
    ]
    
    for src, dst in renames:
        if src.exists() and not dst.exists():
            print(f"   -> Renomeando {src.name} -> {dst.name}")
            shutil.move(str(src), str(dst))
        else:
            print(f"    [SKIP] {src.name}")

def main():
    print("=" * 60)
    print("PADRONIZAÇÃO DE NOMES - FASES 2 e 3")
    print("=" * 60)
    
    # Fase 2
    phase2_rename_native_dirs()
    phase2_removes_temp_suffixes()
    phase2_move_tests()
    
    # Fase 3
    phase3_rename_long_files()
    phase3_removes_promotional_prefixes()
    
    print("\n" + "=" * 60)
    print("[OK] PADRONIZAÇÃO CONCLUÍDA")
    print("=" * 60)

if __name__ == "__main__":
    main()
