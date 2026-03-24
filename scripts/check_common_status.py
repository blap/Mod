#!/usr/bin/env python3
"""
Verificação Rápida do Status da Eliminação common/

Executa verificações preliminares antes da eliminação.
"""

import ast
import sys
from pathlib import Path


def main():
    base = Path(r"C:\Users\Admin\Documents\GitHub\Mod")
    src = base / "src" / "inference_pio"
    common = src / "common"
    
    print("=" * 70)
    print("VERIFICAÇÃO DE STATUS - ELIMINAÇÃO common/")
    print("=" * 70)
    
    # 1. Verificar existência
    print("\n[1/5] Diretório common/")
    if common.exists():
        files = list(common.rglob("*.py"))
        print(f"  ⚠️  EXISTE - {len(files)} arquivos Python")
    else:
        print(f"  ✅ NÃO EXISTE - Já foi eliminado")
    
    # 2. Verificar plugin.py
    print("\n[2/5] plugin.py atualizado")
    plugin_file = src / "models" / "qwen3_vl_2b" / "plugin.py"
    if plugin_file.exists():
        content = plugin_file.read_text(encoding="utf-8")
        checks = {
            "IModelPlugin import": "from ...plugins.base.interface import IModelPlugin" in content,
            "load_custom_tokenizer": "from .utils.tokenizer import load_custom_tokenizer" in content,
            "BatchManager": "from .utils.batch_manager import BatchManager" in content,
        }
        for name, ok in checks.items():
            print(f"  {'✅' if ok else '❌'} {name}")
    else:
        print(f"  ❌ Arquivo não encontrado")
    
    # 3. Verificar utils/
    print("\n[3/5] Arquivos utilitários")
    utils_dir = src / "models" / "qwen3_vl_2b" / "utils"
    files_to_check = ["tokenizer.py", "batch_manager.py"]
    for fname in files_to_check:
        fpath = utils_dir / fname
        exists = fpath.exists()
        print(f"  {'✅' if exists else '❌'} {fname}")
    
    # 4. Verificar imports externos
    print("\n[4/5] Imports externos de common/")
    violations = []
    for py_file in src.rglob("*.py"):
        if "__pycache__" in str(py_file):
            continue
        rel = str(py_file.relative_to(src))
        if rel.startswith("common"):
            continue
        
        try:
            content = py_file.read_text(encoding="utf-8")
            if "from inference_pio.common" in content:
                for i, line in enumerate(content.split("\n"), 1):
                    if "from inference_pio.common" in line:
                        violations.append((rel, i, line.strip()))
        except:
            pass
    
    if violations:
        print(f"  ❌ {len(violations)} imports encontrados:")
        for fp, ln, code in violations[:5]:
            print(f"     {fp}:{ln}: {code}")
        if len(violations) > 5:
            print(f"     ... e mais {len(violations) - 5}")
    else:
        print(f"  ✅ ZERO imports externos")
    
    # 5. Resumo
    print("\n" + "=" * 70)
    print("RESUMO")
    print("=" * 70)
    
    ready = True
    
    if common.exists():
        print("  ⚠️  Diretório common/ ainda existe")
    else:
        print("  ✅ Diretório common/ já eliminado")
    
    if violations:
        print(f"  ❌ {len(violations)} imports externos bloqueiam eliminação")
        ready = False
    else:
        print("  ✅ Zero imports externos - SEGURO para eliminar")
    
    if ready and common.exists():
        print("\n  🟢 PRONTO PARA ELIMINAR")
        print("\n  Execute: python scripts/eliminate_common_final.py")
    elif not common.exists():
        print("\n  🟢 JÁ ELIMINADO")
        print("\n  Execute: python tests/test_common_elimination.py")
    else:
        print("\n  🔴 NÃO PRONTO - Corrija imports primeiro")
    
    print("\n" + "=" * 70)
    
    return 0 if (not common.exists() or (ready and common.exists())) else 1


if __name__ == "__main__":
    sys.exit(main())
