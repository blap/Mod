#!/usr/bin/env python3
"""
Script principal para eliminar diretório common/ e validar

Executa:
1. eliminate_common.py - Elimina o diretório
2. validate_common_elimination.py - Valida a eliminação
"""

import subprocess
import sys
from pathlib import Path


def run_script(script_name: str) -> bool:
    """Executar um script Python e retornar sucesso"""
    scripts_dir = Path(__file__).parent
    script_path = scripts_dir / script_name
    
    print(f"\n{'='*70}")
    print(f"EXECUTANDO: {script_name}")
    print(f"{'='*70}\n")
    
    result = subprocess.run([sys.executable, str(script_path)], cwd=scripts_dir.parent)
    return result.returncode == 0


def main():
    print("="*70)
    print("PIPELINE DE ELIMINAÇÃO DO DIRETÓRIO common/")
    print("="*70)
    
    # Passo 1: Eliminar
    if not run_script("eliminate_common.py"):
        print("\n❌ ERRO: Eliminação falhou")
        return 1
    
    # Passo 2: Validar
    if not run_script("validate_common_elimination.py"):
        print("\n❌ ERRO: Validação falhou")
        return 1
    
    print("\n" + "="*70)
    print("✅ PIPELINE CONCLUÍDO COM SUCESSO!")
    print("="*70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
