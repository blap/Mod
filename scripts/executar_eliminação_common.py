#!/usr/bin/env python3
"""
Script de Execução para Eliminação do Diretório common/

Este script executa todos os passos necessários:
1. Migrar componentes úteis
2. Atualizar imports
3. Eliminar diretório
4. Validar
"""

import os
import shutil
import sys
from pathlib import Path


def main():
    base_dir = Path(r"C:\Users\Admin\Documents\GitHub\Mod")
    src_dir = base_dir / "src" / "inference_pio"
    common_dir = src_dir / "common"
    
    print("=" * 70)
    print("ELIMINAÇÃO DO DIRETÓRIO common/")
    print("=" * 70)
    
    # Passo 1: Copiar prompt_utils.py para qwen3_0_6b/utils/
    print("\n[PASSO 1] Migrando prompt_utils.py...")
    
    common_prompt_utils = common_dir / "processing" / "prompt_utils.py"
    qwen3_0_6b_utils = src_dir / "models" / "qwen3_0_6b" / "utils"
    destino_prompt_utils = qwen3_0_6b_utils / "prompt_utils.py"
    
    if common_prompt_utils.exists():
        # Ler conteúdo
        with open(common_prompt_utils, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Escrever no novo local
        qwen3_0_6b_utils.mkdir(parents=True, exist_ok=True)
        with open(destino_prompt_utils, "w", encoding="utf-8") as f:
            f.write(content)
        
        print(f"  ✅ Copiado: {common_prompt_utils} -> {destino_prompt_utils}")
    else:
        print(f"  ⚠️  Arquivo não existe: {common_prompt_utils}")
    
    # Passo 2: Atualizar import em benchmark_inference.py
    print("\n[PASSO 2] Atualizando imports em benchmark_inference.py...")
    
    benchmark_file = src_dir / "models" / "qwen3_0_6b" / "benchmarks" / "benchmark_inference.py"
    
    if benchmark_file.exists():
        with open(benchmark_file, "r", encoding="utf-8") as f:
            content = f.read()
        
        original_content = content
        
        # Substituir import
        old_import = "from src.inference_pio.common.processing.prompt_utils import"
        new_import = "from ..utils.prompt_utils import"
        
        content = content.replace(old_import, new_import)
        
        if content != original_content:
            with open(benchmark_file, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"  ✅ Import atualizado em {benchmark_file.name}")
        else:
            print(f"  ⚠️  Import não encontrado em {benchmark_file.name}")
    else:
        print(f"  ⚠️  Arquivo não existe: {benchmark_file}")
    
    # Passo 3: Verificar se há outros imports de common/ fora do common/
    print("\n[PASSO 3] Verificando imports restantes de common/...")
    
    imports_restantes = []
    for py_file in src_dir.rglob("*.py"):
        if "__pycache__" in str(py_file):
            continue
        if "common" in str(py_file) and str(py_file).startswith(str(common_dir)):
            continue  # Ignorar arquivos dentro do próprio common/
        
        try:
            with open(py_file, "r", encoding="utf-8") as f:
                content = f.read()
            
            if "from inference_pio.common" in content or "from ...common" in content:
                for i, line in enumerate(content.split("\n"), 1):
                    if "from inference_pio.common" in line or "from ...common" in line:
                        if "plugins.common" not in line:  # Ignorar plugins.common (é diferente)
                            imports_restantes.append((str(py_file), i, line.strip()))
        except Exception:
            pass
    
    if imports_restantes:
        print(f"  ❌ {len(imports_restantes)} imports restantes encontrados:\n")
        for fp, ln, code in imports_restantes[:10]:
            print(f"    {fp}:{ln}: {code}")
        if len(imports_restantes) > 10:
            print(f"    ... e mais {len(imports_restantes) - 10} imports")
        print("\n  Não é seguro eliminar o diretório common/")
        return 1
    
    print("  ✅ Zero imports de common/ fora do diretório common/")
    
    # Passo 4: Eliminar diretório common/
    print("\n[PASSO 4] Eliminando diretório common/...")
    
    if not common_dir.exists():
        print("  ⚠️  Diretório common/ já não existe")
    else:
        try:
            shutil.rmtree(common_dir)
            print(f"  ✅ Diretório {common_dir} eliminado")
        except Exception as e:
            print(f"  ❌ Erro ao eliminar: {e}")
            return 1
    
    # Passo 5: Validar eliminação
    print("\n[PASSO 5] Validando eliminação...")
    
    if common_dir.exists():
        print("  ❌ Diretório common/ ainda existe")
        return 1
    
    print("  ✅ Diretório common/ não existe mais")
    
    # Passo 6: Executar validação
    print("\n[PASSO 6] Executando testes de validação...")
    
    validation_script = base_dir / "scripts" / "validate_common_elimination.py"
    if validation_script.exists():
        print(f"  Executando: python {validation_script}")
        os.system(f'python "{validation_script}"')
    else:
        print("  ⚠️  Script de validação não encontrado")
    
    print("\n" + "=" * 70)
    print("✅ ELIMINAÇÃO CONCLUÍDA!")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
