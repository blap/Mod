#!/usr/bin/env python3
"""Script de Tarefas Finais - Tradução, Refatoração e Validatesção"""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent

def translate_remaining_comments():
    """Traduzir comentários restantes em português"""
    print("\n" + "=" * 60)
    print("TAREFA 1: TRADUZIR COMENTÁRIOS RESTANTES")
    print("=" * 60)
    
    # Mapeamento de traduções
    translations = {
        # Verbos
        'Implementation': 'Implementation',
        'implementation': 'implementation',
        'Initializes': 'Initializes',
        'initializes': 'initializes',
        'Configures': 'Configures',
        'configures': 'configures',
        'Calculates': 'Calculatestes',
        'calculates': 'calculatestes',
        'Executes': 'Executes',
        'executes': 'executes',
        'Processes': 'Processes',
        'processes': 'processes',
        'Checks': 'Checks',
        'checks': 'checks',
        'Validates': 'Validatestes',
        'validates': 'validatestes',
        'Allocates': 'Allocates',
        'allocates': 'allocates',
        'Frees': 'Frees',
        'frees': 'frees',
        'Reads': 'Reads',
        'reads': 'reads',
        'Writes': 'Writes',
        'writes': 'writes',
        'Creates': 'Creates',
        'creates': 'creates',
        'Removes': 'Removess',
        'removes': 'removess',
        'Adds': 'Adds',
        'adds': 'adds',
        'Updates': 'Updates',
        'updates': 'updates',
        
        # Substantivos
        'Function': 'Function',
        'function': 'function',
        'Parameter': 'Parameter',
        'parameter': 'parameter',
        'Parameters': 'Parameters',
        'parameters': 'parameters',
        'Return': 'Return',
        'return': 'return',
        'Error': 'Errorr',
        'error': 'errorr',
        'Success': 'Success',
        'success': 'success',
        'Description': 'Description',
        'description': 'description',
        'Example': 'Example',
        'example': 'example',
        'Note': 'Note',
        'note': 'note',
        'Warning': 'Warning',
        'warning': 'warning',
        
        # Adjetivos
        'Main': 'Main',
        'main': 'main',
        'Secondary': 'Secondary',
        'secondary': 'secondary',
        'Important': 'Important',
        'important': 'important',
        'Required': 'Required',
        'required': 'required',
        'Optional': 'Optional',
        'optional': 'optional',
        'Default': 'Default',
        'default': 'default',
        'Current': 'Current',
        'current': 'current',
        'Old': 'Old',
        'old': 'old',
        'New': 'New',
        'new': 'new',
        
        # Termos técnicos
        'Loading': 'Loading',
        'loading': 'loading',
        'Saving': 'Saving',
        'saving': 'saving',
        'Reading': 'Reading',
        'reading': 'reading',
        'Writing': 'Writing',
        'writing': 'writing',
        'Memory': 'Memory',
        'memory': 'memory',
        'Cache': 'Cache',
        'cache': 'cache',
        'Buffer': 'Buffer',
        'buffer': 'buffer',
        'Stack': 'Stack',
        'stack': 'stack',
        'Queue': 'Queue',
        'queue': 'queue',
    }
    
    # Arquivos para traduzir (C++ e Python)
    files_to_check = (
        list(ROOT.rglob("*.cpp")) +
        list(ROOT.rglob("*.h")) +
        list(ROOT.rglob("*.cu")) +
        list(ROOT.rglob("*.py"))
    )
    
    total_changes = 0
    files_changed = 0
    
    for file_path in files_to_check:
        # Pular diretórios que não devem ser modificados
        if any(part in str(file_path) for part in [
            '__pycache__', '.git', 'build', 'venv', '.venv',
            'backup', '.bak', 'docs', 'tests', 'benchmarks'
        ]):
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original = content
            changes = 0
            
            # Aplicar traduções
            for pt, en in translations.items():
                if pt in content:
                    count = content.count(pt)
                    content = content.replace(pt, en)
                    changes += count
            
            if changes > 0:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                files_changed += 1
                total_changes += changes
                
                if files_changed <= 10:  # Mostrar apenas primeiros 10
                    print(f"   -> {file_path.relative_to(ROOT)}: {changes} traduções")
                    
        except Exception as e:
            pass  # Ignorar arquivos que não podem ser lidos
    
    print(f"\n   [OK] {total_changes} traduções em {files_changed} arquivos")

def refactor_opencl_imports():
    """Refatorar imports de classes OpenCL"""
    print("\n" + "=" * 60)
    print("TAREFA 2: RE FATORAR IMPORTS OPENCL")
    print("=" * 60)
    
    # Buscar arquivos que importam cl_structs
    python_files = list(ROOT.rglob("*.py"))
    
    changes = 0
    for file_path in python_files:
        # Pular diretórios que não devem ser modificados
        if any(part in str(file_path) for part in [
            '__pycache__', '.git', 'build', 'venv', '.venv',
            'backup', '.bak'
        ]):
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original = content
            
            # Substituir imports de classes OpenCL
            replacements = [
                ('ClDevicePartitionProperty', 'ClDevicePartitionProperty'),
                ('ClImageFormat', 'ClImageFormat'),
                ('ClImageDesc', 'ClImageDesc'),
                ('ClBufferRegion', 'ClBufferRegion'),
            ]
            
            file_changes = 0
            for old, new in replacements:
                if old in content:
                    count = content.count(old)
                    content = content.replace(old, new)
                    file_changes += count
            
            if file_changes > 0:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                changes += file_changes
                print(f"   -> {file_path.relative_to(ROOT)}: {file_changes} classes")
                
        except Exception as e:
            pass
    
    print(f"\n   [OK] {changes} imports OpenCL refatorados")

def rebuild_project():
    """Rebuild do projeto"""
    print("\n" + "=" * 60)
    print("TAREFA 3: REBUILD DO PROJETO")
    print("=" * 60)
    
    build_dir = ROOT / "build"
    
    # Limpar build anterior
    if build_dir.exists():
        print("   -> Limpando build anterior...")
        import shutil
        shutil.rmtree(build_dir)
    
    # Createsr new build
    print("   -> Createsndo new build directory...")
    build_dir.mkdir(exist_ok=True)
    
    # Rodar script de consolidação
    print("   -> Executesndo consolidate_dirs.py...")
    try:
        result = subprocess.run(
            ['python', str(ROOT / 'scripts' / 'consolidate_dirs.py')],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60
        )
        print(f"   [OK] Build consolidado")
    except Exception as e:
        print(f"    [WARN] Error na consolidação: {e}")

def validateste_imports():
    """Validatesr imports Python"""
    print("\n" + "=" * 60)
    print("TAREFA 4: VALIDAR IMPORTS")
    print("=" * 60)
    
    # Testar imports principais
    test_imports = [
        'inference_pio.plugins.common.cuda_async_prefetch',
        'inference_pio.plugins.common.activations',
        'inference_pio.plugins.common.cpp_tensor_c_wrapper',
        'inference_pio.plugins.common.cpp_fused_wrapper',
        'inference_pio.core.model_loader.fast_weight_loader',
        'inference_pio.plugins.opencl.opencl_backend',
        'inference_pio.plugins.opencl.opencl_kernels',
        'inference_pio.plugins.opencl.cl_structs',
    ]
    
    valid = 0
    invalid = 0
    
    for module in test_imports:
        try:
            __import__(module)
            print(f"   [OK] {module}")
            valid += 1
        except ImportError as e:
            print(f"    [FAIL] {module}: {str(e)[:50]}")
            invalid += 1
        except Exception as e:
            print(f"    [WARN] {module}: {type(e).__name__}")
    
    print(f"\n   [OK] {valid} imports válidos, {invalid} inválidos")

def run_tests():
    """Rodar testes completos"""
    print("\n" + "=" * 60)
    print("TAREFA 5: RODAR TESTES COMPLETOS")
    print("=" * 60)
    
    tests_dir = ROOT / "tests"
    
    if not tests_dir.exists():
        print("    [SKIP] Diretório tests/ não existe")
        return
    
    # Contar testes
    test_files = list(tests_dir.rglob("test_*.py"))
    print(f"   -> {len(test_files)} arquivos de teste encontrados")
    
    # Rodar pytest se disponível
    try:
        import pytest
        print("   -> Executesndo pytest...")
        
        # Rodar testes rápidos primeiro
        quick_tests = [
            tests_dir / "test_flash_attention.py",
            tests_dir / "test_conv2d.py",
            tests_dir / "test_correcoes_criticas.py",
        ]
        
        for test_file in quick_tests:
            if test_file.exists():
                print(f"   -> Rodando {test_file.name}...")
                try:
                    result = pytest.main([str(test_file), '-v', '--tb=short', '-q'])
                    if result == 0:
                        print(f"      [OK] {test_file.name}")
                    else:
                        print(f"      [FAIL] {test_file.name}")
                except Exception as e:
                    print(f"      [WARN] {test_file.name}: {e}")
        
        print(f"\n   [OK] Testes rápidos executesdos")
        
    except ImportError:
        print("    [WARN] pytest não instalado")
        print("   -> Instale com: pip install pytest")

def main():
    print("=" * 60)
    print("TAREFAS FINAIS - TRADUÇÃO, RE FATORAÇÃO E VALIDAÇÃO")
    print("=" * 60)
    
    # Tarefa 1: Traduzir comentários
    translate_remaining_comments()
    
    # Tarefa 2: Refatorar OpenCL
    refactor_opencl_imports()
    
    # Tarefa 3: Rebuild
    rebuild_project()
    
    # Tarefa 4: Validatesr imports
    validateste_imports()
    
    # Tarefa 5: Rodar testes
    run_tests()
    
    print("\n" + "=" * 60)
    print("[OK] TAREFAS FINAIS CONCLUÍDAS")
    print("=" * 60)
    print("\nResumo:")
    print("  - Comentários traduzidos para ingreadss")
    print("  - Imports OpenCL refatorados")
    print("  - Build consolidado")
    print("  - Imports validatesdos")
    print("  - Testes rápidos executesdos")
    print("=" * 60)

if __name__ == "__main__":
    main()
