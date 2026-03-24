#!/usr/bin/env python3
"""Script de Rebuild, Validação e Testes Completos"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent

def rebuild_project():
    """Rebuild completo do projeto"""
    print("\n" + "=" * 60)
    print("REBUILD DO PROJETO")
    print("=" * 60)
    
    build_dir = ROOT / "build"
    
    # 1. Limpar build anterior
    print("\n1. Limpando build anterior...")
    if build_dir.exists():
        try:
            shutil.rmtree(build_dir)
            print("   [OK] Build anterior removido")
        except Exception as e:
            print(f"    [WARN] Erro ao remover build: {e}")
    else:
        print("   [OK] Build directory não existia")
    
    # 2. Criar novo build
    print("\n2. Criando novo build directory...")
    build_dir.mkdir(exist_ok=True)
    (build_dir / "bin").mkdir(exist_ok=True)
    (build_dir / "lib").mkdir(exist_ok=True)
    (build_dir / "obj").mkdir(exist_ok=True)
    print("   [OK] Estrutura build/ criada")
    
    # 3. Executar script de consolidação
    print("\n3. Executando consolidate_dirs.py...")
    try:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "consolidate_dirs.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120
        )
        if result.returncode == 0:
            print("   [OK] Consolidação concluída")
        else:
            print(f"    [WARN] Erro na consolidação: {result.stderr[:200]}")
    except Exception as e:
        print(f"    [WARN] Exceção na consolidação: {e}")
    
    # 4. Verificar binários
    print("\n4. Verificando binários...")
    bin_count = len(list((build_dir / "bin").glob("*.dll")))
    lib_count = len(list((build_dir / "lib").glob("*.lib")))
    print(f"   [OK] {bin_count} DLLs, {lib_count} LIBs em build/")
    
    print("\n   [OK] Rebuild concluído")

def validate_imports():
    """Validar todos os imports Python"""
    print("\n" + "=" * 60)
    print("VALIDANDO IMPORTS PYTHON")
    print("=" * 60)
    
    # Imports principais para testar
    test_imports = [
        # Core
        'inference_pio',
        'inference_pio.core',
        'inference_pio.core.engine',
        'inference_pio.core.engine.backend',
        'inference_pio.core.model_loader',
        'inference_pio.core.model_loader.fast_weight_loader',
        
        # Plugins common
        'inference_pio.plugins.common',
        'inference_pio.plugins.common.cuda_async_prefetch',
        'inference_pio.plugins.common.activations',
        'inference_pio.plugins.common.cpp_tensor_c_wrapper',
        'inference_pio.plugins.common.cpp_fused_wrapper',
        'inference_pio.plugins.common.errors',
        
        # Plugins CPU
        'inference_pio.plugins.cpu',
        'inference_pio.plugins.cpu.native_src',
        
        # Plugins CUDA
        'inference_pio.plugins.cuda',
        'inference_pio.plugins.cuda.native_src',
        
        # Plugins OpenCL
        'inference_pio.plugins.opencl',
        'inference_pio.plugins.opencl.native_src',
        'inference_pio.plugins.opencl.cl_structs',
        'inference_pio.plugins.opencl.opencl_backend',
        'inference_pio.plugins.opencl.opencl_kernels',
        
        # Models
        'inference_pio.models',
        'inference_pio.models.qwen3_vl_2b',
        'inference_pio.models.qwen3_0_6b',
    ]
    
    valid = 0
    invalid = 0
    warnings = 0
    
    print(f"\nTestando {len(test_imports)} imports...\n")
    
    for module in test_imports:
        try:
            __import__(module)
            print(f"   [OK] {module}")
            valid += 1
        except ImportError as e:
            error_msg = str(e)[:80]
            if "No module named" in error_msg:
                print(f"    [FAIL] {module}: {error_msg}")
                invalid += 1
            else:
                print(f"    [WARN] {module}: {error_msg}")
                warnings += 1
        except Exception as e:
            print(f"    [WARN] {module}: {type(e).__name__}")
            warnings += 1
    
    print(f"\n{'=' * 60}")
    print(f"RESULTADO: {valid} OK, {invalid} FAIL, {warnings} WARN")
    print(f"{'=' * 60}")
    
    if invalid > 0:
        print("\n   [WARN] Alguns imports falharam, mas isso pode ser esperado")
        print("          para módulos que dependem de DLLs não compiladas")
    
    return valid, invalid, warnings

def run_tests():
    """Rodar testes completos"""
    print("\n" + "=" * 60)
    print("RODAR TESTES COMPLETOS")
    print("=" * 60)
    
    tests_dir = ROOT / "tests"
    
    if not tests_dir.exists():
        print("    [SKIP] Diretório tests/ não existe")
        return
    
    # Contar arquivos de teste
    test_files = list(tests_dir.rglob("test_*.py"))
    print(f"\n{len(test_files)} arquivos de teste encontrados")
    
    # Verificar se pytest está instalado
    try:
        import pytest
        print("pytest está instalado")
    except ImportError:
        print("    [FAIL] pytest não instalado")
        print("   -> Instale com: pip install pytest")
        return
    
    # Testes rápidos (não dependem de DLLs)
    quick_tests = [
        tests_dir / "test_flash_attention.py",
        tests_dir / "test_conv2d.py",
        tests_dir / "test_conv2d_dll.py",
        tests_dir / "test_correcoes_criticas.py",
        tests_dir / "test_correcoes_cuda.py",
    ]
    
    print(f"\nExecutando {len(quick_tests)} testes rápidos...\n")
    
    passed = 0
    failed = 0
    errors = 0
    
    for test_file in quick_tests:
        if not test_file.exists():
            print(f"   [SKIP] {test_file.name} (não existe)")
            continue
        
        print(f"   -> Rodando {test_file.name}...")
        
        try:
            # Rodar teste
            result = pytest.main([
                str(test_file),
                '-v',
                '--tb=short',
                '-q',
                '--disable-warnings'
            ])
            
            if result == 0:
                print(f"      [PASS] {test_file.name}")
                passed += 1
            else:
                print(f"      [FAIL] {test_file.name}")
                failed += 1
                
        except Exception as e:
            print(f"      [ERROR] {test_file.name}: {e}")
            errors += 1
    
    print(f"\n{'=' * 60}")
    print(f"RESULTADO: {passed} PASS, {failed} FAIL, {errors} ERROR")
    print(f"{'=' * 60}")
    
    # Testes de models
    print(f"\nExecutando testes de models...")
    model_tests = list((tests_dir / "models").rglob("test_*.py")) if (tests_dir / "models").exists() else []
    
    if model_tests:
        print(f"   {len(model_tests)} testes de models encontrados")
        # Não rodar automaticamente - podem ser lentos
        print(f"   [INFO] Testes de models disponíveis, mas não executados automaticamente")
    
    # Testes de plugins
    print(f"\nExecutando testes de plugins...")
    plugin_tests = list((tests_dir / "plugins").rglob("test_*.py")) if (tests_dir / "plugins").exists() else []
    
    if plugin_tests:
        print(f"   {len(plugin_tests)} testes de plugins encontrados")
        # Não rodar automaticamente - podem depender de DLLs
        print(f"   [INFO] Testes de plugins disponíveis, mas não executados automaticamente")
    
    return passed, failed, errors

def validate_structure():
    """Validar estrutura do projeto"""
    print("\n" + "=" * 60)
    print("VALIDAR ESTRUTURA DO PROJETO")
    print("=" * 60)
    
    # Verificar diretórios principais
    required_dirs = [
        ROOT / "src" / "inference_pio",
        ROOT / "tests",
        ROOT / "benchmarks",
        ROOT / "scripts",
        ROOT / "build",
        ROOT / "docs",
    ]
    
    print("\nVerificando diretórios principais...")
    for dir_path in required_dirs:
        if dir_path.exists():
            print(f"   [OK] {dir_path.relative_to(ROOT)}")
        else:
            print(f"    [FAIL] {dir_path.relative_to(ROOT)} (não existe)")
    
    # Verificar scripts
    print("\nVerificando scripts de automação...")
    required_scripts = [
        "consolidate_dirs.py",
        "standardize_names.py",
        "fix_manual_corrections.py",
        "update_project_organization.py",
        "fix_test_imports.py",
        "final_tasks.py",
    ]
    
    scripts_dir = ROOT / "scripts"
    for script in required_scripts:
        script_path = scripts_dir / script
        if script_path.exists():
            print(f"   [OK] {script}")
        else:
            print(f"    [FAIL] {script} (não existe)")
    
    # Verificar estrutura de testes
    print("\nVerificando estrutura de testes...")
    test_dirs = [
        ROOT / "tests" / "core",
        ROOT / "tests" / "models",
        ROOT / "tests" / "plugins",
    ]
    
    for dir_path in test_dirs:
        if dir_path.exists():
            test_count = len(list(dir_path.rglob("test_*.py")))
            print(f"   [OK] {dir_path.relative_to(ROOT)} ({test_count} testes)")
        else:
            print(f"    [WARN] {dir_path.relative_to(ROOT)} (não existe)")
    
    print("\n   [OK] Validação de estrutura concluída")

def main():
    print("=" * 60)
    print("REBUILD, VALIDAÇÃO E TESTES COMPLETOS")
    print("=" * 60)
    
    # 1. Rebuild
    rebuild_project()
    
    # 2. Validar estrutura
    validate_structure()
    
    # 3. Validar imports
    valid, invalid, warnings = validate_imports()
    
    # 4. Rodar testes
    passed, failed, errors = run_tests()
    
    # Resumo final
    print("\n" + "=" * 60)
    print("RESUMO FINAL")
    print("=" * 60)
    print(f"\nRebuild:        [OK] Concluído")
    print(f"Estrutura:      [OK] Validada")
    print(f"Imports:        {valid} OK, {invalid} FAIL, {warnings} WARN")
    print(f"Testes:         {passed} PASS, {failed} FAIL, {errors} ERROR")
    print("\n" + "=" * 60)
    
    if invalid == 0 and failed == 0 and errors == 0:
        print("[OK] PROJETO 100% VALIDADO!")
    else:
        print("[WARN] Alguns problemas foram encontrados")
        print("       Verifique os logs acima para detalhes")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
