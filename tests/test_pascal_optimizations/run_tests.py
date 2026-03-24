"""
===============================================================================
Script de Execução - Suite TDD Pascal Optimizations
===============================================================================

@file run_tests.py

@brief Script para executar suite de testes e gerar relatórios

@details
Este script executa todos os testes TDD para otimizações Pascal e gera:
- Relatório de execução
- Cobertura de testes
- Métricas de performance
- Validação numérica

Uso:
    python run_tests.py [--verbose] [--cov] [--output-dir DIR]

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import subprocess
import sys
import os
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional


# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

TEST_DIR = Path(__file__).parent
OUTPUT_DIR = TEST_DIR / "reports"
COVERAGE_DIR = TEST_DIR / "htmlcov"

TEST_FILES = [
    "test_registers.py",
    "test_occupancy.py",
    "test_shared_memory.py",
    "test_performance.py",
    "test_numerical.py",
]


# =============================================================================
# UTILITÁRIOS
# =============================================================================

def print_header(text: str, char: str = "="):
    """Imprimir cabeçalho formatado."""
    print(f"\n{char * 70}")
    print(f"{text:^70}")
    print(f"{char * 70}\n")


def print_section(text: str):
    """Imprimir seção formatada."""
    print(f"\n{text:-^70}\n")


def run_command(cmd: List[str], capture: bool = True) -> tuple:
    """
    Executar comando shell.

    Returns:
        tuple: (success, stdout, stderr)
    """
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            timeout=300
        )
        return (result.returncode == 0, result.stdout, result.stderr)
    except subprocess.TimeoutExpired:
        return (False, "", "Timeout")
    except Exception as e:
        return (False, "", str(e))


def check_cuda_available() -> bool:
    """Verificar se CUDA está disponível."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def check_pytest_installed() -> bool:
    """Verificar se pytest está instalado."""
    success, _, _ = run_command([sys.executable, "-m", "pytest", "--version"])
    return success


def get_device_info() -> Dict[str, Any]:
    """Obter informações do dispositivo CUDA."""
    try:
        import torch
        
        if not torch.cuda.is_available():
            return {"cuda_available": False}
        
        device = torch.cuda.current_device()
        prop = torch.cuda.get_device_properties(device)
        
        return {
            "cuda_available": True,
            "device_name": prop.name,
            "compute_capability": f"{prop.major}.{prop.minor}",
            "max_threads_per_sm": prop.max_threads_per_multi_processor,
            "max_warps_per_sm": prop.max_threads_per_multi_processor // 32,
            "shared_memory_per_sm": getattr(prop, 'shared_memory_per_multiprocessor', 48 * 1024),
            "max_threads_per_block": prop.max_threads_per_block,
        }
    except Exception as e:
        return {"error": str(e)}


# =============================================================================
# EXECUÇÃO DE TESTES
# =============================================================================

def run_all_tests(verbose: bool = False) -> Dict[str, Any]:
    """
    Executar todos os testes.

    Args:
        verbose: Modo verbose

    Returns:
        Dict[str, Any]: Resultados dos testes
    """
    print_header("SUITE TDD - PASCAL OPTIMIZATIONS")
    
    # Verificar pré-requisitos
    print_section("PRÉ-REQUISITOS")
    
    cuda_available = check_cuda_available()
    print(f"CUDA disponível: {'✓' if cuda_available else '✗'}")
    
    pytest_installed = check_pytest_installed()
    print(f"pytest instalado: {'✓' if pytest_installed else '✗'}")
    
    if not pytest_installed:
        print("\nErro: pytest não está instalado.")
        print("Instale com: pip install pytest pytest-cov")
        return {"success": False, "error": "pytest not installed"}
    
    # Obter informações do dispositivo
    print_section("DISPOSITIVO CUDA")
    
    device_info = get_device_info()
    for key, value in device_info.items():
        print(f"  {key}: {value}")
    
    # Preparar comando pytest
    cmd = [
        sys.executable, "-m", "pytest",
        str(TEST_DIR),
        "-v",
        "--tb=short",
        f"--junitxml={OUTPUT_DIR / 'junit.xml'}",
    ]
    
    if verbose:
        cmd.append("-s")
    
    # Executar testes
    print_section("EXECUTANDO TESTES")
    print(f"Comando: {' '.join(cmd)}\n")
    
    start_time = datetime.now()
    success, stdout, stderr = run_command(cmd, capture=False)
    end_time = datetime.now()
    
    # Resultados
    results = {
        "success": success,
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": (end_time - start_time).total_seconds(),
        "cuda_available": cuda_available,
        "device_info": device_info,
    }
    
    return results


def run_with_coverage(output_dir: Path) -> Dict[str, Any]:
    """
    Executar testes com cobertura.

    Args:
        output_dir: Diretório de output

    Returns:
        Dict[str, Any]: Resultados de cobertura
    """
    print_header("COBERTURA DE TESTES")
    
    cmd = [
        sys.executable, "-m", "pytest",
        str(TEST_DIR),
        "-v",
        f"--cov={TEST_DIR}",
        f"--cov-report=html:{COVERAGE_DIR}",
        f"--cov-report=term-missing",
        f"--junitxml={output_dir / 'junit.xml'}",
    ]
    
    print(f"Comando: {' '.join(cmd)}\n")
    
    success, stdout, stderr = run_command(cmd, capture=False)
    
    return {
        "success": success,
        "coverage_html": str(COVERAGE_DIR),
    }


def run_specific_test(test_file: str, verbose: bool = False) -> bool:
    """
    Executar teste específico.

    Args:
        test_file: Arquivo de teste
        verbose: Modo verbose

    Returns:
        bool: Sucesso
    """
    cmd = [
        sys.executable, "-m", "pytest",
        str(TEST_DIR / test_file),
        "-v",
    ]
    
    if verbose:
        cmd.append("-s")
    
    print(f"Executando: {test_file}")
    success, _, _ = run_command(cmd, capture=False)
    
    return success


# =============================================================================
# RELATÓRIOS
# =============================================================================

def generate_report(results: Dict[str, Any], output_dir: Path):
    """
    Gerar relatório JSON.

    Args:
        results: Resultados dos testes
        output_dir: Diretório de output
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = output_dir / "test_report.json"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nRelatório salvo: {report_path}")


def print_summary(results: Dict[str, Any]):
    """
    Imprimir resumo dos resultados.

    Args:
        results: Resultados dos testes
    """
    print_header("RESUMO")
    
    print(f"Status: {'✓ SUCESSO' if results.get('success') else '✗ FALHA'}")
    print(f"Duração: {results.get('duration_seconds', 0):.1f} segundos")
    print(f"CUDA: {'Disponível' if results.get('cuda_available') else 'Não disponível'}")
    
    if 'device_info' in results and results['device_info'].get('device_name'):
        print(f"Device: {results['device_info']['device_name']}")
        print(f"Compute Capability: {results['device_info'].get('compute_capability', 'N/A')}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Função principal."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Executar suite TDD Pascal Optimizations"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Modo verbose"
    )
    parser.add_argument(
        "--coverage", "-c",
        action="store_true",
        help="Gerar relatório de cobertura"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=OUTPUT_DIR,
        help="Diretório de output"
    )
    parser.add_argument(
        "--test", "-t",
        type=str,
        choices=TEST_FILES,
        help="Executar teste específico"
    )
    
    args = parser.parse_args()
    
    # Criar diretório de output
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Executar
    if args.test:
        # Teste específico
        success = run_specific_test(args.test, args.verbose)
        results = {"success": success, "test_file": args.test}
    elif args.coverage:
        # Com cobertura
        results = run_with_coverage(args.output_dir)
    else:
        # Todos os testes
        results = run_all_tests(args.verbose)
    
    # Gerar relatório
    generate_report(results, args.output_dir)
    
    # Imprimir resumo
    print_summary(results)
    
    # Exit code
    sys.exit(0 if results.get('success') else 1)


if __name__ == "__main__":
    main()
