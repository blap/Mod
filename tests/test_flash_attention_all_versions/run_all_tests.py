"""
Script de Execução de Todos os Testes de Flash Attention.

Executa todos os testes Python em sequencia e reporta resultados.

Usage:
    python run_all_tests.py [--verbose] [--xml]

Autor: Inference PIO Team
Data: 2026-03-17
"""

import sys
import unittest
import argparse
import time
import ctypes
from pathlib import Path
from datetime import datetime

# Carregar CUDA runtime
cudart_dll = None
dll_names = ['cudart64_12.dll', 'cudart64_11.dll', 'cudart64_10.dll', 'cudart64.dll']

for dll_name in dll_names:
    try:
        cudart_dll = ctypes.CDLL(dll_name)
        print(f"[INFO] {dll_name} carregada com sucesso")
        break
    except Exception:
        # Tentar caminho completo do CUDA
        try:
            cuda_path = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin")
            dll_path = cuda_path / dll_name
            if dll_path.exists():
                cudart_dll = ctypes.CDLL(str(dll_path))
                print(f"[INFO] {dll_name} carregada com sucesso (caminho completo)")
                break
        except Exception:
            continue

if cudart_dll is None:
    print(f"[WARN] Nenhuma cudart64.dll encontrada (tentou: {', '.join(dll_names)})")

# Adicionar paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(Path(__file__).parent))


class BaseCudaTest(unittest.TestCase):
    """Classe base para testes com cleanup de CUDA."""
    
    def tearDown(self):
        """Limpar estado CUDA após cada teste."""
        if cudart_dll is not None:
            try:
                cudart_dll.cudaDeviceSynchronize()
                cudart_dll.cudaDeviceReset()
            except Exception as e:
                print(f"[WARN] Falha ao resetar CUDA em tearDown: {e}")
        super().tearDown()


def print_header():
    """Imprimir cabecalho."""
    print("=" * 70)
    print("FLASH ATTENTION V1/V2/V3/V4 - SUITE COMPLETA DE TESTES")
    print("=" * 70)
    print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Build Dir: {BUILD_DIR}")
    print()


def check_dlls():
    """Verificar DLLs disponiveis."""
    print("Verificando DLLs do Flash Attention...")

    dlls = {
        'V1': BUILD_DIR / "flash_attention_pascal.dll",
        'V2': BUILD_DIR / "flash_attention_pascal_optimized.dll",
        'V3': BUILD_DIR / "flash_attention_pascal_v3.dll",
        'V4': BUILD_DIR / "flash_attention_pascal_optimized_v4.dll",
    }

    available = []
    missing = []

    for version, path in dlls.items():
        if path.exists():
            available.append(version)
            print(f"  [OK] {version}: {path.name}")
        else:
            missing.append(version)
            print(f"  [MISSING] {version}: {path.name} (nao encontrada)")

    print()

    if not available:
        print("[WARN] Nenhuma DLL encontrada!")
        print("Compile as DLLs em build/ para executar os testes.")
        print()
        return False

    print(f"DLLs disponiveis: {', '.join(available)}")
    if missing:
        print(f"DLLs ausentes: {', '.join(missing)}")
    print()

    return True


def run_tests(verbosity=2, xml_output=False):
    """
    Executar todos os testes.

    Args:
        verbosity: Nivel de verbosidade (0, 1, 2)
        xml_output: Gerar relatorio XML
    """
    # Descobrir testes
    test_loader = unittest.TestLoader()
    test_suite = unittest.TestSuite()

    # Adicionar modulos de teste
    test_modules = [
        'test_correctness_v1_v2_v3_v4',
        'test_equivalence',
        'test_edge_cases',
        'test_optimizations',
    ]

    for module_name in test_modules:
        try:
            module = __import__(module_name)
            tests = test_loader.loadTestsFromModule(module)
            test_suite.addTests(tests)
            print(f"[INFO] Carregado: {module_name}")
        except ImportError as e:
            print(f"[WARN] Falha ao carregar {module_name}: {e}")

    print()
    print(f"Total de testes descobertos: {test_suite.countTestCases()}")
    print()

    # Configurar runner
    if xml_output:
        import xmlrunner
        runner = xmlrunner.XMLTestRunner(
            output='test-reports',
            verbosity=verbosity,
            failfast=False,
            buffer=False,
        )
    else:
        runner = unittest.TextTestRunner(
            verbosity=verbosity,
            failfast=False,
            buffer=False,
        )

    # Executar
    print("=" * 70)
    print("EXECUTANDO TESTES")
    print("=" * 70)
    print()

    start_time = time.time()
    
    # Executar testes com reset CUDA entre CADA teste individual
    class CudaResetTestRunner(type(runner)):
        """Runner que reseta CUDA após CADA teste individual."""

        def run(self, test):
            """Executar teste individual e FORÇAR reset CUDA imediatamente após."""
            result = super().run(test)
            # FORÇAR reset CUDA entre CADA teste para evitar condição de corrida
            if cudart_dll is not None:
                try:
                    cudart_dll.cudaDeviceSynchronize()
                    cudart_dll.cudaDeviceReset()
                    print(f"[CUDA RESET] Após: {test}")
                except Exception as e:
                    print(f"[WARN] Falha ao resetar CUDA após {test}: {e}")
            return result

    cuda_runner = CudaResetTestRunner(
        verbosity=runner.verbosity,
        failfast=runner.failfast,
        buffer=runner.buffer,
    )
    result = cuda_runner.run(test_suite)
    elapsed_time = time.time() - start_time

    # Resumo
    print()
    print("=" * 70)
    print("RESUMO")
    print("=" * 70)
    print(f"Tempo total: {elapsed_time:.2f}s")
    print(f"Testes executados: {result.testsRun}")
    print(f"Sucessos: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    print(f"Pulados: {len(result.skipped)}")
    print()

    if result.failures:
        print("FALHAS:")
        for test, traceback in result.failures:
            print(f"  - {test}")

    if result.errors:
        print("ERROS:")
        for test, traceback in result.errors:
            print(f"  - {test}")

    print()

    # Status
    success = result.wasSuccessful()
    if success:
        print("[SUCCESS] Todos os testes passaram!")
        return 0
    else:
        print("[FAILURE] Alguns testes falharam.")
        return 1


def main():
    """Main."""
    parser = argparse.ArgumentParser(
        description='Executar testes de Flash Attention'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Aumentar verbosidade'
    )
    parser.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='Reduzir verbosidade'
    )
    parser.add_argument(
        '--xml',
        action='store_true',
        help='Gerar relatorio XML'
    )

    args = parser.parse_args()

    # Determinar verbosidade
    if args.quiet:
        verbosity = 0
    elif args.verbose:
        verbosity = 2
    else:
        verbosity = 1

    # Header
    print_header()

    # Check DLLs
    has_dlls = check_dlls()

    if not has_dlls:
        print("[INFO] Executando testes mesmo sem DLLs (testes serao pulados)")
        print()

    # Executar testes
    return run_tests(verbosity=verbosity, xml_output=args.xml)


if __name__ == '__main__':
    sys.exit(main())
