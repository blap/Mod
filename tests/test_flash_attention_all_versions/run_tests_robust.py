"""
Script Robusto de Execução de Testes - Flash Attention V1/V2/V3/V4.

Este script executa todos os 65 testes com tratamento robusto de erros
de CUDA e DLLs, capturando resultados detalhados.

Autor: Testing Specialist
Data: 2026-03-18
"""

import sys
import unittest
import ctypes
import os
import traceback as tb
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Configurar encoding para Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Adicionar paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
TEST_DIR = Path(__file__).parent

sys.path.insert(0, str(TEST_DIR))

# =============================================================================
# CONFIGURAÇÃO DE TESTES
# =============================================================================

TOTAL_TESTS = 65
TARGET_PASS_RATE = 0.92  # 92%
MAX_FAILS = 3
MAX_SKIPS = 5
MAX_ERRORS = 0

# =============================================================================
# RESULT TRACKER
# =============================================================================

class TestResultTracker:
    """Rastreador de resultados de testes."""

    def __init__(self):
        self.passed: List[str] = []
        self.failed: List[Tuple[str, str]] = []  # (name, error)
        self.skipped: List[Tuple[str, str]] = []  # (name, reason)
        self.errors: List[Tuple[str, str]] = []  # (name, error)

    def add_pass(self, test_name: str):
        self.passed.append(test_name)

    def add_fail(self, test_name: str, error: str):
        self.failed.append((test_name, error))

    def add_skip(self, test_name: str, reason: str):
        self.skipped.append((test_name, reason))

    def add_error(self, test_name: str, error: str):
        self.errors.append((test_name, error))

    @property
    def total_run(self) -> int:
        return len(self.passed) + len(self.failed) + len(self.skipped) + len(self.errors)

    @property
    def pass_count(self) -> int:
        return len(self.passed)

    @property
    def fail_count(self) -> int:
        return len(self.failed)

    @property
    def skip_count(self) -> int:
        return len(self.skipped)

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def pass_rate(self) -> float:
        if self.total_run == 0:
            return 0.0
        return self.pass_count / self.total_run

    def is_success(self) -> bool:
        return (
            self.pass_count >= int(TOTAL_TESTS * TARGET_PASS_RATE) and
            self.error_count <= MAX_ERRORS and
            self.fail_count <= MAX_FAILS and
            self.skip_count <= MAX_SKIPS
        )

    def print_summary(self):
        """Imprimir resumo dos resultados."""
        print("\n" + "=" * 70)
        print("RESUMO DOS RESULTADOS")
        print("=" * 70)
        print(f"Total testes executados: {self.total_run}")
        print(f"Total esperado: {TOTAL_TESTS}")
        print()
        print(f"PASS: {self.pass_count}")
        print(f"FAIL: {self.fail_count}")
        print(f"SKIP: {self.skip_count}")
        print(f"ERROR: {self.error_count}")
        print()
        print(f"Taxa de aprovacao: {self.pass_rate * 100:.1f}%")
        print(f"Meta: {TARGET_PASS_RATE * 100:.0f}% ({int(TOTAL_TESTS * TARGET_PASS_RATE)} testes)")
        print()

        if self.passed:
            print("TESTES QUE PASSARAM:")
            for name in self.passed:
                print(f"  [PASS] {name}")
            print()

        if self.failed:
            print("TESTES QUE FALHARAM:")
            for name, error in self.failed:
                print(f"  [FAIL] {name}")
                print(f"         {error[:100]}...")
            print()

        if self.skipped:
            print("TESTES PULADOS:")
            for name, reason in self.skipped:
                print(f"  [SKIP] {name}: {reason[:60]}")
            print()

        if self.errors:
            print("TESTES COM ERRO:")
            for name, error in self.errors:
                print(f"  [ERROR] {name}")
                print(f"          {error[:100]}...")
            print()

        # Validacao numérica
        print("VALIDACAO NUMERICA:")
        if self.pass_count >= int(TOTAL_TESTS * TARGET_PASS_RATE):
            print(f"  [OK] Meta de aprovacao atingida ({self.pass_count}/{TOTAL_TESTS})")
        else:
            print(f"  [FAIL] Meta de aprovacao NAo atingida ({self.pass_count}/{TOTAL_TESTS})")

        if self.error_count == 0:
            print(f"  [OK] Zero erros (crash)")
        else:
            print(f"  [FAIL] {self.error_count} erros (crash)")

        if self.skip_count <= MAX_SKIPS:
            print(f"  [OK] Skips dentro do limite ({self.skip_count} <= {MAX_SKIPS})")
        else:
            print(f"  [FAIL] Skips acima do limite ({self.skip_count} > {MAX_SKIPS})")

        print()
        if self.is_success():
            print("SUCESSO: Todos os criterios de sucesso atingidos!")
        else:
            print("FALHA: Alguns criterios nao foram atingidos.")
        print("=" * 70)


# =============================================================================
# CUSTOM TEST RESULT
# =============================================================================

class CustomTestResult(unittest.TestResult):
    """Resultado personalizado que rastreia cada teste."""

    def __init__(self, tracker: TestResultTracker):
        super().__init__()
        self.tracker = tracker

    def addSuccess(self, test):
        super().addSuccess(test)
        self.tracker.add_pass(str(test))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.tracker.add_fail(str(test), self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self.tracker.add_error(str(test), self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.tracker.add_skip(str(test), reason)


# =============================================================================
# VERIFICACAO DE DLLS
# =============================================================================

def check_dlls() -> Dict[str, bool]:
    """Verificar DLLs disponíveis."""
    print("Verificando DLLs do Flash Attention...")

    dlls = {
        'V1': BUILD_DIR / "flash_attention_pascal.dll",
        'V2': BUILD_DIR / "flash_attention_pascal_optimized.dll",
        'V3': BUILD_DIR / "flash_attention_pascal_v3.dll",
        'V4': BUILD_DIR / "flash_attention_pascal_optimized_v4.dll",
    }

    available = {}

    for version, path in dlls.items():
        exists = path.exists()
        available[version] = exists
        status = "[OK]" if exists else "[MISSING]"
        print(f"  {status} {version}: {path.name}")

    print()
    return available


# =============================================================================
# MAIN
# =============================================================================

def run_all_tests():
    """Executar todos os testes e coletar resultados."""
    tracker = TestResultTracker()

    # Header
    print("=" * 70)
    print("FLASH ATTENTION V1/V2/V3/V4 - SUITE COMPLETA DE TESTES")
    print("=" * 70)
    print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Build Dir: {BUILD_DIR}")
    print()

    # Check DLLs
    dlls_available = check_dlls()

    if not any(dlls_available.values()):
        print("[ERRO] Nenhuma DLL encontrada!")
        print("Compile as DLLs em build/ para executar os testes.")
        return tracker

    print(f"DLLs disponiveis: {', '.join([k for k, v in dlls_available.items() if v])}")
    print()

    # Descobrir testes
    test_loader = unittest.TestLoader()
    test_suite = unittest.TestSuite()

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

    # Executar testes
    print("=" * 70)
    print("EXECUTANDO TESTES")
    print("=" * 70)
    print()

    # Custom runner
    result = CustomTestResult(tracker)

    try:
        test_suite.run(result)
    except Exception as e:
        print(f"[ERRO] Execucao interrompida: {e}")
        tracker.add_error("Test Suite", str(e))

    # Resumo
    tracker.print_summary()

    return tracker


def main():
    """Main entry point."""
    tracker = run_all_tests()

    # Escrever relatório
    report_path = TEST_DIR / "test_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("RELATORIO DE TESTES - FLASH ATTENTION\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total testes: {tracker.total_run}\n")
        f.write(f"Pass: {tracker.pass_count}\n")
        f.write(f"Fail: {tracker.fail_count}\n")
        f.write(f"Skip: {tracker.skip_count}\n")
        f.write(f"Error: {tracker.error_count}\n")
        f.write(f"Pass rate: {tracker.pass_rate * 100:.1f}%\n")
        f.write(f"Success: {tracker.is_success()}\n")

    print(f"\nRelatorio salvo em: {report_path}")

    # Return code
    return 0 if tracker.is_success() else 1


if __name__ == '__main__':
    sys.exit(main())
