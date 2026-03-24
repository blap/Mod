"""Script para executar testes e capturar output completo."""
import sys
import unittest
import os
from pathlib import Path

# Adicionar paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(Path(__file__).parent))

# Importar módulos de teste
import test_correctness_v1_v2_v3_v4
import test_equivalence
import test_edge_cases
import test_optimizations

# Configurar loader
loader = unittest.TestLoader()
suite = unittest.TestSuite()

# Adicionar todos os testes
suite.addTests(loader.loadTestsFromModule(test_correctness_v1_v2_v3_v4))
suite.addTests(loader.loadTestsFromModule(test_equivalence))
suite.addTests(loader.loadTestsFromModule(test_edge_cases))
suite.addTests(loader.loadTestsFromModule(test_optimizations))

print(f"Total de testes descobertos: {suite.countTestCases()}")
print("=" * 70)

# Executar testes com stream UTF-8
runner = unittest.TextTestRunner(
    verbosity=2,
    failfast=False,
    buffer=False,
)

result = runner.run(suite)

# Imprimir resumo
print()
print("=" * 70)
print("RESUMO FINAL")
print("=" * 70)
print(f"Ran {result.testsRun} tests")
print(f"Total: {result.testsRun}")
pass_count = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
print(f"Pass: {pass_count}")
print(f"Fail: {len(result.failures)}")
print(f"Error: {len(result.errors)}")
print(f"Skip: {len(result.skipped)}")
print()

if result.wasSuccessful():
    print("OK")
else:
    print("FAILED")
    
# Lista detalhada
if result.failures:
    print()
    print("FALHAS:")
    for test, traceback in result.failures:
        print(f"  - {test}")

if result.errors:
    print()
    print("ERROS:")
    for test, traceback in result.errors:
        print(f"  - {test}")

if result.skipped:
    print()
    print("SKIP:")
    for test, reason in result.skipped:
        print(f"  - {test}: {reason}")

# Calcular porcentagem
total = result.testsRun
passed = pass_count
percentage = (passed / total * 100) if total > 0 else 0
print()
print(f"Porcentagem de sucesso: {percentage:.1f}% ({passed}/{total})")

# Exit code
sys.exit(0 if result.wasSuccessful() else 1)
