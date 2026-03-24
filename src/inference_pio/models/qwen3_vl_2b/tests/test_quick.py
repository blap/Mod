#!/usr/bin/env python3
"""
Testes Rápidos e Atualizados do Modelo Qwen3-VL-2B

Testes essenciais para validação rápida do modelo.
"""

from inference_pio.models.qwen3_vl_2b.inference_pipeline import Qwen3VLInferencePipeline
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.core.engine.backend import HAS_CUDA
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


class TestQuickConfig(unittest.TestCase):
    """Testes rápidos de configuração."""

    def test_config_creation(self):
        """Testar criação de config."""
        config = Qwen3VL2BConfig()
        self.assertEqual(config.vocab_size, 151936)
        self.assertEqual(config.hidden_size, 2048)
        self.assertEqual(config.num_hidden_layers, 28)
        print("[OK] Config: vocab_size=151936, hidden_size=2048, layers=28")

    def test_config_defaults(self):
        """Testar valores padrão."""
        config = Qwen3VL2BConfig()
        self.assertGreater(config.vocab_size, 0)
        self.assertGreater(config.hidden_size, 0)
        print("[OK] Config defaults: OK")


class TestQuickAPI(unittest.TestCase):
    """Testes rápidos de API."""

    def test_pipeline_exists(self):
        """Testar se pipeline existe."""
        self.assertIsNotNone(Qwen3VLInferencePipeline)
        print("[OK] Qwen3VLInferencePipeline: OK")

    def test_cuda_available(self):
        """Testar disponibilidade de CUDA."""
        self.assertIsInstance(HAS_CUDA, bool)
        print(f"[OK] CUDA: HAS_CUDA={HAS_CUDA}")


class TestQuickBackend(unittest.TestCase):
    """Testes rápidos de backend."""

    def test_backend_import(self):
        """Testar import do backend."""
        from inference_pio.core.engine.backend import Module, Tensor

        self.assertIsNotNone(Tensor)
        self.assertIsNotNone(Module)
        print("[OK] Backend: Tensor, Module OK")

    def test_cpp_tensor_ops(self):
        """Testar ops de tensor C++."""
        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import ones, zeros

        self.assertIsNotNone(zeros)
        self.assertIsNotNone(ones)
        print("[OK] C++ Tensor Ops: zeros, ones OK")


def run_quick_tests():
    """Executar testes rápidos."""
    print("\n" + "=" * 70)
    print("TESTES RÁPIDOS - QWEN3-VL-2B")
    print("=" * 70)
    print(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"CUDA Available: {HAS_CUDA}")
    print("=" * 70 + "\n")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestQuickConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestQuickAPI))
    suite.addTests(loader.loadTestsFromTestCase(TestQuickBackend))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Relatório
    print("\n" + "=" * 70)
    print("RELATORIO DE TESTES RAPIDOS")
    print("=" * 70)
    print(f"Total: {result.testsRun}")
    print(f"[OK] Sucessos: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"[FAIL] Falhas: {len(result.failures)}")
    print(f"[ERROR] Erros: {len(result.errors)}")
    print("=" * 70)

    # Salvar relatório
    report_file = os.path.join(os.path.dirname(__file__), "test_quick_results.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("RELATÓRIO DE TESTES RÁPIDOS - QWEN3-VL-2B\n")
        f.write("=" * 70 + "\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"CUDA Available: {HAS_CUDA}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total: {result.testsRun}\n")
        f.write(f"Sucessos: {result.testsRun - len(result.failures) - len(result.errors)}\n")
        f.write(f"Falhas: {len(result.failures)}\n")
        f.write(f"Erros: {len(result.errors)}\n")
        f.write("=" * 70 + "\n")

        if result.wasSuccessful():
            f.write("\n[OK] TODOS OS TESTES PASSARAM!\n")

    print(f"\nRelatório salvo em: {report_file}")

    return result


if __name__ == "__main__":
    result = run_quick_tests()
    sys.exit(0 if result.wasSuccessful() else 1)
