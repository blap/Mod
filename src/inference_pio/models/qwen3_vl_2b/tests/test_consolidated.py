#!/usr/bin/env python3
"""
Testes Consolidados e Atualizados do Modelo Qwen3-VL-2B

Este script consolida todos os testes essenciais do modelo qwen3_vl_2b.
Categorias: config, model, inference, api, layers, integration, performance
"""

from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.core.engine.backend import HAS_CUDA, Tensor
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


class TestConfig(unittest.TestCase):
    """Testes de configuração."""

    def test_config_creation(self):
        """Testar criação de config."""
        config = Qwen3VL2BConfig()
        self.assertEqual(config.vocab_size, 151936)
        self.assertEqual(config.hidden_size, 2048)
        self.assertEqual(config.num_hidden_layers, 28)
        print("OK Config creation OK")

    def test_config_defaults(self):
        """Testar valores padrão da config."""
        config = Qwen3VL2BConfig()
        self.assertGreater(config.vocab_size, 0)
        self.assertGreater(config.hidden_size, 0)
        self.assertGreater(config.num_hidden_layers, 0)
        print("OK Config defaults OK")


class TestModel(unittest.TestCase):
    """Testes do modelo."""

    def test_model_creation(self):
        """Testar criação de modelo."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        self.assertIsNotNone(model)
        self.assertIsNotNone(model.embed_tokens)
        self.assertIsNotNone(model.layers)
        self.assertIsNotNone(model.norm)
        self.assertIsNotNone(model.lm_head)
        print("OK Model creation OK")

    def test_model_structure(self):
        """Testar estrutura do modelo."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

        # Verificar número de camadas
        self.assertEqual(len(model.layers), config.num_hidden_layers)
        print(f"OK Model structure OK ({len(model.layers)} layers)")

    def test_model_init_time(self):
        """Testar tempo de inicialização."""
        start = time.time()
        config = Qwen3VL2BConfig()
        _model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)  # noqa: F841
        elapsed = time.time() - start

        # Deve inicializar em menos de 60 segundos (sem pesos)
        self.assertLess(elapsed, 60.0)
        print(f"OK Model init time OK ({elapsed:.2f}s)")


class TestInference(unittest.TestCase):
    """Testes de inferência."""

    def test_forward_pass(self):
        """Testar forward pass básico."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

        input_ids = Tensor([1, 10], device="cpu")
        input_ids.load([float(i) for i in range(10)])

        output = model.forward(input_ids)
        self.assertIsNotNone(output)
        print("OK Forward pass OK")

    def test_tensor_operations(self):
        """Testar operações de tensor."""
        t = Tensor([2, 3], device="cpu")
        t.fill(1.0)
        self.assertEqual(t.shape, (2, 3))
        print("OK Tensor operations OK")


class TestAPI(unittest.TestCase):
    """Testes da API."""

    def test_pipeline_creation(self):
        """Testar criação de pipeline."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

        self.assertIsNotNone(Qwen3VLInferencePipeline)
        print("OK Pipeline creation OK")

    def test_pipeline_structure(self):
        """Testar estrutura da pipeline."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

        # Verificar se a classe existe e tem métodos básicos
        self.assertTrue(hasattr(Qwen3VLInferencePipeline, "__init__"))
        self.assertTrue(hasattr(Qwen3VLInferencePipeline, "__call__"))
        print("OK Pipeline structure OK")


class TestLayers(unittest.TestCase):
    """Testes de camadas."""

    def test_single_layer(self):
        """Testar uma camada."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        self.assertGreater(len(model.layers), 0)
        print("OK Single layer OK")

    def test_multiple_layers(self):
        """Testar múltiplas camadas."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        self.assertEqual(len(model.layers), config.num_hidden_layers)
        print(f"OK Multiple layers OK ({len(model.layers)} layers)")


class TestIntegration(unittest.TestCase):
    """Testes de integração."""

    def test_full_model_structure(self):
        """Testar estrutura completa do modelo."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

        # Verificar componentes principais
        self.assertIsNotNone(model.embed_tokens)
        self.assertIsNotNone(model.layers)
        self.assertIsNotNone(model.norm)
        self.assertIsNotNone(model.lm_head)
        print("OK Full model structure OK")


class TestPerformance(unittest.TestCase):
    """Testes de performance básica."""

    def test_cuda_availability(self):
        """Testar disponibilidade de CUDA."""
        self.assertIsInstance(HAS_CUDA, bool)
        print(f"OK CUDA availability OK (HAS_CUDA={HAS_CUDA})")


def run_all_tests():
    """Executar todos os testes e gerar relatório."""
    print("\n" + "=" * 70)
    print("TESTES CONSOLIDADOS - QWEN3-VL-2B")
    print("=" * 70)
    print(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"CUDA Available: {HAS_CUDA}")
    print("=" * 70 + "\n")

    # Criar suite de testes
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar todos os testes
    suite.addTests(loader.loadTestsFromTestCase(TestConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestModel))
    suite.addTests(loader.loadTestsFromTestCase(TestInference))
    suite.addTests(loader.loadTestsFromTestCase(TestAPI))
    suite.addTests(loader.loadTestsFromTestCase(TestLayers))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformance))

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Gerar relatório
    print("\n" + "=" * 70)
    print("RELATÓRIO DE TESTES")
    print("=" * 70)
    print(f"Total de testes: {result.testsRun}")
    print(f"Sucessos: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    print("=" * 70)

    if result.failures:
        print("\nFALHAS:")
        for test, traceback in result.failures:
            print(f"  ✗ {test}")

    if result.errors:
        print("\nERROS:")
        for test, traceback in result.errors:
            print(f"  ✗ {test}")

    # Salvar relatório
    report_file = os.path.join(os.path.dirname(__file__), "test_consolidated_results.txt")
    with open(report_file, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("RELATÓRIO DE TESTES - QWEN3-VL-2B\n")
        f.write("=" * 70 + "\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"CUDA Available: {HAS_CUDA}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total de testes: {result.testsRun}\n")
        f.write(f"Sucessos: {result.testsRun - len(result.failures) - len(result.errors)}\n")
        f.write(f"Falhas: {len(result.failures)}\n")
        f.write(f"Erros: {len(result.errors)}\n")

        if result.failures:
            f.write("\nFALHAS:\n")
            for test, traceback in result.failures:
                f.write(f"  {test}\n")

        if result.errors:
            f.write("\nERROS:\n")
            for test, traceback in result.errors:
                f.write(f"  {test}\n")

    print(f"\nRelatório salvo em: {report_file}")

    return result


if __name__ == "__main__":
    result = run_all_tests()

    # Exit code baseado no resultado
    sys.exit(0 if result.wasSuccessful() else 1)
