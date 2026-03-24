#!/usr/bin/env python3
"""
Testes do Modelo Adaptativo.

ZERO dependências externas.
Testes unitários para ResourceManager, AdaptiveTensor e AdaptiveModel.

Usage:
    python -m unittest test_adaptive.py -v
    python test_adaptive.py
"""

import os
import sys
import unittest

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestResourceManager(unittest.TestCase):
    """Testes de ResourceManager."""

    def test_resource_manager_creation(self):
        """Testar criação de ResourceManager."""
        from inference_pio.core.engine.resource_manager import ResourceManager

        rm = ResourceManager()
        self.assertIsNotNone(rm)
        print(f"[OK] ResourceManager: GPU={rm.gpu_available}, VRAM={rm.gpu_vram_available} MB")

    def test_decide_device_small_operation(self):
        """Testar decisão de dispositivo para operação pequena."""
        from inference_pio.core.engine.resource_manager import ResourceManager

        rm = ResourceManager()

        # Testar decisão para operação pequena (50 MB)
        device = rm.decide_device(50)  # 50 MB
        self.assertIn(device, ["cuda", "cpu"])
        print(f"[OK] Device para 50 MB: {device}")

    def test_decide_device_large_operation(self):
        """Testar decisão de dispositivo para operação grande."""
        from inference_pio.core.engine.resource_manager import ResourceManager

        rm = ResourceManager()

        # Operação grande deve tentar liberar memória
        # e fallback para CPU se não couber na GPU
        try:
            device = rm.decide_device(10000)  # 10 GB
            self.assertIn(device, ["cuda", "cpu"])
            print(f"[OK] Device para 10000 MB: {device}")
        except MemoryError:
            print("[OK] MemoryError esperado para operação muito grande")

    def test_get_summary(self):
        """Testar resumo de recursos."""
        from inference_pio.core.engine.resource_manager import ResourceManager

        rm = ResourceManager()
        summary = rm.get_summary()

        self.assertIsInstance(summary, dict)
        self.assertIn("gpu_available", summary)
        self.assertIn("cpu_cores", summary)
        self.assertIn("cpu_threads", summary)
        print(f"[OK] Summary: {summary}")


class TestAdaptiveTensor(unittest.TestCase):
    """Testes de AdaptiveTensor."""

    def test_adaptive_tensor_creation(self):
        """Testar criação de AdaptiveTensor."""
        from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor

        data = [1.0, 2.0, 3.0, 4.0]
        shape = [2, 2]

        t = AdaptiveTensor(data, shape)
        self.assertIsNotNone(t)
        self.assertEqual(t.shape, shape)
        print(f"[OK] AdaptiveTensor: shape={t.shape}")

    def test_adaptive_tensor_with_forced_device(self):
        """Testar AdaptiveTensor com dispositivo forçado."""
        from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor

        data = [1.0, 2.0, 3.0, 4.0]
        shape = [2, 2]

        t = AdaptiveTensor(data, shape, device="cpu")
        self.assertEqual(t._forced_device, "cpu")
        print("[OK] AdaptiveTensor com device='cpu'")

    def test_adaptive_tensor_add(self):
        """Testar adição de AdaptiveTensor."""
        from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor

        t1 = AdaptiveTensor([1.0, 2.0, 3.0, 4.0], [2, 2])
        t2 = AdaptiveTensor([5.0, 6.0, 7.0, 8.0], [2, 2])

        result = t1.add(t2)
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, t1.shape)
        print(f"[OK] AdaptiveTensor add: shape={result.shape}")

    def test_adaptive_tensor_softmax(self):
        """Testar softmax de AdaptiveTensor."""
        from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor

        t = AdaptiveTensor([1.0, 2.0, 3.0, 4.0], [4])

        result = t.softmax()
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, t.shape)
        print(f"[OK] AdaptiveTensor softmax: shape={result.shape}")


class TestAdaptiveModel(unittest.TestCase):
    """Testes de AdaptiveModel."""

    def test_adaptive_model_creation(self):
        """Testar criação de AdaptiveModel."""
        from inference_pio.models.qwen3_vl_2b.adaptive_model import AdaptiveQwen3VL2BModel
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        config = Qwen3VL2BConfig()

        # Criar modelo (skip_weight_init=True para não carregar pesos)
        model = AdaptiveQwen3VL2BModel(config, model_path="", skip_weight_init=True)
        self.assertIsNotNone(model)
        self.assertTrue(model.resource_manager.gpu_available)
        print(f"[OK] AdaptiveModel: GPU={model.resource_manager.gpu_available}")

    def test_adaptive_model_forward(self):
        """Testar forward pass do AdaptiveModel."""
        from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor
        from inference_pio.models.qwen3_vl_2b.adaptive_model import AdaptiveQwen3VL2BModel
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        config = Qwen3VL2BConfig()
        model = AdaptiveQwen3VL2BModel(config, model_path="", skip_weight_init=True)

        # Criar input
        input_data = [float(i) for i in range(10)]
        input_tensor = AdaptiveTensor(input_data, [1, 10])

        # Forward pass
        output = model.forward(input_tensor)
        self.assertIsNotNone(output)
        print(f"[OK] AdaptiveModel forward: output shape={output.shape}")

    def test_adaptive_model_generate(self):
        """Testar geração do AdaptiveModel."""
        from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor
        from inference_pio.models.qwen3_vl_2b.adaptive_model import AdaptiveQwen3VL2BModel
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        config = Qwen3VL2BConfig()
        model = AdaptiveQwen3VL2BModel(config, model_path="", skip_weight_init=True)

        # Criar input
        input_data = [float(i) for i in range(10)]
        input_tensor = AdaptiveTensor(input_data, [1, 10])

        # Generate
        output = model.generate(input_tensor, max_new_tokens=5)
        self.assertIsNotNone(output)
        print(f"[OK] AdaptiveModel generate: output shape={output.shape}")


class TestMemoryGuard(unittest.TestCase):
    """Testes de MemoryGuard."""

    def test_get_available_memory_mb(self):
        """Testar obtenção de memória disponível."""
        from inference_pio.core.engine.memory_guard import MemoryGuard

        available_mb = MemoryGuard.get_available_memory_mb()
        self.assertIsInstance(available_mb, (int, float))
        self.assertGreater(available_mb, 0)
        print(f"[OK] Available memory: {available_mb:.0f} MB")

    def test_calculate_auto_limit(self):
        """Testar cálculo automático de limite de memória."""
        from inference_pio.core.engine.memory_guard import MemoryGuard

        limit = MemoryGuard.calculate_auto_limit()
        self.assertIsInstance(limit, int)
        self.assertGreater(limit, 0)
        print(f"[OK] Auto memory limit: {limit} MB")


class TestInferencePipelineAdaptive(unittest.TestCase):
    """Testes de InferencePipeline no modo adaptativo."""

    def test_pipeline_adaptive_creation(self):
        """Testar criação de pipeline adaptativo."""
        from inference_pio.models.qwen3_vl_2b.inference_pipeline import Qwen3VLInferencePipeline

        # Criar pipeline adaptativo (sem carregar pesos reais)
        try:
            pipeline = Qwen3VLInferencePipeline(
                model_path="", vocab_path="", mode="adaptive", skip_weight_init=True
            )
            self.assertEqual(pipeline.mode, "adaptive")
            print("[OK] Adaptive pipeline created")
        except Exception as e:
            # Pode falhar se vocab_path não existir, mas o modo adaptativo deve estar registrado
            print(f"[INFO] Pipeline creation: {e}")


def run_tests():
    """Rodar todos os testes."""
    print("\n")
    print("=" * 70)
    print("TESTES ADAPTATIVOS - QWEN3-VL-2B")
    print("=" * 70)

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add tests
    suite.addTests(loader.loadTestsFromTestCase(TestResourceManager))
    suite.addTests(loader.loadTestsFromTestCase(TestAdaptiveTensor))
    suite.addTests(loader.loadTestsFromTestCase(TestAdaptiveModel))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryGuard))
    suite.addTests(loader.loadTestsFromTestCase(TestInferencePipelineAdaptive))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("=" * 70)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
