#!/usr/bin/env python3
"""
Testes Consolidados do Modelo Qwen3-VL-2B

Este script consolida todos os testes básicos do modelo.
"""

from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.core.engine.backend import Tensor
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


class TestBasic(unittest.TestCase):
    """Testes básicos do modelo."""

    def test_config_creation(self):
        """Testar criação de config."""
        config = Qwen3VL2BConfig()
        self.assertEqual(config.vocab_size, 151936)
        self.assertEqual(config.hidden_size, 2048)
        self.assertEqual(config.num_hidden_layers, 28)

    def test_model_creation(self):
        """Testar criação de modelo."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        self.assertIsNotNone(model)

    def test_tensor_operations(self):
        """Testar operações de tensor."""
        t = Tensor([2, 3], device="cpu")
        t.fill(1.0)
        self.assertEqual(t.shape, (2, 3))

    def test_cuda_availability(self):
        """Testar disponibilidade de CUDA."""
        from inference_pio.core.engine.backend import HAS_CUDA

        self.assertIsInstance(HAS_CUDA, bool)


class TestLayers(unittest.TestCase):
    """Testes de camadas."""

    def test_single_layer(self):
        """Testar uma camada."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        self.assertIsNotNone(model.layers)
        self.assertGreater(len(model.layers), 0)

    def test_multiple_layers(self):
        """Testar múltiplas camadas."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        self.assertEqual(len(model.layers), config.num_hidden_layers)


class TestAttention(unittest.TestCase):
    """Testes de attention."""

    def test_attention_exists(self):
        """Testar se attention existe."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)
        # Verificar se a primeira camada tem attention
        layer = model.layers[0]
        self.assertIsNotNone(layer)


class TestIntegration(unittest.TestCase):
    """Testes de integração."""

    def test_pipeline_creation(self):
        """Testar criação de pipeline."""
        # Testar sem modelo real (apenas estrutura)
        from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

        self.assertIsNotNone(Qwen3VLInferencePipeline)

    def test_full_model_structure(self):
        """Testar estrutura completa do modelo."""
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

        # Verificar componentes principais
        self.assertIsNotNone(model.embed_tokens)
        self.assertIsNotNone(model.layers)
        self.assertIsNotNone(model.norm)
        self.assertIsNotNone(model.lm_head)


class TestPerformance(unittest.TestCase):
    """Testes de performance básica."""

    def test_model_init_time(self):
        """Testar tempo de inicialização."""
        import time

        start = time.time()
        config = Qwen3VL2BConfig()
        _model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)  # noqa: F841
        elapsed = time.time() - start

        # Deve inicializar em menos de 5 segundos (sem pesos)
        self.assertLess(elapsed, 5.0)


if __name__ == "__main__":
    unittest.main()
