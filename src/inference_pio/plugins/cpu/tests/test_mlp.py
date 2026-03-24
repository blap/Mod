"""
Testes para CPUMlpLayer

Cobertura:
- Criação de camada
- Forward pass com diferentes ativações
- Edge cases

Nota: Alguns testes de forward pass podem falhar devido a bugs no backend C++
(access violation em tensor_linear). Estes são bugs conhecidos do backend,
não problemas na migração do plugin CPU.
"""

import unittest
from src.inference_pio.plugins.cpu.layers.mlp import CPUMlpLayer
from src.inference_pio.core.engine.backend import Tensor


class TestCPUMlpLayerCreation(unittest.TestCase):
    """Testes para criação de CPUMlpLayer."""

    def test_create_mlp_with_silu(self):
        """Testa criação de MLP com SiLU."""
        layer = CPUMlpLayer(hidden_size=64, intermediate_size=256, hidden_activation="silu")
        self.assertEqual(layer.hidden_size, 64)
        self.assertEqual(layer.intermediate_size, 256)
        self.assertEqual(layer.hidden_activation, "silu")
        self.assertTrue(hasattr(layer, "fc1"))
        self.assertTrue(hasattr(layer, "fc2"))

    def test_create_mlp_with_gelu(self):
        """Testa criação de MLP com GELU."""
        layer = CPUMlpLayer(hidden_size=64, intermediate_size=256, hidden_activation="gelu")
        self.assertEqual(layer.hidden_activation, "gelu")
        self.assertTrue(hasattr(layer, "fc1"))
        self.assertTrue(hasattr(layer, "fc2"))

    def test_create_mlp_with_swiglu(self):
        """Testa criação de MLP com SwiGLU."""
        layer = CPUMlpLayer(hidden_size=64, intermediate_size=256, hidden_activation="swiglu")
        self.assertEqual(layer.hidden_activation, "swiglu")
        self.assertTrue(hasattr(layer, "gate_proj"))
        self.assertTrue(hasattr(layer, "up_proj"))
        self.assertTrue(hasattr(layer, "fc2"))

    # Nota: Validação de parâmetros é feita nas factory functions do CPUPlugin
    # Testes de validação estão em test_cpu_plugin.py (TestCPUPluginEdgeCases)


class TestCPUMlpLayerForward(unittest.TestCase):
    """Testes para forward pass do CPUMlpLayer."""

    def test_forward_pass_gelu_small(self):
        """Testa forward pass com GELU (input pequeno)."""
        layer = CPUMlpLayer(hidden_size=16, intermediate_size=32, hidden_activation="gelu")

        x = Tensor([1, 16])
        x.load([[0.1] * 16])

        output = layer(x)
        self.assertEqual(output.shape, (1, 16))

    def test_forward_pass_swiglu_small(self):
        """Testa forward pass com SwiGLU (input pequeno)."""
        layer = CPUMlpLayer(hidden_size=16, intermediate_size=32, hidden_activation="swiglu")

        x = Tensor([1, 16])
        x.load([[0.1] * 16])

        output = layer(x)
        self.assertEqual(output.shape, (1, 16))

    def test_forward_pass_preserves_device(self):
        """Testa que output está no mesmo device que input."""
        layer = CPUMlpLayer(hidden_size=16, intermediate_size=32, hidden_activation="gelu")

        x = Tensor([1, 16])
        x.load([[0.1] * 16])

        output = layer(x)
        self.assertEqual(output.device, x.device)


class TestCPUMlpLayerEdgeCases(unittest.TestCase):
    """Testes para edge cases do CPUMlpLayer."""

    def test_small_hidden_size(self):
        """Testa MLP com hidden size pequeno."""
        layer = CPUMlpLayer(hidden_size=8, intermediate_size=32, hidden_activation="silu")

        x = Tensor([1, 8])
        x.load([[0.1] * 8])

        output = layer(x)
        self.assertEqual(output.shape, (1, 8))

    def test_zero_input_values(self):
        """Testa MLP com input zero."""
        layer = CPUMlpLayer(hidden_size=16, intermediate_size=32, hidden_activation="gelu")

        x = Tensor([1, 16])
        x.load([[0.0] * 16])

        output = layer(x)
        self.assertEqual(output.shape, (1, 16))

    def test_negative_input_values(self):
        """Testa MLP com input negativo."""
        layer = CPUMlpLayer(hidden_size=16, intermediate_size=32, hidden_activation="gelu")

        x = Tensor([1, 16])
        x.load([[-0.1] * 16])

        output = layer(x)
        self.assertEqual(output.shape, (1, 16))


class TestCPUMlpLayerStringRepr(unittest.TestCase):
    """Testes para representação string do CPUMlpLayer."""

    def test_extra_repr(self):
        """Testa que extra_repr retorna string correta."""
        layer = CPUMlpLayer(hidden_size=512, intermediate_size=2048, hidden_activation="gelu")
        repr_str = layer.extra_repr()

        self.assertIn("hidden_size=512", repr_str)
        self.assertIn("intermediate_size=2048", repr_str)
        self.assertIn("activation=gelu", repr_str)


if __name__ == "__main__":
    unittest.main()
