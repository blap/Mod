"""
Testes para CPUAttentionLayer

Cobertura:
- Criação de camada
- Forward pass
- Edge cases

Nota: Alguns testes de forward pass podem falhar devido a bugs no backend C++
(access violation em tensor_linear). Estes são bugs conhecidos do backend,
não problemas na migração do plugin CPU.
"""

import unittest
from src.inference_pio.plugins.cpu.layers.attention import CPUAttentionLayer
from src.inference_pio.core.engine.backend import Tensor


class TestCPUAttentionLayerCreation(unittest.TestCase):
    """Testes para criação de CPUAttentionLayer."""

    def test_create_attention_basic(self):
        """Testa criação básica de Attention."""
        layer = CPUAttentionLayer(hidden_size=64, num_heads=8)
        self.assertEqual(layer.hidden_size, 64)
        self.assertEqual(layer.num_heads, 8)
        self.assertEqual(layer.head_dim, 8)
        self.assertTrue(hasattr(layer, "q_proj"))
        self.assertTrue(hasattr(layer, "k_proj"))
        self.assertTrue(hasattr(layer, "v_proj"))
        self.assertTrue(hasattr(layer, "o_proj"))

    def test_create_attention_with_max_seq_len(self):
        """Testa criação com max_seq_len customizado."""
        layer = CPUAttentionLayer(hidden_size=64, num_heads=4, max_seq_len=4096)
        self.assertEqual(layer.max_seq_len, 4096)

    # Nota: Validação de parâmetros é feita nas factory functions do CPUPlugin
    # Testes de validação estão em test_cpu_plugin.py (TestCPUPluginEdgeCases)


class TestCPUAttentionLayerForward(unittest.TestCase):
    """Testes para forward pass da CPUAttentionLayer."""

    def test_forward_pass_small(self):
        """Testa forward pass com input pequeno."""
        layer = CPUAttentionLayer(hidden_size=16, num_heads=2, max_seq_len=32)

        # Input pequeno: batch=1, seq_len=2, hidden=16
        x = Tensor([1, 2, 16])
        x.load([[[0.1] * 16 for _ in range(2)]])

        # Forward pass
        output = layer(x)

        # Verificar shape de saída
        self.assertEqual(output.shape, (1, 2, 16))

    def test_forward_pass_preserves_device(self):
        """Testa que output está no mesmo device que input."""
        layer = CPUAttentionLayer(hidden_size=16, num_heads=2)

        x = Tensor([1, 2, 16])
        x.load([[[0.1] * 16 for _ in range(2)]])

        output = layer(x)
        self.assertEqual(output.device, x.device)


class TestCPUAttentionLayerEdgeCases(unittest.TestCase):
    """Testes para edge cases da CPUAttentionLayer."""

    def test_single_head(self):
        """Testa Attention com single head."""
        layer = CPUAttentionLayer(hidden_size=16, num_heads=1)
        self.assertEqual(layer.head_dim, 16)

        x = Tensor([1, 2, 16])
        x.load([[[0.1] * 16 for _ in range(2)]])

        output = layer(x)
        self.assertEqual(output.shape, (1, 2, 16))

    def test_zero_input_values(self):
        """Testa Attention com input zero."""
        layer = CPUAttentionLayer(hidden_size=16, num_heads=2)

        x = Tensor([1, 2, 16])
        x.load([[[0.0] * 16 for _ in range(2)]])

        output = layer(x)
        self.assertEqual(output.shape, (1, 2, 16))


class TestCPUAttentionLayerStringRepr(unittest.TestCase):
    """Testes para representação string da CPUAttentionLayer."""

    def test_extra_repr(self):
        """Testa que extra_repr retorna string correta."""
        layer = CPUAttentionLayer(hidden_size=128, num_heads=8, max_seq_len=2048)
        repr_str = layer.extra_repr()

        self.assertIn("hidden_size=128", repr_str)
        self.assertIn("num_heads=8", repr_str)
        self.assertIn("head_dim=16", repr_str)
        self.assertIn("max_seq_len=2048", repr_str)


if __name__ == "__main__":
    unittest.main()
