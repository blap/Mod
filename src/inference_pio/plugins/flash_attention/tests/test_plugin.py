#!/usr/bin/env python3
"""Testes para o plugin FlashAttention IPlugin."""

import unittest
from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin


class TestFlashAttentionPlugin(unittest.TestCase):
    """Testes para FlashAttentionPlugin."""

    def setUp(self):
        """Configurar teste."""
        self.plugin = FlashAttentionPlugin()
        # Configurar dimensões menores para testes
        self.batch_size = 1
        self.num_heads = 2
        self.seq_len = 8
        self.head_dim = 16
        self.size = self.batch_size * self.num_heads * self.seq_len * self.head_dim
        self.Q = [0.01 * i for i in range(self.size)]
        self.K = [0.01 * i for i in range(self.size)]
        self.V = [0.01 * i for i in range(self.size)]

    def tearDown(self):
        """Limpar após teste."""
        if self.plugin.is_initialized:
            self.plugin.cleanup()

    def test_plugin_created(self):
        """Testar se plugin foi criado."""
        self.assertIsNotNone(self.plugin)

    def test_plugin_is_iplugin(self):
        """Testar se plugin implementa IPlugin."""
        from inference_pio.plugins.base.interface import IPlugin
        self.assertIsInstance(self.plugin, IPlugin)

    def test_initialize_default(self):
        """Testar inicialização padrão."""
        result = self.plugin.initialize()
        self.assertTrue(result)
        self.assertTrue(self.plugin.is_initialized)

    def test_initialize_v1(self):
        """Testar inicialização com V1."""
        result = self.plugin.initialize("v1")
        self.assertTrue(result)
        self.assertEqual(self.plugin.version, "v1")

    def test_initialize_v2(self):
        """Testar inicialização com V2."""
        result = self.plugin.initialize("v2")
        self.assertTrue(result)
        self.assertEqual(self.plugin.version, "v2")

    def test_initialize_v3(self):
        """Testar inicialização com V3."""
        result = self.plugin.initialize("v3")
        self.assertTrue(result)
        self.assertEqual(self.plugin.version, "v3")

    def test_initialize_auto(self):
        """Testar inicialização com auto."""
        result = self.plugin.initialize("auto")
        self.assertTrue(result)
        self.assertIn(self.plugin.version, ["auto", "v1", "v2", "v3", "v4", "pascal"])

    def test_get_device_info(self):
        """Testar obtenção de informações do dispositivo."""
        self.plugin.initialize()
        info = self.plugin.get_device_info()

        self.assertIsInstance(info, dict)
        self.assertIn("device", info)
        self.assertIn("version", info)
        self.assertIn("has_cuda", info)
        self.assertIn("backend", info)
        self.assertIn("description", info)

    def test_device_info_has_cuda_flag(self):
        """Testar se has_cuda reflete disponibilidade da DLL."""
        self.plugin.initialize()
        info = self.plugin.get_device_info()
        self.assertEqual(info["has_cuda"], self.plugin.has_cuda)

    def test_forward_basic(self):
        """Testar forward básico."""
        self.plugin.initialize("v2")

        output = self.plugin.forward(
            self.Q, self.K, self.V,
            causal=False,
            batch_size=self.batch_size,
            num_heads=self.num_heads,
            seq_len=self.seq_len,
            head_dim=self.head_dim
        )

        self.assertIsNotNone(output)
        self.assertEqual(len(output), self.size)

    def test_forward_causal(self):
        """Testar forward com máscara causal."""
        self.plugin.initialize("v2")

        output = self.plugin.forward(
            self.Q, self.K, self.V,
            causal=True,
            batch_size=self.batch_size,
            num_heads=self.num_heads,
            seq_len=self.seq_len,
            head_dim=self.head_dim
        )

        self.assertIsNotNone(output)
        self.assertEqual(len(output), self.size)

    def test_forward_with_custom_dimensions(self):
        """Testar forward com dimensões customizadas."""
        self.plugin.initialize("v2")

        batch_size = 2
        num_heads = 4
        seq_len = 16
        head_dim = 32

        size = batch_size * num_heads * seq_len * head_dim
        Q = [0.001 * i for i in range(size)]
        K = [0.001 * i for i in range(size)]
        V = [0.001 * i for i in range(size)]

        output = self.plugin.forward(
            Q, K, V,
            batch_size=batch_size,
            num_heads=num_heads,
            seq_len=seq_len,
            head_dim=head_dim
        )

        self.assertIsNotNone(output)
        self.assertEqual(len(output), size)

    def test_backward_basic(self):
        """Testar backward básico."""
        self.plugin.initialize("v2")

        O = self.plugin.forward(
            self.Q, self.K, self.V,
            causal=False,
            batch_size=self.batch_size,
            num_heads=self.num_heads,
            seq_len=self.seq_len,
            head_dim=self.head_dim
        )
        dO = [0.01] * len(O)

        dQ, dK, dV = self.plugin.backward(
            self.Q, self.K, self.V, O, dO,
            causal=False,
            batch_size=self.batch_size,
            num_heads=self.num_heads,
            seq_len=self.seq_len,
            head_dim=self.head_dim
        )

        self.assertIsNotNone(dQ)
        self.assertIsNotNone(dK)
        self.assertIsNotNone(dV)
        self.assertEqual(len(dQ), self.size)
        self.assertEqual(len(dK), self.size)
        self.assertEqual(len(dV), self.size)

    def test_backward_causal(self):
        """Testar backward com máscara causal."""
        self.plugin.initialize("v2")

        O = self.plugin.forward(
            self.Q, self.K, self.V,
            causal=True,
            batch_size=self.batch_size,
            num_heads=self.num_heads,
            seq_len=self.seq_len,
            head_dim=self.head_dim
        )
        dO = [0.01] * len(O)

        dQ, dK, dV = self.plugin.backward(
            self.Q, self.K, self.V, O, dO,
            causal=True,
            batch_size=self.batch_size,
            num_heads=self.num_heads,
            seq_len=self.seq_len,
            head_dim=self.head_dim
        )

        self.assertIsNotNone(dQ)
        self.assertIsNotNone(dK)
        self.assertIsNotNone(dV)
        self.assertEqual(len(dQ), self.size)

    def test_set_dimensions(self):
        """Testar configuração de dimensões."""
        self.plugin.initialize()

        self.plugin.set_dimensions(
            batch_size=2,
            num_heads=4,
            seq_len=32,
            head_dim=64
        )

        self.assertEqual(self.plugin._batch_size, 2)
        self.assertEqual(self.plugin._num_heads, 4)
        self.assertEqual(self.plugin._seq_len, 32)
        self.assertEqual(self.plugin._head_dim, 64)

    def test_set_dimensions_invalid(self):
        """Testar configuração de dimensões inválidas."""
        self.plugin.initialize()

        with self.assertRaises(ValueError):
            self.plugin.set_dimensions(batch_size=0, num_heads=4, seq_len=32, head_dim=64)

        with self.assertRaises(ValueError):
            self.plugin.set_dimensions(batch_size=1, num_heads=-1, seq_len=32, head_dim=64)

    def test_forward_not_initialized(self):
        """Testar forward sem inicialização."""
        with self.assertRaises(RuntimeError):
            self.plugin.forward(self.Q, self.K, self.V)

    def test_backward_not_initialized(self):
        """Testar backward sem inicialização."""
        dO = [0.01] * 64

        with self.assertRaises(RuntimeError):
            self.plugin.backward(self.Q, self.K, self.V, self.Q, dO)

    def test_forward_size_mismatch(self):
        """Testar forward com tamanho incompatível."""
        self.plugin.initialize("v2")
        self.plugin.set_dimensions(1, 2, 4, 8)

        Q = [0.1] * 100  # Tamanho errado
        K = [0.1] * 64
        V = [0.1] * 64

        with self.assertRaises(ValueError):
            self.plugin.forward(Q, K, V)

    def test_cleanup(self):
        """Testar cleanup."""
        self.plugin.initialize()
        self.plugin.cleanup()

        self.assertFalse(self.plugin.is_initialized)
        self.assertIsNone(self.plugin.version)

    def test_cleanup_idempotent(self):
        """Testar que cleanup é idempotente."""
        self.plugin.initialize()
        self.plugin.cleanup()
        self.plugin.cleanup()  # Não deve levantar exceção

    def test_has_cuda_property(self):
        """Testar propriedade has_cuda."""
        self.plugin.initialize()
        self.assertIsInstance(self.plugin.has_cuda, bool)


if __name__ == '__main__':
    unittest.main()
