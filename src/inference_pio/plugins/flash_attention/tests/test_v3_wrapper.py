#!/usr/bin/env python3
"""Testes para FlashAttention V3 Wrapper."""

import unittest
import math
from inference_pio.plugins.flash_attention.wrappers.v3_wrapper import FlashAttentionV3Wrapper


class TestFlashAttentionV3Wrapper(unittest.TestCase):
    """Testes para FlashAttentionV3Wrapper."""

    def setUp(self):
        """Configurar teste."""
        self.wrapper = FlashAttentionV3Wrapper()
        self.batch_size = 1
        self.num_heads = 2
        self.seq_len = 8
        self.head_dim = 16

        # Dados de teste com valores pequenos
        size = self.batch_size * self.num_heads * self.seq_len * self.head_dim
        self.Q = [0.01 * (i % 10) for i in range(size)]
        self.K = [0.01 * (i % 10) for i in range(size)]
        self.V = [0.01 * (i % 10) for i in range(size)]

    def test_wrapper_created(self):
        """Testar se wrapper foi criado."""
        self.assertIsNotNone(self.wrapper)

    def test_dll_loaded(self):
        """Testar se DLL foi carregada."""
        # DLL pode ou não estar disponível
        self.assertIsInstance(self.wrapper.is_available(), bool)

    def test_forward_basic(self):
        """Testar forward básico."""
        output = self.wrapper.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )

        self.assertIsNotNone(output)
        self.assertEqual(len(output), len(self.Q))

    def test_forward_causal(self):
        """Testar forward com máscara causal."""
        output = self.wrapper.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=True
        )

        self.assertIsNotNone(output)
        self.assertEqual(len(output), len(self.Q))

    def test_forward_causal_vs_non_causal(self):
        """Testar que causal e non-causal produzem outputs diferentes."""
        # Usar dados que produzam diferenças significativas
        size = self.batch_size * self.num_heads * self.seq_len * self.head_dim
        Q_test = [0.1 * (i % 5) for i in range(size)]
        K_test = [0.1 * (i % 5) for i in range(size)]
        V_test = [0.1 * (i % 5) for i in range(size)]

        output_causal = self.wrapper.forward(
            Q_test, K_test, V_test,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=True
        )

        output_non_causal = self.wrapper.forward(
            Q_test, K_test, V_test,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )

        # Verificar que outputs são diferentes (pelo menos alguns elementos)
        diff_count = sum(1 for a, b in zip(output_causal, output_non_causal) if abs(a - b) > 1e-6)
        self.assertGreater(diff_count, 0, "Outputs causal e non-causal devem diferir em pelo menos alguns elementos")

    def test_forward_all_elements_finite(self):
        """Testar se todos elementos do output são finitos."""
        output = self.wrapper.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )

        for val in output:
            self.assertTrue(math.isfinite(val), f"Valor não-finito encontrado: {val}")

    def test_forward_output_not_all_zero(self):
        """Testar que output não é todo zero."""
        output = self.wrapper.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )

        non_zero_count = sum(1 for v in output if abs(v) > 1e-10)
        self.assertGreater(non_zero_count, 0, "Output deve ter pelo menos alguns valores não-zero")

    def test_forward_different_inputs(self):
        """Testar forward com inputs diferentes."""
        size = self.batch_size * self.num_heads * self.seq_len * self.head_dim
        Q_diff = [0.02 * (i % 10) for i in range(size)]
        K_diff = [0.03 * (i % 10) for i in range(size)]
        V_diff = [0.04 * (i % 10) for i in range(size)]

        output1 = self.wrapper.forward(
            self.Q, self.K, self.V,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )

        output2 = self.wrapper.forward(
            Q_diff, K_diff, V_diff,
            self.batch_size, self.num_heads, self.seq_len, self.head_dim,
            causal=False
        )

        # Outputs devem ser diferentes
        self.assertNotEqual(output1, output2)

    def test_forward_larger_sequence(self):
        """Testar forward com sequência maior."""
        batch_size = 1
        num_heads = 4
        seq_len = 16
        head_dim = 32

        size = batch_size * num_heads * seq_len * head_dim
        Q = [0.001 * (i % 5) for i in range(size)]
        K = [0.001 * (i % 5) for i in range(size)]
        V = [0.001 * (i % 5) for i in range(size)]

        output = self.wrapper.forward(
            Q, K, V,
            batch_size, num_heads, seq_len, head_dim,
            causal=False
        )

        self.assertIsNotNone(output)
        self.assertEqual(len(output), size)

    def test_forward_batch_size_greater_than_one(self):
        """Testar forward com batch_size > 1."""
        batch_size = 2
        num_heads = 2
        seq_len = 8
        head_dim = 16

        size = batch_size * num_heads * seq_len * head_dim
        Q = [0.005 * (i % 8) for i in range(size)]
        K = [0.005 * (i % 8) for i in range(size)]
        V = [0.005 * (i % 8) for i in range(size)]

        output = self.wrapper.forward(
            Q, K, V,
            batch_size, num_heads, seq_len, head_dim,
            causal=False
        )

        self.assertIsNotNone(output)
        self.assertEqual(len(output), size)

    def test_is_available(self):
        """Testar método is_available."""
        available = self.wrapper.is_available()
        self.assertIsInstance(available, bool)


if __name__ == '__main__':
    unittest.main()
