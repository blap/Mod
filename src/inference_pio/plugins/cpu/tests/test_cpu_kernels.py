"""
Testes TDD para Kernels C++ do Plugin CPU

Estes testes são criados PRIMEIRO (TDD). Eles vão falhar inicialmente.
A implementação será feita depois para fazer testes passarem.
"""

import unittest
import math
from typing import List


class TestSwiGLUForward(unittest.TestCase):
    """Testes para kernel SwiGLU forward."""

    def test_swiglu_kernel_import(self):
        """Testa se kernels podem ser importados."""
        try:
            from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward
            self.assertTrue(True)
        except ImportError as e:
            # Falha esperada inicialmente - kernel não implementado
            self.skipTest(f"Kernel SwiGLU não implementado ainda: {e}")

    def test_swiglu_forward_basic(self):
        """Testa SwiGLU forward básico."""
        from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward

        # Input simples
        x = [1.0, 2.0, 3.0, 4.0]
        gate = [0.5, 1.0, 1.5, 2.0]

        result = swiglu_forward(x, gate)

        # Verificar tamanho
        self.assertEqual(len(result), len(x))

        # Verificar valores (SwiGLU(x, gate) = silu(x) * gate)
        # silu(x) = x / (1 + exp(-x))
        expected = []
        for x_val, gate_val in zip(x, gate):
            silu_x = x_val / (1.0 + math.exp(-x_val))
            expected.append(silu_x * gate_val)

        for i, (got, exp) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(got, exp, places=5, msg=f"Erro no índice {i}")

    def test_swiglu_forward_zero_input(self):
        """Testa SwiGLU com input zero."""
        from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward

        x = [0.0, 0.0, 0.0, 0.0]
        gate = [1.0, 1.0, 1.0, 1.0]

        result = swiglu_forward(x, gate)

        # silu(0) = 0, então resultado deve ser 0
        for val in result:
            self.assertAlmostEqual(val, 0.0, places=5)

    def test_swiglu_forward_negative_input(self):
        """Testa SwiGLU com input negativo."""
        from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward

        x = [-1.0, -2.0, -3.0]
        gate = [1.0, 1.0, 1.0]

        result = swiglu_forward(x, gate)

        # silu negativo deve ser negativo mas menor em magnitude
        for val in result:
            self.assertLess(val, 0.0)
            self.assertGreater(val, -abs(x[result.index(val)]))

    def test_swiglu_forward_large_input(self):
        """Testa SwiGLU com input grande."""
        from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward

        x = [10.0, 20.0, 30.0]
        gate = [1.0, 1.0, 1.0]

        result = swiglu_forward(x, gate)

        # Para x grande, silu(x) ≈ x
        for i, x_val in enumerate(x):
            self.assertAlmostEqual(result[i], x_val, delta=0.001)

    def test_swiglu_forward_empty_input(self):
        """Testa SwiGLU com input vazio."""
        from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward

        x = []
        gate = []

        result = swiglu_forward(x, gate)

        self.assertEqual(len(result), 0)

    def test_swiglu_forward_mismatched_size(self):
        """Testa SwiGLU com tamanhos diferentes (deve falhar)."""
        from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward

        x = [1.0, 2.0, 3.0]
        gate = [1.0, 2.0]

        with self.assertRaises((ValueError, AssertionError)):
            swiglu_forward(x, gate)


class TestRMSNormForward(unittest.TestCase):
    """Testes para kernel RMSNorm forward."""

    def test_rms_norm_kernel_import(self):
        """Testa se kernel RMSNorm pode ser importado."""
        try:
            from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward
            self.assertTrue(True)
        except ImportError as e:
            self.skipTest(f"Kernel RMSNorm não implementado ainda: {e}")

    def test_rms_norm_forward_basic(self):
        """Testa RMSNorm forward básico."""
        from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward

        # Input simples
        x = [1.0, 2.0, 3.0, 4.0]
        weight = [1.0, 1.0, 1.0, 1.0]
        eps = 1e-6

        result = rms_norm_forward(x, weight, eps)

        # Verificar tamanho
        self.assertEqual(len(result), len(x))

        # Calcular RMS esperado
        mean_square = sum(val * val for val in x) / len(x)
        rms = math.sqrt(mean_square + eps)

        # Verificar valores normalizados
        expected = [val / rms * w for val, w in zip(x, weight)]
        for i, (got, exp) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(got, exp, places=5, msg=f"Erro no índice {i}")

    def test_rms_norm_forward_with_weight(self):
        """Testa RMSNorm com pesos diferentes."""
        from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward

        x = [2.0, 2.0, 2.0, 2.0]
        weight = [2.0, 0.5, 1.0, 1.5]
        eps = 1e-6

        result = rms_norm_forward(x, weight, eps)

        # RMS de [2,2,2,2] = sqrt(4 + eps) ≈ 2
        # Resultado esperado: [2/2*2, 2/2*0.5, 2/2*1, 2/2*1.5] = [2, 0.5, 1, 1.5]
        mean_square = sum(val * val for val in x) / len(x)
        rms = math.sqrt(mean_square + eps)
        expected = [val / rms * w for val, w in zip(x, weight)]

        for i, (got, exp) in enumerate(zip(result, expected)):
            self.assertAlmostEqual(got, exp, places=5, msg=f"Erro no índice {i}")

    def test_rms_norm_forward_zero_input(self):
        """Testa RMSNorm com input zero."""
        from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward

        x = [0.0, 0.0, 0.0, 0.0]
        weight = [1.0, 1.0, 1.0, 1.0]
        eps = 1e-6

        result = rms_norm_forward(x, weight, eps)

        # RMS de zeros = sqrt(eps), resultado deve ser zero
        for val in result:
            self.assertAlmostEqual(val, 0.0, places=5)

    def test_rms_norm_forward_preserves_variance(self):
        """Testa que RMSNorm preserva relação entre valores."""
        from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward

        x = [1.0, 2.0, 3.0, 4.0]
        weight = [1.0, 1.0, 1.0, 1.0]
        eps = 1e-6

        result = rms_norm_forward(x, weight, eps)

        # Razão entre valores deve ser preservada
        for i in range(1, len(x)):
            expected_ratio = x[i] / x[0]
            actual_ratio = result[i] / result[0] if result[0] != 0 else 0
            self.assertAlmostEqual(expected_ratio, actual_ratio, places=5)

    def test_rms_norm_forward_2d_tensor(self):
        """Testa RMSNorm com tensor 2D."""
        from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward

        # Tensor 2D: batch=2, dim=4
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        weight = [1.0] * 4
        eps = 1e-6
        batch = 2
        dim = 4

        result = rms_norm_forward(x, weight, eps, batch=batch, dim=dim)

        self.assertEqual(len(result), 8)

    def test_rms_norm_forward_empty_input(self):
        """Testa RMSNorm com input vazio."""
        from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward

        x = []
        weight = []
        eps = 1e-6

        result = rms_norm_forward(x, weight, eps)

        self.assertEqual(len(result), 0)


class TestAttentionForward(unittest.TestCase):
    """Testes para kernel Attention forward."""

    def test_attention_kernel_import(self):
        """Testa se kernel Attention pode ser importado."""
        try:
            from inference_pio.plugins.cpu.kernels.attention import attention_forward
            self.assertTrue(True)
        except ImportError as e:
            self.skipTest(f"Kernel Attention não implementado ainda: {e}")

    def test_attention_forward_basic(self):
        """Testa attention forward básico."""
        from inference_pio.plugins.cpu.kernels.attention import attention_forward

        # Input simples: batch=1, seq_len=2, hidden=4
        q = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        k = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        scale = 1.0 / math.sqrt(4)

        result = attention_forward(q, k, v, scale)

        # Verificar tamanho
        self.assertEqual(len(result), len(v))

    def test_attention_forward_self_attention(self):
        """Testa self-attention (q=k=v)."""
        from inference_pio.plugins.cpu.kernels.attention import attention_forward

        # Self-attention: query=key=value
        x = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        scale = 1.0 / math.sqrt(4)

        result = attention_forward(x, x, x, scale)

        # Output deve ter mesmo shape
        self.assertEqual(len(result), len(x))

    def test_attention_forward_with_mask(self):
        """Testa attention com mask causal."""
        from inference_pio.plugins.cpu.kernels.attention import attention_forward

        q = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        k = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        scale = 1.0 / math.sqrt(4)
        causal_mask = True

        result = attention_forward(q, k, v, scale, causal_mask=causal_mask)

        self.assertEqual(len(result), len(v))

    def test_attention_forward_single_token(self):
        """Testa attention com único token."""
        from inference_pio.plugins.cpu.kernels.attention import attention_forward

        # Single token: batch=1, seq_len=1, hidden=4
        q = [1.0, 2.0, 3.0, 4.0]
        k = [1.0, 2.0, 3.0, 4.0]
        v = [1.0, 2.0, 3.0, 4.0]
        scale = 1.0 / math.sqrt(4)

        result = attention_forward(q, k, v, scale)

        # Com único token, attention deve ser identity-like
        self.assertEqual(len(result), 4)

    def test_attention_forward_empty_input(self):
        """Testa attention com input vazio."""
        from inference_pio.plugins.cpu.kernels.attention import attention_forward

        q = []
        k = []
        v = []
        scale = 1.0

        result = attention_forward(q, k, v, scale)

        self.assertEqual(len(result), 0)

    def test_attention_forward_shape_mismatch(self):
        """Testa attention com shapes incompatíveis."""
        from inference_pio.plugins.cpu.kernels.attention import attention_forward

        q = [1.0, 2.0, 3.0, 4.0]
        k = [1.0, 2.0]  # Tamanho diferente
        v = [1.0, 2.0, 3.0, 4.0]
        scale = 1.0

        with self.assertRaises((ValueError, AssertionError)):
            attention_forward(q, k, v, scale)


class TestKernelIntegration(unittest.TestCase):
    """Testes de integração para kernels."""

    def test_mlp_with_swiglu_and_rmsnorm(self):
        """Testa MLP completo com SwiGLU e RMSNorm."""
        try:
            from inference_pio.plugins.cpu.kernels.swiglu import swiglu_forward
            from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward
        except ImportError:
            self.skipTest("Kernels não implementados ainda")

        # Simular forward pass de MLP
        hidden = [1.0, 2.0, 3.0, 4.0]
        gate = [0.5, 1.0, 1.5, 2.0]
        weight = [1.0, 1.0, 1.0, 1.0]

        # SwiGLU
        activated = swiglu_forward(hidden, gate)

        # RMSNorm
        normalized = rms_norm_forward(activated, weight, 1e-6)

        self.assertEqual(len(normalized), len(hidden))

    def test_attention_with_rmsnorm(self):
        """Testa Attention com RMSNorm."""
        try:
            from inference_pio.plugins.cpu.kernels.attention import attention_forward
            from inference_pio.plugins.cpu.kernels.rms_norm import rms_norm_forward
        except ImportError:
            self.skipTest("Kernels não implementados ainda")

        q = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        k = q.copy()
        v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        scale = 1.0 / math.sqrt(4)
        weight = [1.0] * 8

        # Attention
        attn_out = attention_forward(q, k, v, scale)

        # RMSNorm
        normalized = rms_norm_forward(attn_out, weight, 1e-6)

        self.assertEqual(len(normalized), len(attn_out))


if __name__ == "__main__":
    unittest.main()
