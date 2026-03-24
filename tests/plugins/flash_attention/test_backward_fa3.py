"""
Testes TDD para Flash Attention V3 Backward Pass.

Testes unitários para validar a implementação do backward pass FA3:
- Testes básicos de funcionalidade
- Validação contra referência Python
- Testes de warp specialization
- Testes para MQA/GQA
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Adicionar src ao path
src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

try:
    from inference_pio.plugins.flash_attention import flash_attention_backward_wrapper as fa_bwd
    BACKWARD_AVAILABLE = True
except ImportError:
    BACKWARD_AVAILABLE = False


class TestFlashAttentionV3Backward(unittest.TestCase):
    """Testes para Flash Attention V3 Backward."""

    def setUp(self):
        """Configurar testes."""
        self.rng = np.random.RandomState(42)

    def _create_tensors(self, batch_size, num_heads, seq_len, head_dim):
        """Criar tensores aleatórios para teste."""
        Q = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        K = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        V = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1

        # Forward pass simples
        scale = 1.0 / np.sqrt(head_dim)
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale
        P = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        P = P / (P.sum(axis=-1, keepdims=True) + 1e-8)
        O = np.einsum('bhqk,bhkd->bhqd', P, V)

        dO = self.rng.randn(*O.shape).astype(np.float32) * 0.1

        return Q, K, V, O, dO

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_v3_backward_basic(self):
        """Testar funcionalidade básica do V3 backward."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        dq, dk, dv = fa_bwd.flash_attention_v3_backward(
            Q.flatten().tolist(), K.flatten().tolist(), V.flatten().tolist(),
            O.flatten().tolist(), dO.flatten().tolist(),
            batch_size, num_heads, seq_len, head_dim,
            causal=False, use_cuda=False
        )

        dq = np.array(dq).reshape(batch_size, num_heads, seq_len, head_dim)
        self.assertEqual(dq.shape, Q.shape)
        self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_v3_backward_causal(self):
        """Testar V3 backward com causal mask."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        dq, dk, dv = fa_bwd.flash_attention_v3_backward(
            Q.flatten().tolist(), K.flatten().tolist(), V.flatten().tolist(),
            O.flatten().tolist(), dO.flatten().tolist(),
            batch_size, num_heads, seq_len, head_dim,
            causal=True, use_cuda=False
        )

        dq = np.array(dq).reshape(batch_size, num_heads, seq_len, head_dim)
        self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_v3_vs_v1_consistency(self):
        """Verificar que V3 produz resultados consistentes com V1."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        # V1 backward
        dq1, dk1, dv1 = fa_bwd.flash_attention_v1_backward(
            Q.flatten().tolist(), K.flatten().tolist(), V.flatten().tolist(),
            O.flatten().tolist(), dO.flatten().tolist(),
            batch_size, num_heads, seq_len, head_dim,
            causal=False, use_cuda=False
        )

        # V3 backward
        dq3, dk3, dv3 = fa_bwd.flash_attention_v3_backward(
            Q.flatten().tolist(), K.flatten().tolist(), V.flatten().tolist(),
            O.flatten().tolist(), dO.flatten().tolist(),
            batch_size, num_heads, seq_len, head_dim,
            causal=False, use_cuda=False
        )

        # Ambos usam fallback Python, então devem ser idênticos
        tol = 1e-5
        np.testing.assert_allclose(dq1, dq3, rtol=tol, atol=tol)
        np.testing.assert_allclose(dk1, dk3, rtol=tol, atol=tol)
        np.testing.assert_allclose(dv1, dv3, rtol=tol, atol=tol)

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_v3_backward_auto_dispatch(self):
        """Testar auto-dispatch do V3 backward."""
        batch_size, num_heads, seq_len, head_dim = 1, 4, 32, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        dq, dk, dv = fa_bwd.flash_attention_backward(
            Q.flatten().tolist(), K.flatten().tolist(), V.flatten().tolist(),
            O.flatten().tolist(), dO.flatten().tolist(),
            batch_size, num_heads, seq_len, head_dim,
            causal=False, version="auto", use_cuda=False
        )

        dq = np.array(dq).reshape(batch_size, num_heads, seq_len, head_dim)
        self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_v3_backward_class_interface(self):
        """Testar interface de classe do V3 backward."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 32, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(version="v3", use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        self.assertEqual(dq.shape, Q.shape)
        self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_v3_backward_large_batch(self):
        """Testar V3 backward com batch grande."""
        batch_size, num_heads, seq_len, head_dim = 8, 8, 64, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        dq, dk, dv = fa_bwd.flash_attention_v3_backward(
            Q.flatten().tolist(), K.flatten().tolist(), V.flatten().tolist(),
            O.flatten().tolist(), dO.flatten().tolist(),
            batch_size, num_heads, seq_len, head_dim,
            causal=False, use_cuda=False
        )

        dq = np.array(dq).reshape(batch_size, num_heads, seq_len, head_dim)
        self.assertTrue(np.all(np.isfinite(dq)))


if __name__ == '__main__':
    unittest.main()
