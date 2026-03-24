"""
Testes TDD para Flash Attention V1 Backward Pass.

Testes unitários para validar a implementação do backward pass FA1:
- Testes básicos de funcionalidade
- Testes para diferentes tamanhos de batch, seq_len, head_dim
- Testes para causal vs non-causal
- Validação numérica contra implementação Python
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


def flash_attention_backward_reference(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    O: np.ndarray,
    dO: np.ndarray,
    causal: bool = False
) -> tuple:
    """
    Implementação de referência em Python para backward pass.
    Usada como ground truth para validação.
    """
    batch_size, num_heads, seq_len, head_dim = Q.shape
    scale = 1.0 / np.sqrt(head_dim)

    dQ = np.zeros_like(Q)
    dK = np.zeros_like(K)
    dV = np.zeros_like(V)

    for b in range(batch_size):
        for h in range(num_heads):
            # Calcular scores
            scores = np.dot(Q[b, h], K[b, h].T) * scale

            # Aplicar causal mask
            if causal:
                mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
                scores = scores + mask

            # Softmax
            exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            P = exp_scores / (exp_scores.sum(axis=-1, keepdims=True) + 1e-8)

            # dP = dO @ V.T
            dP = np.dot(dO[b, h], V[b, h].T)

            # Backward através do softmax
            dP_sum = np.sum(P * dP, axis=-1, keepdims=True)
            d_scores = P * (dP - dP_sum)

            # Aplicar causal mask no gradiente
            if causal:
                d_scores = d_scores * (1 - np.triu(np.ones((seq_len, seq_len)), k=1))

            # Calcular gradientes
            dQ[b, h] = np.dot(d_scores, K[b, h]) * scale
            dK[b, h] = np.dot(d_scores.T, Q[b, h]) * scale
            dV[b, h] = np.dot(d_scores.T, Q[b, h])

    return dQ, dK, dV


class TestFlashAttentionV1Backward(unittest.TestCase):
    """Testes para Flash Attention V1 Backward."""

    def setUp(self):
        """Configurar testes."""
        self.rng = np.random.RandomState(42)

    def _create_tensors(self, batch_size, num_heads, seq_len, head_dim):
        """Criar tensores aleatórios para teste."""
        Q = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        K = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        V = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1

        # Forward pass simples (para obter O)
        scale = 1.0 / np.sqrt(head_dim)
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale
        P = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        P = P / (P.sum(axis=-1, keepdims=True) + 1e-8)
        O = np.einsum('bhqk,bhkd->bhqd', P, V)

        # Gradiente de output
        dO = self.rng.randn(*O.shape).astype(np.float32) * 0.1

        return Q, K, V, O, dO

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_basic_functionality(self):
        """Testar funcionalidade básica do backward."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        dq, dk, dv = fa_bwd.FlashAttentionBackward().backward(Q, K, V, O, dO, causal=False)

        self.assertEqual(dq.shape, Q.shape)
        self.assertEqual(dk.shape, K.shape)
        self.assertEqual(dv.shape, V.shape)
        self.assertTrue(np.all(np.isfinite(dq)))
        self.assertTrue(np.all(np.isfinite(dk)))
        self.assertTrue(np.all(np.isfinite(dv)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_numerical_correctness(self):
        """Validar corretude numérica contra referência Python."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        # Backward CUDA/Python
        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)  # Usar Python para validação
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        # Referência Python
        dq_ref, dk_ref, dv_ref = flash_attention_backward_reference(Q, K, V, O, dO, causal=False)

        # Verificar tolerância
        tol = 1e-4
        np.testing.assert_allclose(dq, dq_ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(dk, dk_ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(dv, dv_ref, rtol=tol, atol=tol)

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_causal_mask(self):
        """Testar backward com causal mask."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=True)

        self.assertEqual(dq.shape, Q.shape)
        self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_different_batch_sizes(self):
        """Testar backward com diferentes batch sizes."""
        for batch_size in [1, 2, 4, 8]:
            with self.subTest(batch_size=batch_size):
                num_heads, seq_len, head_dim = 2, 16, 32
                Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

                fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
                dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

                self.assertEqual(dq.shape, Q.shape)
                self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_different_seq_lens(self):
        """Testar backward com diferentes seq_lens."""
        for seq_len in [8, 16, 32, 64]:
            with self.subTest(seq_len=seq_len):
                batch_size, num_heads, head_dim = 1, 2, 32
                Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

                fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
                dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

                self.assertEqual(dq.shape, Q.shape)
                self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_different_head_dims(self):
        """Testar backward com diferentes head_dims."""
        for head_dim in [16, 32, 64, 128]:
            with self.subTest(head_dim=head_dim):
                batch_size, num_heads, seq_len = 1, 2, 16
                Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

                fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
                dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

                self.assertEqual(dq.shape, Q.shape)
                self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_gradient_norms(self):
        """Verificar que gradientes têm normas razoáveis."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 32, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        # Verificar normas dos gradientes
        dq_norm = np.linalg.norm(dq)
        dk_norm = np.linalg.norm(dk)
        dv_norm = np.linalg.norm(dv)

        # Gradientes não devem ser zero nem infinitos
        self.assertGreater(dq_norm, 0)
        self.assertGreater(dk_norm, 0)
        self.assertGreater(dv_norm, 0)
        self.assertTrue(np.isfinite(dq_norm))
        self.assertTrue(np.isfinite(dk_norm))
        self.assertTrue(np.isfinite(dv_norm))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_zero_gradient_case(self):
        """Testar caso com dO = 0 (gradientes devem ser zero)."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)
        dO = np.zeros_like(dO)

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        # Gradientes devem ser próximos de zero
        np.testing.assert_allclose(dq, np.zeros_like(dq), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dk, np.zeros_like(dk), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dv, np.zeros_like(dv), rtol=1e-5, atol=1e-5)

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_single_token(self):
        """Testar backward com seq_len=1."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 1, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        self.assertEqual(dq.shape, Q.shape)
        self.assertTrue(np.all(np.isfinite(dq)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_single_head(self):
        """Testar backward com num_heads=1."""
        batch_size, num_heads, seq_len, head_dim = 2, 1, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        self.assertEqual(dq.shape, Q.shape)
        self.assertTrue(np.all(np.isfinite(dq)))


if __name__ == '__main__':
    unittest.main()
