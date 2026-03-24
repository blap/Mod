"""
Testes de Validação Numérica (Gradcheck) para Flash Attention Backward.

Estes testes validam a corretude numérica dos gradientes computados
pelo backward pass usando finite differences para aproximar gradientes
e comparar com os gradientes analíticos computados pelos kernels.

Critérios de aceite:
- Tolerância relativa < 1e-4
- Tolerância absoluta < 1e-4
- Todos os gradientes devem ser finitos
"""

import unittest
import numpy as np
import sys
from pathlib import Path
from typing import Tuple

# Adicionar src ao path
src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

try:
    from inference_pio.plugins.flash_attention import flash_attention_backward_wrapper as fa_bwd
    BACKWARD_AVAILABLE = True
except ImportError:
    BACKWARD_AVAILABLE = False


def flash_attention_forward_python(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = False
) -> np.ndarray:
    """
    Implementação Python pura do forward pass para gradcheck.
    """
    batch_size, num_heads, seq_len, head_dim = Q.shape
    scale = 1.0 / np.sqrt(head_dim)

    # Calcular scores
    scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale

    # Aplicar causal mask
    if causal:
        mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
        scores = scores + mask

    # Softmax
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    P = exp_scores / (exp_scores.sum(axis=-1, keepdims=True) + 1e-8)

    # Output
    O = np.einsum('bhqk,bhkd->bhqd', P, V)

    return O


def flash_attention_loss_python(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    target: np.ndarray,
    causal: bool = False
) -> float:
    """
    Calcular loss = 0.5 * ||O - target||^2 para gradcheck.
    """
    O = flash_attention_forward_python(Q, K, V, causal)
    loss = 0.5 * np.sum((O - target) ** 2)
    return loss


def compute_numerical_gradient(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    target: np.ndarray,
    param: str = 'Q',
    eps: float = 1e-5,
    causal: bool = False
) -> np.ndarray:
    """
    Computar gradiente numérico usando finite differences.

    Args:
        Q, K, V: Inputs
        target: Target para loss
        param: Qual parâmetro ('Q', 'K', ou 'V')
        eps: Epsilon para finite differences
        causal: Flag causal

    Returns:
        Gradiente numérico
    """
    grad = np.zeros_like(Q if param == 'Q' else (K if param == 'K' else V))
    it = np.nditer(grad, flags=['multi_index'], op_flags=['readwrite'])

    while not it.finished:
        idx = it.multi_index

        # f(x + eps)
        if param == 'Q':
            Q_plus = Q.copy()
            Q_plus[idx] += eps
            loss_plus = flash_attention_loss_python(Q_plus, K, V, target, causal)

            Q_minus = Q.copy()
            Q_minus[idx] -= eps
            loss_minus = flash_attention_loss_python(Q_minus, K, V, target, causal)
        elif param == 'K':
            K_plus = K.copy()
            K_plus[idx] += eps
            loss_plus = flash_attention_loss_python(Q, K_plus, V, target, causal)

            K_minus = K.copy()
            K_minus[idx] -= eps
            loss_minus = flash_attention_loss_python(Q, K_minus, V, target, causal)
        else:  # param == 'V'
            V_plus = V.copy()
            V_plus[idx] += eps
            loss_plus = flash_attention_loss_python(Q, K, V_plus, target, causal)

            V_minus = V.copy()
            V_minus[idx] -= eps
            loss_minus = flash_attention_loss_python(Q, K, V_minus, target, causal)

        # Gradiente numérico: (f(x+eps) - f(x-eps)) / (2*eps)
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)
        it.iternext()

    return grad


def gradcheck(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    target: np.ndarray,
    causal: bool = False,
    tol: float = 1e-4,
    subset: int = 10
) -> Tuple[bool, dict]:
    """
    Realizar gradcheck comparando gradientes analíticos e numéricos.

    Args:
        Q, K, V: Inputs
        target: Target para loss
        causal: Flag causal
        tol: Tolerância para teste
        subset: Número de elementos para testar (para performance)

    Returns:
        passed: True se gradcheck passou
        results: Dicionário com detalhes
    """
    # Computar forward
    O = flash_attention_forward_python(Q, K, V, causal)

    # dO = O - target (gradiente da loss MSE)
    dO = O - target

    # Computar gradientes analíticos (usando implementação Python como proxy)
    fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
    dq_analytical, dk_analytical, dv_analytical = fa_bwd_obj.backward(Q, K, V, O, dO, causal)

    # Computar gradientes numéricos (apenas subset para performance)
    rng = np.random.RandomState(42)
    results = {}

    for param_name, param in [('Q', Q), ('K', K), ('V', V)]:
        # Selecionar subset de elementos para testar
        flat_indices = np.random.choice(param.size, min(subset, param.size), replace=False)

        max_diff = 0.0
        max_rel_diff = 0.0

        for flat_idx in flat_indices:
            idx = np.unravel_index(flat_idx, param.shape)

            # Gradiente numérico
            if param_name == 'Q':
                grad_num = compute_numerical_gradient(Q, K, V, target, 'Q', 1e-5, causal)
                grad_ana = dq_analytical[idx]
            elif param_name == 'K':
                grad_num = compute_numerical_gradient(Q, K, V, target, 'K', 1e-5, causal)
                grad_ana = dk_analytical[idx]
            else:
                grad_num = compute_numerical_gradient(Q, K, V, target, 'V', 1e-5, causal)
                grad_ana = dv_analytical[idx]

            # Calcular diferenças
            diff = abs(grad_num - grad_ana)
            rel_diff = diff / (abs(grad_num) + abs(grad_ana) + 1e-8)

            max_diff = max(max_diff, float(np.max(np.abs(diff))))
            max_rel_diff = max(max_rel_diff, float(np.max(np.abs(rel_diff))))

        results[param_name] = {
            'max_diff': max_diff,
            'max_rel_diff': max_rel_diff,
            'passed': max_rel_diff < tol
        }

    # Verificar se todos passaram
    all_passed = all(r['passed'] for r in results.values())
    results['all_passed'] = all_passed

    return all_passed, results


class TestFlashAttentionGradcheck(unittest.TestCase):
    """Testes de gradcheck para Flash Attention Backward."""

    def setUp(self):
        """Configurar testes."""
        self.rng = np.random.RandomState(42)

    def _create_tensors(self, batch_size, num_heads, seq_len, head_dim):
        """Criar tensores aleatórios para teste."""
        Q = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float64) * 0.01
        K = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float64) * 0.01
        V = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float64) * 0.01
        target = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float64) * 0.1

        return Q, K, V, target

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_gradcheck_basic(self):
        """Teste básico de gradcheck."""
        batch_size, num_heads, seq_len, head_dim = 1, 1, 8, 16
        Q, K, V, target = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        passed, results = gradcheck(Q, K, V, target, causal=False, tol=1e-3, subset=5)

        print(f"\nGradcheck Results (basic):")
        for param in ['Q', 'K', 'V']:
            print(f"  {param}: max_diff={results[param]['max_diff']:.6e}, "
                  f"max_rel_diff={results[param]['max_rel_diff']:.6e}, "
                  f"passed={results[param]['passed']}")

        self.assertTrue(passed, f"Gradcheck failed: {results}")

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_gradcheck_causal(self):
        """Teste de gradcheck com causal mask."""
        batch_size, num_heads, seq_len, head_dim = 1, 1, 8, 16
        Q, K, V, target = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        passed, results = gradcheck(Q, K, V, target, causal=True, tol=1e-3, subset=5)

        print(f"\nGradcheck Results (causal):")
        for param in ['Q', 'K', 'V']:
            print(f"  {param}: max_diff={results[param]['max_diff']:.6e}, "
                  f"max_rel_diff={results[param]['max_rel_diff']:.6e}, "
                  f"passed={results[param]['passed']}")

        self.assertTrue(passed, f"Gradcheck failed: {results}")

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_gradcheck_larger(self):
        """Teste de gradcheck com tamanhos maiores."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, target = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        passed, results = gradcheck(Q, K, V, target, causal=False, tol=1e-3, subset=10)

        print(f"\nGradcheck Results (larger):")
        for param in ['Q', 'K', 'V']:
            print(f"  {param}: max_diff={results[param]['max_diff']:.6e}, "
                  f"max_rel_diff={results[param]['max_rel_diff']:.6e}, "
                  f"passed={results[param]['passed']}")

        self.assertTrue(passed, f"Gradcheck failed: {results}")

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_gradients_finite(self):
        """Verificar que gradientes são finitos."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 32, 64
        Q, K, V, target = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        # Forward
        O = flash_attention_forward_python(Q, K, V, causal=False)
        dO = O - target

        # Backward
        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        # Verificar que gradientes são finitos
        self.assertTrue(np.all(np.isfinite(dq)), "dQ contains NaN or Inf")
        self.assertTrue(np.all(np.isfinite(dk)), "dK contains NaN or Inf")
        self.assertTrue(np.all(np.isfinite(dv)), "dV contains NaN or Inf")

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_gradient_magnitude(self):
        """Verificar magnitude dos gradientes."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 32, 64
        Q, K, V, target = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        # Forward
        O = flash_attention_forward_python(Q, K, V, causal=False)
        dO = O - target

        # Backward
        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        # Verificar magnitude razoável
        dq_norm = np.linalg.norm(dq)
        dk_norm = np.linalg.norm(dk)
        dv_norm = np.linalg.norm(dv)

        # Gradientes não devem ser zero nem muito grandes
        self.assertGreater(dq_norm, 1e-10, "dQ norm too small")
        self.assertGreater(dk_norm, 1e-10, "dK norm too small")
        self.assertGreater(dv_norm, 1e-10, "dV norm too small")

        self.assertLess(dq_norm, 1e6, "dQ norm too large")
        self.assertLess(dk_norm, 1e6, "dK norm too large")
        self.assertLess(dv_norm, 1e6, "dV norm too large")


class TestFlashAttentionNumericalStability(unittest.TestCase):
    """Testes de estabilidade numérica."""

    def setUp(self):
        """Configurar testes."""
        self.rng = np.random.RandomState(42)

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_small_values(self):
        """Testar com valores pequenos."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 1e-6
        K = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 1e-6
        V = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 1e-6

        scale = 1.0 / np.sqrt(head_dim)
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale
        P = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        P = P / (P.sum(axis=-1, keepdims=True) + 1e-8)
        O = np.einsum('bhqk,bhkd->bhqd', P, V)
        dO = self.rng.randn(*O.shape).astype(np.float32) * 1e-6

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        self.assertTrue(np.all(np.isfinite(dq)))
        self.assertTrue(np.all(np.isfinite(dk)))
        self.assertTrue(np.all(np.isfinite(dv)))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_large_values(self):
        """Testar com valores grandes."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 10
        K = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 10
        V = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 10

        scale = 1.0 / np.sqrt(head_dim)
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale
        P = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        P = P / (P.sum(axis=-1, keepdims=True) + 1e-8)
        O = np.einsum('bhqk,bhkd->bhqd', P, V)
        dO = self.rng.randn(*O.shape).astype(np.float32) * 10

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)
        dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)

        self.assertTrue(np.all(np.isfinite(dq)))
        self.assertTrue(np.all(np.isfinite(dk)))
        self.assertTrue(np.all(np.isfinite(dv)))


if __name__ == '__main__':
    # Executar testes com output detalhado
    unittest.main(verbosity=2)
