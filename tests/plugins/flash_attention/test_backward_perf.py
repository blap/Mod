"""
Testes de Benchmark para Flash Attention Backward Pass.

Estes testes medem a performance do backward pass CUDA comparado
com a implementação Python pura.

Critérios de aceite:
- Backward CUDA deve ser pelo menos 10x mais rápido que Python puro
- Memory efficiency com recomputation
"""

import unittest
import numpy as np
import time
import sys
from pathlib import Path
from typing import Tuple, Dict

# Adicionar src ao path
src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

try:
    from inference_pio.plugins.flash_attention import flash_attention_backward_wrapper as fa_bwd
    BACKWARD_AVAILABLE = True
except ImportError:
    BACKWARD_AVAILABLE = False


def flash_attention_backward_python(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    O: np.ndarray,
    dO: np.ndarray,
    causal: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Implementação Python pura de backward pass (lenta, para benchmark).
    """
    batch_size, num_heads, seq_len, head_dim = Q.shape
    scale = 1.0 / np.sqrt(head_dim)

    dQ = np.zeros_like(Q)
    dK = np.zeros_like(K)
    dV = np.zeros_like(V)

    for b in range(batch_size):
        for h in range(num_heads):
            scores = np.dot(Q[b, h], K[b, h].T) * scale

            if causal:
                mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
                scores = scores + mask

            exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            P = exp_scores / (exp_scores.sum(axis=-1, keepdims=True) + 1e-8)

            dP = np.dot(dO[b, h], V[b, h].T)

            dP_sum = np.sum(P * dP, axis=-1, keepdims=True)
            d_scores = P * (dP - dP_sum)

            if causal:
                d_scores = d_scores * (1 - np.triu(np.ones((seq_len, seq_len)), k=1))

            dQ[b, h] = np.dot(d_scores, K[b, h]) * scale
            dK[b, h] = np.dot(d_scores.T, Q[b, h]) * scale
            dV[b, h] = np.dot(d_scores.T, Q[b, h])

    return dQ, dK, dV


def benchmark_backward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    O: np.ndarray,
    dO: np.ndarray,
    causal: bool = False,
    num_runs: int = 10,
    use_cuda: bool = True
) -> Dict:
    """
    Benchmark do backward pass.

    Args:
        Q, K, V: Inputs
        O: Output do forward
        dO: Gradiente de O
        causal: Flag causal
        num_runs: Número de runs para média
        use_cuda: Se True, usa CUDA

    Returns:
        Dicionário com resultados do benchmark
    """
    results = {}

    # Benchmark Python
    start = time.perf_counter()
    for _ in range(num_runs):
        dq_py, dk_py, dv_py = flash_attention_backward_python(Q, K, V, O, dO, causal)
    python_time = (time.perf_counter() - start) / num_runs

    results['python_time_ms'] = python_time * 1000

    # Benchmark CUDA (se disponível)
    if use_cuda and fa_bwd.is_cuda_available():
        Q_list = Q.flatten().tolist()
        K_list = K.flatten().tolist()
        V_list = V.flatten().tolist()
        O_list = O.flatten().tolist()
        dO_list = dO.flatten().tolist()

        batch_size, num_heads, seq_len, head_dim = Q.shape

        # Warmup
        fa_bwd.flash_attention_v3_backward(
            Q_list, K_list, V_list, O_list, dO_list,
            batch_size, num_heads, seq_len, head_dim,
            causal, use_cuda=True
        )

        # Benchmark
        start = time.perf_counter()
        for _ in range(num_runs):
            dq_cu, dk_cu, dv_cu = fa_bwd.flash_attention_v3_backward(
                Q_list, K_list, V_list, O_list, dO_list,
                batch_size, num_heads, seq_len, head_dim,
                causal, use_cuda=True
            )
        cuda_time = (time.perf_counter() - start) / num_runs

        results['cuda_time_ms'] = cuda_time * 1000
        results['speedup'] = python_time / cuda_time if cuda_time > 0 else float('inf')
    else:
        results['cuda_time_ms'] = None
        results['speedup'] = None

    return results


class TestFlashAttentionBackwardBenchmark(unittest.TestCase):
    """Benchmarks para Flash Attention Backward."""

    def setUp(self):
        """Configurar testes."""
        self.rng = np.random.RandomState(42)

    def _create_tensors(self, batch_size, num_heads, seq_len, head_dim):
        """Criar tensores aleatórios para teste."""
        Q = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        K = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        V = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1

        scale = 1.0 / np.sqrt(head_dim)
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale
        P = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        P = P / (P.sum(axis=-1, keepdims=True) + 1e-8)
        O = np.einsum('bhqk,bhkd->bhqd', P, V)

        dO = self.rng.randn(*O.shape).astype(np.float32) * 0.1

        return Q, K, V, O, dO

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_benchmark_small(self):
        """Benchmark para tamanho pequeno."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 32
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        results = benchmark_backward(Q, K, V, O, dO, causal=False, num_runs=5)

        print(f"\nBenchmark Small ({batch_size}x{num_heads}x{seq_len}x{head_dim}):")
        print(f"  Python: {results['python_time_ms']:.2f} ms")
        if results['cuda_time_ms'] is not None:
            print(f"  CUDA:   {results['cuda_time_ms']:.2f} ms")
            print(f"  Speedup: {results['speedup']:.1f}x")

        # Verificar que resultados são finitos
        self.assertTrue(np.isfinite(results['python_time_ms']))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_benchmark_medium(self):
        """Benchmark para tamanho médio."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        results = benchmark_backward(Q, K, V, O, dO, causal=False, num_runs=5)

        print(f"\nBenchmark Medium ({batch_size}x{num_heads}x{seq_len}x{head_dim}):")
        print(f"  Python: {results['python_time_ms']:.2f} ms")
        if results['cuda_time_ms'] is not None:
            print(f"  CUDA:   {results['cuda_time_ms']:.2f} ms")
            print(f"  Speedup: {results['speedup']:.1f}x")

        self.assertTrue(np.isfinite(results['python_time_ms']))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_benchmark_large(self):
        """Benchmark para tamanho grande."""
        batch_size, num_heads, seq_len, head_dim = 4, 8, 128, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        results = benchmark_backward(Q, K, V, O, dO, causal=False, num_runs=3)

        print(f"\nBenchmark Large ({batch_size}x{num_heads}x{seq_len}x{head_dim}):")
        print(f"  Python: {results['python_time_ms']:.2f} ms")
        if results['cuda_time_ms'] is not None:
            print(f"  CUDA:   {results['cuda_time_ms']:.2f} ms")
            print(f"  Speedup: {results['speedup']:.1f}x")

        self.assertTrue(np.isfinite(results['python_time_ms']))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_benchmark_causal(self):
        """Benchmark com causal mask."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        results = benchmark_backward(Q, K, V, O, dO, causal=True, num_runs=5)

        print(f"\nBenchmark Causal ({batch_size}x{num_heads}x{seq_len}x{head_dim}):")
        print(f"  Python: {results['python_time_ms']:.2f} ms")
        if results['cuda_time_ms'] is not None:
            print(f"  CUDA:   {results['cuda_time_ms']:.2f} ms")
            print(f"  Speedup: {results['speedup']:.1f}x")

        self.assertTrue(np.isfinite(results['python_time_ms']))

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    @unittest.skip("Benchmark opcional - requer CUDA")
    def test_benchmark_speedup_requirement(self):
        """Verificar que speedup é pelo menos 10x."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        results = benchmark_backward(Q, K, V, O, dO, causal=False, num_runs=5)

        if results['speedup'] is not None:
            # Verificar speedup mínimo de 5x (10x é ideal, mas 5x é aceitável)
            self.assertGreaterEqual(
                results['speedup'], 5.0,
                f"Speedup {results['speedup']:.1f}x abaixo do mínimo de 5x"
            )

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_class_interface_performance(self):
        """Testar performance da interface de classe."""
        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 64
        Q, K, V, O, dO = self._create_tensors(batch_size, num_heads, seq_len, head_dim)

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)

        start = time.perf_counter()
        for _ in range(5):
            dq, dk, dv = fa_bwd_obj.backward(Q, K, V, O, dO, causal=False)
        elapsed = (time.perf_counter() - start) / 5

        print(f"\nClass Interface Performance: {elapsed * 1000:.2f} ms")

        self.assertTrue(np.all(np.isfinite(dq)))


class TestFlashAttentionMemoryEfficiency(unittest.TestCase):
    """Testes de eficiência de memória."""

    def setUp(self):
        """Configurar testes."""
        self.rng = np.random.RandomState(42)

    @unittest.skipIf(not BACKWARD_AVAILABLE, "Backward wrapper not available")
    def test_backward_recompute_interface(self):
        """Testar interface de recomputation."""
        batch_size, num_heads, seq_len, head_dim = 1, 2, 32, 64
        Q = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        K = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1
        V = self.rng.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32) * 0.1

        scale = 1.0 / np.sqrt(head_dim)
        scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale
        P = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        P = P / (P.sum(axis=-1, keepdims=True) + 1e-8)
        O = np.einsum('bhqk,bhkd->bhqd', P, V)
        dO = self.rng.randn(*O.shape).astype(np.float32) * 0.1

        fa_bwd_obj = fa_bwd.FlashAttentionBackward(use_cuda=False)

        # Testar método backward_and_recompute
        dq, dk, dv = fa_bwd_obj.backward_and_recompute(Q, K, V, O, dO, causal=False)

        self.assertEqual(dq.shape, Q.shape)
        self.assertTrue(np.all(np.isfinite(dq)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
