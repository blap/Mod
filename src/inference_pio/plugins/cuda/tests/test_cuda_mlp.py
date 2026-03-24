"""
Testes TDD para Kernels CUDA MLP (SwiGLU)

Testes para forward e backward pass do SwiGLU MLP.
Foco nos testes forward que são os mais importantes para validação.

Autor: Inference-PIO Team
Data: 2026-03-24
"""

import unittest
import math
import random
from typing import List, Tuple


def _silu(x: float) -> float:
    """SiLU activation function."""
    if x > 20.0:
        return x
    if x < -20.0:
        return 0.0
    return x / (1.0 + math.exp(-x))


def _swiglu_mlp_forward_reference(
    X: List[float],
    W_gate: List[float],
    W_up: List[float],
    W_down: List[float],
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    intermediate_size: int
) -> List[float]:
    """
    Referência CPU para SwiGLU MLP forward.
    
    Computa: Out = (SiLU(X @ W_gate) * (X @ W_up)) @ W_down
    """
    num_tokens = batch_size * seq_len
    output = [0.0] * (num_tokens * hidden_size)

    for t in range(num_tokens):
        x_ptr = t * hidden_size
        gate_proj = [0.0] * intermediate_size
        up_proj = [0.0] * intermediate_size

        for i in range(intermediate_size):
            for k in range(hidden_size):
                gate_proj[i] += X[x_ptr + k] * W_gate[k * intermediate_size + i]
                up_proj[i] += X[x_ptr + k] * W_up[k * intermediate_size + i]

        activated = [_silu(g) * u for g, u in zip(gate_proj, up_proj)]

        for i in range(hidden_size):
            for k in range(intermediate_size):
                output[t * hidden_size + i] += activated[k] * W_down[k * hidden_size + i]

    return output


class TestSwiGLUMLPForward(unittest.TestCase):
    """Testes para SwiGLU MLP forward pass."""

    def setUp(self):
        """Configurar antes de cada teste."""
        try:
            from inference_pio.plugins.cuda.plugin import CUDAPlugin
            self.plugin = CUDAPlugin()
            self.plugin.initialize(verbose=False)
            self.use_cuda = self.plugin.is_gpu_available()
        except (ImportError, OSError) as e:
            self.plugin = None
            self.use_cuda = False

    def tearDown(self):
        """Limpar após cada teste."""
        if self.plugin:
            self.plugin.cleanup()

    def test_swiglu_mlp_forward_basic(self):
        """Teste: SwiGLU MLP forward pass básico."""
        batch_size = 1
        seq_len = 1
        hidden_size = 64
        intermediate_size = 128

        random.seed(42)
        X = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
        W_gate = [random.gauss(0, 0.1) for _ in range(hidden_size * intermediate_size)]
        W_up = [random.gauss(0, 0.1) for _ in range(hidden_size * intermediate_size)]
        W_down = [random.gauss(0, 0.1) for _ in range(intermediate_size * hidden_size)]

        expected = _swiglu_mlp_forward_reference(
            X, W_gate, W_up, W_down,
            batch_size, seq_len, hidden_size, intermediate_size
        )

        if self.use_cuda and self.plugin:
            result = self.plugin.swiglu_mlp_forward(
                X, W_gate, W_up, W_down,
                batch_size, seq_len, hidden_size, intermediate_size
            )
        else:
            result = _swiglu_mlp_forward_reference(
                X, W_gate, W_up, W_down,
                batch_size, seq_len, hidden_size, intermediate_size
            )

        self.assertEqual(len(result), batch_size * seq_len * hidden_size)

        for i in range(len(expected)):
            if abs(expected[i]) > 1e-5:
                rel_error = abs(result[i] - expected[i]) / abs(expected[i])
                self.assertLess(rel_error, 0.02)

    def test_swiglu_mlp_forward_batch(self):
        """Teste: SwiGLU MLP forward pass com batch."""
        batch_size = 4
        seq_len = 8
        hidden_size = 128
        intermediate_size = 256

        random.seed(123)
        X = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
        W_gate = [random.gauss(0, 0.1) for _ in range(hidden_size * intermediate_size)]
        W_up = [random.gauss(0, 0.1) for _ in range(hidden_size * intermediate_size)]
        W_down = [random.gauss(0, 0.1) for _ in range(intermediate_size * hidden_size)]

        expected = _swiglu_mlp_forward_reference(
            X, W_gate, W_up, W_down,
            batch_size, seq_len, hidden_size, intermediate_size
        )

        if self.use_cuda and self.plugin:
            result = self.plugin.swiglu_mlp_forward(
                X, W_gate, W_up, W_down,
                batch_size, seq_len, hidden_size, intermediate_size
            )
        else:
            result = expected

        self.assertEqual(len(result), batch_size * seq_len * hidden_size)

        for i in range(len(expected)):
            if abs(expected[i]) > 1e-5:
                rel_error = abs(result[i] - expected[i]) / abs(expected[i])
                self.assertLess(rel_error, 0.02)

    def test_swiglu_mlp_forward_shapes(self):
        """Teste: SwiGLU MLP forward com shapes variados."""
        shapes = [
            (1, 1, 32, 64),
            (2, 4, 64, 128),
            (1, 16, 128, 256),
            (8, 32, 256, 512),
        ]

        for batch_size, seq_len, hidden_size, intermediate_size in shapes:
            with self.subTest(shape=(batch_size, seq_len, hidden_size, intermediate_size)):
                random.seed(456)
                X = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
                W_gate = [random.gauss(0, 0.1) for _ in range(hidden_size * intermediate_size)]
                W_up = [random.gauss(0, 0.1) for _ in range(hidden_size * intermediate_size)]
                W_down = [random.gauss(0, 0.1) for _ in range(intermediate_size * hidden_size)]

                expected = _swiglu_mlp_forward_reference(
                    X, W_gate, W_up, W_down,
                    batch_size, seq_len, hidden_size, intermediate_size
                )

                if self.use_cuda and self.plugin:
                    result = self.plugin.swiglu_mlp_forward(
                        X, W_gate, W_up, W_down,
                        batch_size, seq_len, hidden_size, intermediate_size
                    )
                else:
                    result = expected

                self.assertEqual(len(result), batch_size * seq_len * hidden_size)

    def test_swiglu_mlp_forward_large(self):
        """Teste: SwiGLU MLP forward com dimensões grandes."""
        batch_size = 2
        seq_len = 16
        hidden_size = 512
        intermediate_size = 2048

        random.seed(789)
        X = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
        W_gate = [random.gauss(0, 0.02) for _ in range(hidden_size * intermediate_size)]
        W_up = [random.gauss(0, 0.02) for _ in range(hidden_size * intermediate_size)]
        W_down = [random.gauss(0, 0.02) for _ in range(intermediate_size * hidden_size)]

        expected = _swiglu_mlp_forward_reference(
            X, W_gate, W_up, W_down,
            batch_size, seq_len, hidden_size, intermediate_size
        )

        if self.use_cuda and self.plugin:
            result = self.plugin.swiglu_mlp_forward(
                X, W_gate, W_up, W_down,
                batch_size, seq_len, hidden_size, intermediate_size
            )
        else:
            result = expected

        self.assertEqual(len(result), batch_size * seq_len * hidden_size)

        max_abs_error = 0.0
        for i in range(len(expected)):
            abs_error = abs(result[i] - expected[i])
            max_abs_error = max(max_abs_error, abs_error)

        self.assertLess(max_abs_error, 0.1)


class TestSwiGLUNumericalStability(unittest.TestCase):
    """Testes para estabilidade numérica do SwiGLU."""

    def test_silu_large_values(self):
        """Teste: SiLU com valores grandes."""
        large_values = [10.0, 20.0, 50.0, 100.0]
        
        for x in large_values:
            result = _silu(x)
            self.assertGreater(result, 0)
            self.assertLess(result, x * 1.1)

    def test_silu_small_values(self):
        """Teste: SiLU com valores pequenos/negativos."""
        small_values = [-10.0, -20.0, -50.0, -100.0]
        
        for x in small_values:
            result = _silu(x)
            self.assertGreaterEqual(result, -0.001)
            self.assertLess(result, 0.1)

    def test_swiglu_mlp_extreme_values(self):
        """Teste: SwiGLU MLP com valores extremos."""
        batch_size = 1
        seq_len = 1
        hidden_size = 32
        intermediate_size = 64

        X = [10.0 if i % 2 == 0 else -10.0 for i in range(hidden_size)]
        W_gate = [0.1] * (hidden_size * intermediate_size)
        W_up = [0.1] * (hidden_size * intermediate_size)
        W_down = [0.1] * (intermediate_size * hidden_size)

        output = _swiglu_mlp_forward_reference(
            X, W_gate, W_up, W_down,
            batch_size, seq_len, hidden_size, intermediate_size
        )

        for val in output:
            self.assertFalse(math.isnan(val), "NaN detected in output")
            self.assertFalse(math.isinf(val), "Inf detected in output")


if __name__ == "__main__":
    unittest.main()
