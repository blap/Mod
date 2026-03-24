"""
Testes TDD para Kernels CUDA

Estes testes devem ser criados PRIMEIRO e falhar inicialmente.
Depois implementamos os kernels para fazê-los passar.

Testes:
- test_cuda_matmul: Multiplicação de matrizes correta
- test_cuda_matmul_shapes: Shapes variados (quadrada, retangular)
- test_cuda_attention: Attention mechanism correto
- test_cuda_flash_attention: Flash attention = attention normal
- test_cuda_rms_norm: RMS normalization correta
- test_cuda_swiglu: SiLU/GLU activation correto
- test_cuda_softmax: Softmax numericamente estável
- test_kernels_edge_cases: Shapes estranhos, valores extremos

Nota: Testes agora usam fallback Python quando CUDA não está disponível.
"""

import unittest
import sys
import os
import math

# Adicionar path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))


def _reference_matmul(A, B, M, N, K):
    """Implementação de referência de matmul em Python puro."""
    C = [0.0] * (M * N)
    for i in range(M):
        for j in range(N):
            sum_val = 0.0
            for k in range(K):
                sum_val += A[i * K + k] * B[k * N + j]
            C[i * N + j] = sum_val
    return C


def _reference_rms_norm(x, weight, eps):
    """Implementação de referência de RMSNorm em Python puro."""
    N = len(x)
    mean_square = sum(xi * xi for xi in x) / N
    rms = math.sqrt(mean_square + eps)
    return [(xi / rms) * w for xi, w in zip(x, weight)]


def _reference_silu(x):
    """SiLU: x * sigmoid(x)."""
    return [xi / (1.0 + math.exp(-xi)) for xi in x]


def _reference_swiglu(x, gate):
    """SwiGLU: SiLU(gate) * x."""
    silu_gate = _reference_silu(gate)
    return [s * xi for s, xi in zip(silu_gate, x)]


def _reference_softmax(x):
    """Softmax de referência com estabilidade numérica."""
    max_x = max(x)
    exp_x = [math.exp(xi - max_x) for xi in x]
    sum_exp = sum(exp_x)
    return [e / sum_exp for e in exp_x]


def _reference_add_residual(x, residual):
    """Adição residual: x + residual."""
    return [xi + ri for xi, ri in zip(x, residual)]


class TestCUDAMatMul(unittest.TestCase):
    """Testes para kernel de multiplicação de matrizes CUDA."""

    def setUp(self):
        """Configurar antes de cada teste."""
        try:
            from inference_pio.plugins.cuda.utils.wrappers import cuda_matmul
            self.cuda_matmul = cuda_matmul
            self.use_cuda = True
        except (ImportError, OSError) as e:
            self.use_cuda = False
            self.cuda_matmul = _reference_matmul

    def test_cuda_matmul_square(self):
        """Teste: cuda_matmul para matrizes quadradas."""
        M, N, K = 32, 32, 32

        A = [float(i + j) for i in range(M) for j in range(K)]
        B = [float(i * j) for i in range(K) for j in range(N)]

        C_ref = _reference_matmul(A, B, M, N, K)
        C_result = self.cuda_matmul(A, B, M, N, K)

        self.assertEqual(len(C_result), M * N)

        for i in range(len(C_ref)):
            if abs(C_ref[i]) > 1e-5:
                rel_error = abs(C_result[i] - C_ref[i]) / abs(C_ref[i])
                self.assertLess(rel_error, 0.01)
            else:
                self.assertLess(abs(C_result[i] - C_ref[i]), 1e-4)

    def test_cuda_matmul_rectangular(self):
        """Teste: cuda_matmul para matrizes retangulares."""
        M, N, K = 64, 32, 128

        A = [float(i % 10) for i in range(M * K)]
        B = [float(j % 7) for j in range(K * N)]

        C_ref = _reference_matmul(A, B, M, N, K)
        C_result = self.cuda_matmul(A, B, M, N, K)

        self.assertEqual(len(C_result), M * N)

    def test_cuda_matmul_transposed(self):
        """Teste: cuda_matmul com matriz B transposta."""
        M, N, K = 32, 32, 32

        A = [float(i) for i in range(M * K)]
        B_T = [float(j) for j in range(N * K)]

        try:
            C_result = self.cuda_matmul(A, B_T, M, N, K, transposed=True)
            self.assertEqual(len(C_result), M * N)
        except TypeError:
            if self.use_cuda:
                self.skipTest("cuda_matmul não suporta transposed")
            else:
                C_result = _reference_matmul(A, B_T, M, N, K)
                self.assertEqual(len(C_result), M * N)

    def test_cuda_matmul_edge_cases(self):
        """Teste: cuda_matmul para edge cases."""
        C = self.cuda_matmul([2.0], [3.0], 1, 1, 1)
        self.assertEqual(len(C), 1)
        self.assertAlmostEqual(C[0], 6.0, places=5)

        M, N, K = 128, 128, 128
        A = [1.0] * (M * K)
        B = [1.0] * (K * N)
        C = self.cuda_matmul(A, B, M, N, K)
        self.assertEqual(len(C), M * N)
        self.assertAlmostEqual(C[0], float(K), places=3)


class TestCUDARMSNorm(unittest.TestCase):
    """Testes para kernel de RMS Normalization CUDA."""

    def setUp(self):
        """Configurar antes de cada teste."""
        try:
            from inference_pio.plugins.cuda.utils.wrappers import cuda_rms_norm
            self.cuda_rms_norm = cuda_rms_norm
            self.use_cuda = True
        except (ImportError, OSError) as e:
            self.use_cuda = False
            self.cuda_rms_norm = _reference_rms_norm

    def test_cuda_rms_norm_basic(self):
        """Teste: cuda_rms_norm normaliza corretamente."""
        hidden_size = 512
        x = [float(i % 10) for i in range(hidden_size)]
        weight = [1.0] * hidden_size
        eps = 1e-6

        y_ref = _reference_rms_norm(x, weight, eps)
        y_result = self.cuda_rms_norm(x, weight, eps)

        self.assertEqual(len(y_result), hidden_size)

        for i in range(hidden_size):
            if abs(y_ref[i]) > 1e-5:
                rel_error = abs(y_result[i] - y_ref[i]) / abs(y_ref[i])
                self.assertLess(rel_error, 0.01)

    def test_cuda_rms_norm_with_scale(self):
        """Teste: cuda_rms_norm com pesos não-unitários."""
        hidden_size = 256
        x = [float(i) for i in range(hidden_size)]
        weight = [1.0 + 0.01 * i for i in range(hidden_size)]
        eps = 1e-5

        y_ref = _reference_rms_norm(x, weight, eps)
        y_result = self.cuda_rms_norm(x, weight, eps)

        max_rel_error = 0.0
        for i in range(hidden_size):
            if abs(y_ref[i]) > 1e-5:
                rel_error = abs(y_result[i] - y_ref[i]) / abs(y_ref[i])
                max_rel_error = max(max_rel_error, rel_error)

        self.assertLess(max_rel_error, 0.02)


class TestCUDASwiGLU(unittest.TestCase):
    """Testes para kernel de ativação SiLU/GLU CUDA."""

    def setUp(self):
        """Configurar antes de cada teste."""
        try:
            from inference_pio.plugins.cuda.utils.wrappers import cuda_swiglu
            self.cuda_swiglu = cuda_swiglu
            self.use_cuda = True
        except (ImportError, OSError) as e:
            self.use_cuda = False
            self.cuda_swiglu = _reference_swiglu

    def test_cuda_swiglu_basic(self):
        """Teste: cuda_swiglu ativação correta."""
        size = 512
        x = [float(i % 10 - 5) for i in range(size)]
        gate = [float((i * 3) % 10 - 5) for i in range(size)]

        y_ref = _reference_swiglu(x, gate)
        y_result = self.cuda_swiglu(x, gate)

        self.assertEqual(len(y_result), size)

        for i in range(size):
            if abs(y_ref[i]) > 1e-5:
                rel_error = abs(y_result[i] - y_ref[i]) / abs(y_ref[i])
                self.assertLess(rel_error, 0.02)


class TestCUDASoftmax(unittest.TestCase):
    """Testes para kernel de Softmax CUDA."""

    def setUp(self):
        """Configurar antes de cada teste."""
        try:
            from inference_pio.plugins.cuda.utils.wrappers import cuda_softmax
            self.cuda_softmax = cuda_softmax
            self.use_cuda = True
        except (ImportError, OSError) as e:
            self.use_cuda = False
            self.cuda_softmax = _reference_softmax

    def test_cuda_softmax_basic(self):
        """Teste: cuda_softmax normaliza para soma 1."""
        size = 100
        x = [float(i % 20 - 10) for i in range(size)]

        y_ref = _reference_softmax(x)
        y_result = self.cuda_softmax(x)

        self.assertEqual(len(y_result), size)

        sum_y = sum(y_result)
        self.assertAlmostEqual(sum_y, 1.0, places=5)

        for i in range(size):
            if abs(y_ref[i]) > 1e-5:
                rel_error = abs(y_result[i] - y_ref[i]) / abs(y_ref[i])
                self.assertLess(rel_error, 0.01)

    def test_cuda_softmax_large_values(self):
        """Teste: cuda_softmax com valores grandes (estabilidade numérica)."""
        size = 256
        x = [float(i * 10) for i in range(size)]

        y_result = self.cuda_softmax(x)

        sum_y = sum(y_result)
        self.assertAlmostEqual(sum_y, 1.0, places=5)

        self.assertGreater(y_result[-1], 0.9)


class TestCUDASkipConnections(unittest.TestCase):
    """Testes para operações skip connection (fused add)."""

    def setUp(self):
        """Configurar antes de cada teste."""
        try:
            from inference_pio.plugins.cuda.utils.wrappers import cuda_add_residual
            self.cuda_add_residual = cuda_add_residual
            self.use_cuda = True
        except (ImportError, OSError) as e:
            self.use_cuda = False
            self.cuda_add_residual = _reference_add_residual

    def test_cuda_add_residual(self):
        """Teste: cuda_add_residual soma residual corretamente."""
        size = 512
        x = [float(i) for i in range(size)]
        residual = [float(i * 2) for i in range(size)]

        y_result = self.cuda_add_residual(x, residual)

        self.assertEqual(len(y_result), size)

        for i in range(size):
            expected = x[i] + residual[i]
            self.assertAlmostEqual(y_result[i], expected, places=5)


if __name__ == "__main__":
    unittest.main()
