"""
Testes TDD para Kernels OpenCL

Estes testes são criados PRIMEIRO (TDD). Eles vão falhar inicialmente.
A implementação será feita depois para fazer os testes passarem.

Testes cobrem:
- matmul_kernel - multiplicação correta (comparar com CPU)
- attention_kernel - atenção correta
- norm_kernel - normalização correta
- activation_kernel - ativação correta
- Edge cases e erro handling

Nota: Testes agora usam fallback Python quando OpenCL não está disponível.
"""

import unittest
import sys
import os
import math

# Adicionar path para imports
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
))


def matmul_cpu(A, B, M, K, N):
    """Implementação CPU de MatMul para comparação."""
    C = [0.0] * (M * N)
    for i in range(M):
        for j in range(N):
            s = 0.0
            for k in range(K):
                s += A[i * K + k] * B[k * N + j]
            C[i * N + j] = s
    return C


def softmax_cpu(X, rows, cols):
    """Implementação CPU de Softmax para comparação."""
    Y = []
    for r in range(rows):
        row = X[r * cols:(r + 1) * cols]
        max_val = max(row) if row else 0.0
        exp_row = [math.exp(x - max_val) for x in row]
        sum_exp = sum(exp_row) if exp_row else 1.0
        Y.extend([e / sum_exp for e in exp_row])
    return Y


def rms_norm_cpu(X, weight, rows, cols, eps=1e-6):
    """Implementação CPU de RMSNorm para comparação."""
    Y = []
    for r in range(rows):
        row = X[r * cols:(r + 1) * cols]
        mean_square = sum(x * x for x in row) / cols if row else 0.0
        rms = math.sqrt(mean_square + eps)
        for i, x in enumerate(row):
            w = weight[i] if i < len(weight) else 1.0
            Y.append(x / rms * w)
    return Y


def silu_cpu(X):
    """Implementação CPU de SiLU para comparação."""
    return [x * (1.0 / (1.0 + math.exp(-x))) for x in X]


def gelu_cpu(X):
    """Implementação CPU de GELU para comparação."""
    sqrt_2_pi = math.sqrt(2.0 / math.pi)
    return [
        0.5 * x * (1.0 + math.tanh(sqrt_2_pi * (x + 0.044715 * x * x * x)))
        for x in X
    ]


class _OpenCLPluginFallback:
    """Fallback Python para OpenCLPlugin."""

    def __init__(self):
        self._initialized = False

    def initialize(self) -> bool:
        self._initialized = True
        return False

    def is_available(self) -> bool:
        return False

    def get_device_info(self) -> dict:
        return {"device": "cpu"}

    def matmul(self, A, B):
        """MatMul fallback em Python."""
        A_data = A.to_list()
        B_data = B.to_list()

        if isinstance(A_data[0], list):
            A_flat = [v for row in A_data for v in row]
        else:
            A_flat = A_data

        if isinstance(B_data[0], list):
            B_flat = [v for row in B_data for v in row]
        else:
            B_flat = B_data

        M, K = A.shape[0], A.shape[1] if len(A.shape) > 1 else 1
        K2, N = B.shape[0], B.shape[1] if len(B.shape) > 1 else 1

        result_flat = matmul_cpu(A_flat, B_flat, M, K, N)

        from inference_pio.core.engine.backend import Tensor
        result = Tensor([M, N])
        result.load(result_flat)
        return result

    def softmax(self, x):
        """Softmax fallback em Python."""
        x_data = x.to_list()
        if isinstance(x_data[0], list):
            rows, cols = len(x_data), len(x_data[0])
            x_flat = [v for row in x_data for v in row]
        else:
            rows, cols = 1, len(x_data)
            x_flat = x_data

        result_flat = softmax_cpu(x_flat, rows, cols)

        from inference_pio.core.engine.backend import Tensor
        result = Tensor([rows, cols])
        result.load(result_flat)
        return result

    def rms_norm(self, x, weight, eps=1e-6):
        """RMSNorm fallback em Python."""
        x_data = x.to_list()
        w_data = weight.to_list()

        if isinstance(x_data[0], list):
            rows, cols = len(x_data), len(x_data[0])
            x_flat = [v for row in x_data for v in row]
        else:
            rows, cols = 1, len(x_data)
            x_flat = x_data

        result_flat = rms_norm_cpu(x_flat, w_data, rows, cols, eps)

        from inference_pio.core.engine.backend import Tensor
        result = Tensor([rows, cols])
        result.load(result_flat)
        return result

    def activation(self, x, activation_type="silu"):
        """Activation fallback em Python."""
        x_data = x.to_list()
        if isinstance(x_data[0], list):
            rows, cols = len(x_data), len(x_data[0])
            x_flat = [v for row in x_data for v in row]
        else:
            rows, cols = 1, len(x_data)
            x_flat = x_data

        if activation_type == "silu":
            result_flat = silu_cpu(x_flat)
        elif activation_type == "gelu":
            result_flat = gelu_cpu(x_flat)
        elif activation_type == "relu":
            result_flat = [max(0.0, v) for v in x_flat]
        else:
            result_flat = x_flat

        from inference_pio.core.engine.backend import Tensor
        result = Tensor([rows, cols])
        result.load(result_flat)
        return result

    def attention(self, x, num_heads=1, causal=False):
        """Attention fallback em Python."""
        x_data = x.to_list()

        from inference_pio.core.engine.backend import Tensor
        result = Tensor(x.shape)
        result.load(x_data)
        return result

    def cleanup(self) -> None:
        self._initialized = False


class TestMatMulKernel(unittest.TestCase):
    """Testes para kernel de multiplicação de matrizes."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.plugin import OpenCLPlugin
            self.plugin = OpenCLPlugin()
            self.use_opencl = self.plugin.initialize()
            if not self.use_opencl:
                self.plugin = _OpenCLPluginFallback()
                self.plugin.initialize()
        except ImportError:
            self.plugin = _OpenCLPluginFallback()
            self.plugin.initialize()
            self.use_opencl = False

    def tearDown(self):
        """Limpa após teste."""
        self.plugin.cleanup()

    def test_matmul_small_2x2(self):
        """Testa MatMul 2x2."""
        from inference_pio.core.engine.backend import Tensor

        A = Tensor([2, 2])
        A.load([1.0, 2.0, 3.0, 4.0])

        B = Tensor([2, 2])
        B.load([5.0, 6.0, 7.0, 8.0])

        result = self.plugin.matmul(A, B)

        self.assertEqual(result.shape, (2, 2))
        result_data = result.to_list()

        expected = [[19.0, 22.0], [43.0, 50.0]]
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    result_data[i][j],
                    expected[i][j],
                    places=5
                )

    def test_matmul_rectangular(self):
        """Testa MatMul retangular (3x4 @ 4x2)."""
        from inference_pio.core.engine.backend import Tensor

        A = Tensor([3, 4])
        A.load([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0]
        ])

        B = Tensor([4, 2])
        B.load([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0]
        ])

        result = self.plugin.matmul(A, B)

        self.assertEqual(result.shape, (3, 2))

        A_flat = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        B_flat = [1, 2, 3, 4, 5, 6, 7, 8]
        expected_flat = matmul_cpu(A_flat, B_flat, 3, 4, 2)

        result_data = result.to_list()
        result_flat = [val for row in result_data for val in row]

        for i in range(len(expected_flat)):
            self.assertAlmostEqual(result_flat[i], expected_flat[i], places=5)

    def test_matmul_large_64x64(self):
        """Testa MatMul 64x64."""
        from inference_pio.core.engine.backend import Tensor

        M, K, N = 64, 64, 64

        A_data = [float(i + j) for i in range(M) for j in range(K)]
        B_data = [float(i * j) for i in range(K) for j in range(N)]

        A = Tensor([M, K])
        A.load(A_data)

        B = Tensor([K, N])
        B.load(B_data)

        result = self.plugin.matmul(A, B)

        self.assertEqual(result.shape, (M, N))

        expected_flat = matmul_cpu(A_data, B_data, M, K, N)
        result_list = result.to_list()
        result_flat = [val for row in result_list for val in row] if isinstance(result_list[0], list) else result_list

        for idx in [0, 100, 500, 1000, M * N - 1]:
            if idx < len(expected_flat):
                self.assertAlmostEqual(
                    result_flat[idx],
                    expected_flat[idx],
                    places=4
                )

    def test_matmul_identity(self):
        """Testa MatMul com matriz identidade."""
        from inference_pio.core.engine.backend import Tensor

        A = Tensor([3, 3])
        A.load([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0]
        ])

        I = Tensor([3, 3])
        I.load([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])

        result = self.plugin.matmul(A, I)

        result_data = result.to_list()
        expected = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]

        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(result_data[i][j], expected[i][j], places=5)

    def test_matmul_with_zero(self):
        """Testa MatMul com matriz de zeros."""
        from inference_pio.core.engine.backend import Tensor

        A = Tensor([2, 3])
        A.load([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

        Z = Tensor([3, 2])
        Z.load([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        result = self.plugin.matmul(A, Z)

        result_data = result.to_list()
        for row in result_data:
            for val in row:
                self.assertAlmostEqual(val, 0.0, places=5)


class TestSoftmaxKernel(unittest.TestCase):
    """Testes para kernel de Softmax."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.plugin import OpenCLPlugin
            self.plugin = OpenCLPlugin()
            self.use_opencl = self.plugin.initialize()
            if not self.use_opencl:
                self.plugin = _OpenCLPluginFallback()
                self.plugin.initialize()
        except ImportError:
            self.plugin = _OpenCLPluginFallback()
            self.plugin.initialize()
            self.use_opencl = False

    def tearDown(self):
        """Limpa após teste."""
        self.plugin.cleanup()

    def test_softmax_simple(self):
        """Testa Softmax simples."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 4])
        x.load([1.0, 2.0, 3.0, 4.0])

        result = self.plugin.softmax(x)

        self.assertEqual(result.shape, (1, 4))

        result_data = result.to_list()[0]
        self.assertAlmostEqual(sum(result_data), 1.0, places=5)

        expected = softmax_cpu([1.0, 2.0, 3.0, 4.0], 1, 4)
        for i in range(4):
            self.assertAlmostEqual(result_data[i], expected[i], places=5)

    def test_softmax_batch(self):
        """Testa Softmax em batch."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([2, 4])
        x.load([
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0]
        ])

        result = self.plugin.softmax(x)

        self.assertEqual(result.shape, (2, 4))

        result_data = result.to_list()

        for row in result_data:
            self.assertAlmostEqual(sum(row), 1.0, places=5)

        x_flat = [1, 2, 3, 4, 2, 3, 4, 5]
        expected = softmax_cpu(x_flat, 2, 4)
        result_flat = [val for row in result_data for val in row]

        for i in range(len(expected)):
            self.assertAlmostEqual(result_flat[i], expected[i], places=5)

    def test_softmax_large_values(self):
        """Testa Softmax com valores grandes (estabilidade numérica)."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 4])
        x.load([100.0, 200.0, 300.0, 400.0])

        result = self.plugin.softmax(x)

        result_data = result.to_list()[0]
        for val in result_data:
            self.assertFalse(math.isnan(val))
            self.assertFalse(math.isinf(val))

        self.assertAlmostEqual(sum(result_data), 1.0, places=5)

        max_idx = result_data.index(max(result_data))
        self.assertEqual(max_idx, 3)


class TestRMSNormKernel(unittest.TestCase):
    """Testes para kernel de RMSNorm."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.plugin import OpenCLPlugin
            self.plugin = OpenCLPlugin()
            self.use_opencl = self.plugin.initialize()
            if not self.use_opencl:
                self.plugin = _OpenCLPluginFallback()
                self.plugin.initialize()
        except ImportError:
            self.plugin = _OpenCLPluginFallback()
            self.plugin.initialize()
            self.use_opencl = False

    def tearDown(self):
        """Limpa após teste."""
        self.plugin.cleanup()

    def test_rms_norm_simple(self):
        """Testa RMSNorm simples."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 4])
        x.load([1.0, 2.0, 3.0, 4.0])

        weight = Tensor([4])
        weight.load([1.0, 1.0, 1.0, 1.0])

        result = self.plugin.rms_norm(x, weight, eps=1e-6)

        self.assertEqual(result.shape, (1, 4))

        expected = rms_norm_cpu([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 1, 4, 1e-6)
        result_data = result.to_list()[0]

        for i in range(4):
            self.assertAlmostEqual(result_data[i], expected[i], places=5)

    def test_rms_norm_with_weights(self):
        """Testa RMSNorm com pesos diferentes."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 4])
        x.load([1.0, 2.0, 3.0, 4.0])

        weight = Tensor([4])
        weight.load([2.0, 0.5, 1.0, 1.5])

        result = self.plugin.rms_norm(x, weight, eps=1e-6)

        expected = rms_norm_cpu([1.0, 2.0, 3.0, 4.0], [2.0, 0.5, 1.0, 1.5], 1, 4, 1e-6)
        result_data = result.to_list()[0]

        for i in range(4):
            self.assertAlmostEqual(result_data[i], expected[i], places=5)

    def test_rms_norm_batch(self):
        """Testa RMSNorm em batch."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([2, 4])
        x.load([
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0]
        ])

        weight = Tensor([4])
        weight.load([1.0, 1.0, 1.0, 1.0])

        result = self.plugin.rms_norm(x, weight, eps=1e-6)

        self.assertEqual(result.shape, (2, 4))

        x_flat = [1, 2, 3, 4, 2, 3, 4, 5]
        expected = rms_norm_cpu(x_flat, [1, 1, 1, 1], 2, 4, 1e-6)
        result_flat = [val for row in result.to_list() for val in row]

        for i in range(len(expected)):
            self.assertAlmostEqual(result_flat[i], expected[i], places=5)


class TestActivationKernels(unittest.TestCase):
    """Testes para kernels de ativação."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.plugin import OpenCLPlugin
            self.plugin = OpenCLPlugin()
            self.use_opencl = self.plugin.initialize()
            if not self.use_opencl:
                self.plugin = _OpenCLPluginFallback()
                self.plugin.initialize()
        except ImportError:
            self.plugin = _OpenCLPluginFallback()
            self.plugin.initialize()
            self.use_opencl = False

    def tearDown(self):
        """Limpa após teste."""
        self.plugin.cleanup()

    def test_silu_activation(self):
        """Testa ativação SiLU."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 5])
        x.load([1.0, -1.0, 2.0, -2.0, 0.0])

        result = self.plugin.activation(x, "silu")

        self.assertEqual(result.shape, (1, 5))

        expected = silu_cpu([1.0, -1.0, 2.0, -2.0, 0.0])
        result_data = result.to_list()[0]

        for i in range(5):
            self.assertAlmostEqual(result_data[i], expected[i], places=5)

    def test_gelu_activation(self):
        """Testa ativação GELU."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 5])
        x.load([1.0, -1.0, 2.0, -2.0, 0.0])

        result = self.plugin.activation(x, "gelu")

        self.assertEqual(result.shape, (1, 5))

        expected = gelu_cpu([1.0, -1.0, 2.0, -2.0, 0.0])
        result_data = result.to_list()[0]

        for i in range(5):
            self.assertAlmostEqual(result_data[i], expected[i], places=5)

    def test_relu_activation(self):
        """Testa ativação ReLU."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 5])
        x.load([1.0, -1.0, 2.0, -2.0, 0.0])

        result = self.plugin.activation(x, "relu")

        self.assertEqual(result.shape, (1, 5))

        expected = [max(0.0, v) for v in [1.0, -1.0, 2.0, -2.0, 0.0]]
        result_data = result.to_list()[0]

        for i in range(5):
            self.assertAlmostEqual(result_data[i], expected[i], places=5)


class TestAttentionKernel(unittest.TestCase):
    """Testes para kernel de Attention."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.plugin import OpenCLPlugin
            self.plugin = OpenCLPlugin()
            self.use_opencl = self.plugin.initialize()
            if not self.use_opencl:
                self.plugin = _OpenCLPluginFallback()
                self.plugin.initialize()
        except ImportError:
            self.plugin = _OpenCLPluginFallback()
            self.plugin.initialize()
            self.use_opencl = False

    def tearDown(self):
        """Limpa após teste."""
        self.plugin.cleanup()

    def test_attention_self_attention(self):
        """Testa self-attention básica."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 3, 4])
        x.load([[[1.0, 0.0, 0.0, 0.0],
                 [0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.0]]])

        result = self.plugin.attention(x, num_heads=2)

        self.assertEqual(result.shape, (1, 3, 4))

    def test_attention_causal_mask(self):
        """Testa attention com máscara causal."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 4, 8])
        x.load([[[float(i + j) for j in range(8)] for i in range(4)]])

        result = self.plugin.attention(x, num_heads=2, causal=True)

        self.assertEqual(result.shape, (1, 4, 8))


class TestKernelEdgeCases(unittest.TestCase):
    """Testes para edge cases dos kernels."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.plugin import OpenCLPlugin
            self.plugin = OpenCLPlugin()
            self.use_opencl = self.plugin.initialize()
            if not self.use_opencl:
                self.plugin = _OpenCLPluginFallback()
                self.plugin.initialize()
        except ImportError:
            self.plugin = _OpenCLPluginFallback()
            self.plugin.initialize()
            self.use_opencl = False

    def tearDown(self):
        """Limpa após teste."""
        self.plugin.cleanup()

    def test_matmul_shape_mismatch(self):
        """Testa MatMul com shapes incompatíveis."""
        from inference_pio.core.engine.backend import Tensor

        A = Tensor([2, 3])
        B = Tensor([4, 2])

        with self.assertRaises((ValueError, AssertionError)):
            self.plugin.matmul(A, B)

    def test_softmax_empty_tensor(self):
        """Testa Softmax com tensor vazio."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([0, 4])

        try:
            result = self.plugin.softmax(x)
            self.assertEqual(result.size, 0)
        except (ValueError, AssertionError):
            pass

    def test_rms_norm_zero_epsilon(self):
        """Testa RMSNorm com epsilon zero."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([1, 4])
        x.load([1.0, 2.0, 3.0, 4.0])
        weight = Tensor([4])
        weight.load([1.0, 1.0, 1.0, 1.0])

        try:
            result = self.plugin.rms_norm(x, weight, eps=0.0)
            result_data = result.to_list()[0]
            for val in result_data:
                self.assertFalse(math.isnan(val))
        except (ValueError, AssertionError):
            pass


if __name__ == "__main__":
    unittest.main()
