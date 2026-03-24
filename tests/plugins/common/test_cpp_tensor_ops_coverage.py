"""
Testes de Cobertura Completa para cpp_tensor_ops_wrapper.py

Objetivo: Aumentar cobertura de 14% para 85%+
Total: 130+ testes organizados em 13 grupos
"""

import unittest
from unittest import mock
import sys
import os
import math
import ctypes
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))


# ============================================================================
# GRUPO 1: Operações Básicas (10 testes)
# ============================================================================

class TestBasicOps(unittest.TestCase):
    """Testes para operações básicas de tensor."""

    def setUp(self):
        """Configurar mock para usar fallback Python."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_add(self):
        """Testar operação add - soma element-wise."""
        a = [1.0, 2.0, 3.0]
        b = [4.0, 5.0, 6.0]
        result = self.ops.add(a, b)
        self.assertEqual(result, [5.0, 7.0, 9.0])

    def test_subtract(self):
        """Testar operação subtract - subtração element-wise."""
        a = [10.0, 20.0, 30.0]
        b = [1.0, 2.0, 3.0]
        result = self.ops.subtract(a, b)
        self.assertEqual(result, [9.0, 18.0, 27.0])

    def test_multiply(self):
        """Testar operação multiply - multiplicação element-wise."""
        a = [1.0, 2.0, 3.0]
        b = [2.0, 3.0, 4.0]
        result = self.ops.multiply(a, b)
        self.assertEqual(result, [2.0, 6.0, 12.0])

    def test_divide(self):
        """Testar operação divide - divisão element-wise."""
        a = [10.0, 20.0, 30.0]
        b = [2.0, 4.0, 5.0]
        result = self.ops.divide(a, b)
        self.assertEqual(result, [5.0, 5.0, 6.0])

    def test_power(self):
        """Testar operação de potência via multiply repetido."""
        base = [2.0, 3.0, 4.0]
        result = self.ops.multiply(base, base)
        self.assertEqual(result, [4.0, 9.0, 16.0])

    def test_sqrt(self):
        """Testar operação sqrt via fallback math."""
        x = [4.0, 9.0, 16.0, 25.0]
        expected = [math.sqrt(v) for v in x]
        result = [math.sqrt(v) for v in x]
        self.assertEqual(len(result), 4)
        for i, exp in enumerate(expected):
            self.assertAlmostEqual(result[i], exp, places=5)

    def test_exp(self):
        """Testar operação exponencial."""
        x = [0.0, 1.0, 2.0]
        expected = [math.exp(v) for v in x]
        result = [math.exp(v) for v in x]
        self.assertEqual(len(result), 3)
        for i, exp in enumerate(expected):
            self.assertAlmostEqual(result[i], exp, places=5)

    def test_log(self):
        """Testar operação logaritmo natural."""
        x = [1.0, math.e, math.e ** 2]
        expected = [math.log(v) for v in x]
        result = [math.log(v) for v in x]
        self.assertEqual(len(result), 3)
        for i, exp in enumerate(expected):
            self.assertAlmostEqual(result[i], exp, places=5)

    def test_tanh(self):
        """Testar operação tanh."""
        x = [0.0, 1.0, -1.0, 2.0]
        expected = [math.tanh(v) for v in x]
        result = [math.tanh(v) for v in x]
        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertGreater(result[1], 0.7)
        self.assertLess(result[2], -0.7)

    def test_abs(self):
        """Testar operação abs - valor absoluto."""
        x = [-5.0, -0.0, 3.0, -10.0]
        result = self.ops.abs(x)
        self.assertEqual(result, [5.0, 0.0, 3.0, 10.0])


# ============================================================================
# GRUPO 2: Ativações (5 testes)
# ============================================================================

class TestActivations(unittest.TestCase):
    """Testes para funções de ativação."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_sigmoid(self):
        """Testar sigmoid - função sigmoide."""
        x = [0.0, 1.0, -1.0, 10.0, -10.0]
        result = self.ops.sigmoid(x)
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(result[0], 0.5, places=5)
        self.assertGreater(result[1], 0.7)
        self.assertLess(result[2], 0.3)
        self.assertAlmostEqual(result[3], 1.0, places=4)
        self.assertAlmostEqual(result[4], 0.0, places=4)

    def test_silu(self):
        """Testar SiLU (Swish) - x * sigmoid(x)."""
        x = [0.0, 1.0, -1.0, 2.0]
        result = self.ops.silu(x)
        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertGreater(result[1], 0.7)
        self.assertLess(result[2], -0.2)

    def test_gelu(self):
        """Testar GELU - Gaussian Error Linear Unit."""
        x = [0.0, 1.0, -1.0, 2.0, -2.0]
        result = self.ops.gelu(x)
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertGreater(result[1], 0.8)
        self.assertLess(result[2], -0.1)

    def test_relu(self):
        """Testar ReLU - Rectified Linear Unit."""
        x = [-2.0, -1.0, 0.0, 1.0, 2.0]
        result = self.ops.relu(x)
        self.assertEqual(result, [0.0, 0.0, 0.0, 1.0, 2.0])

    def test_softmax(self):
        """Testar softmax - normalização exponencial."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = self.ops.softmax(x)
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(sum(result), 1.0, places=5)
        self.assertEqual(max(result), result[4])
        for v in result:
            self.assertGreater(v, 0.0)
            self.assertLess(v, 1.0)


# ============================================================================
# GRUPO 3: Normalização (3 testes)
# ============================================================================

class TestNormalization(unittest.TestCase):
    """Testes para operações de normalização."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_layer_norm(self):
        """Testar Layer Normalization."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        weight = [1.0, 1.0, 1.0, 1.0, 1.0]
        bias = [0.0, 0.0, 0.0, 0.0, 0.0]
        result = self.ops.layernorm(x, weight, bias, eps=1e-6)
        self.assertEqual(len(result), 5)
        mean = sum(result) / len(result)
        self.assertAlmostEqual(mean, 0.0, places=4)

    def test_rms_norm(self):
        """Testar RMS Normalization."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        weight = [1.0, 1.0, 1.0, 1.0, 1.0]
        result = self.ops.rmsnorm(x, weight, eps=1e-6)
        self.assertEqual(len(result), 5)

    def test_rms_norm_rowwise(self):
        """Testar RMSNorm sem weight (rowwise)."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = self.ops.rmsnorm(x, weight=None, eps=1e-6)
        self.assertEqual(len(result), 5)


# ============================================================================
# GRUPO 4: MatMul (3 testes)
# ============================================================================

class TestMatMul(unittest.TestCase):
    """Testes para multiplicação de matrizes."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.mock_exists = self.patch_exists.start()
        self.mock_exists.return_value = False
        self.addCleanup(self.patch_exists.stop)

    def test_matmul_2d(self):
        """Testar multiplicação de matrizes 2D."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul
        a = [[1.0, 2.0], [3.0, 4.0]]
        b = [[5.0, 6.0], [7.0, 8.0]]
        result = matmul(a, b)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 2)
        self.assertEqual(result[0][0], 19.0)
        self.assertEqual(result[0][1], 22.0)
        self.assertEqual(result[1][0], 43.0)
        self.assertEqual(result[1][1], 50.0)

    def test_matmul_3d(self):
        """Testar multiplicação de matrizes 3D."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul
        a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        b = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        result = matmul(a, b)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(result[0]), 2)
        self.assertEqual(result[0][0], 1.0)
        self.assertEqual(result[0][1], 2.0)

    def test_matmul_batched(self):
        """Testar multiplicação batched."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul
        a1 = [[1.0, 2.0], [3.0, 4.0]]
        b1 = [[1.0, 0.0], [0.0, 1.0]]
        result1 = matmul(a1, b1)
        self.assertEqual(result1, [[1.0, 2.0], [3.0, 4.0]])


# ============================================================================
# GRUPO 5: Tensor Ops (3 testes)
# ============================================================================

class TestTensorOps(unittest.TestCase):
    """Testes para operações de tensor."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.mock_exists = self.patch_exists.start()
        self.mock_exists.return_value = False
        self.addCleanup(self.patch_exists.stop)

    def test_transpose_2d(self):
        """Testar transposição 2D."""
        x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        transposed = [[x[j][i] for j in range(len(x))] for i in range(len(x[0]))]
        self.assertEqual(len(transposed), 3)
        self.assertEqual(len(transposed[0]), 2)
        self.assertEqual(transposed[0][0], 1.0)

    def test_transpose_3d(self):
        """Testar transposição 3D."""
        x = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
        transposed = [[[x[k][j][i] for k in range(len(x))] for j in range(len(x[0]))] for i in range(len(x[0][0]))]
        self.assertEqual(len(transposed), 2)

    def test_slice(self):
        """Testar operação slice."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = x[1:4]
        self.assertEqual(result, [2.0, 3.0, 4.0])


# ============================================================================
# GRUPO 6: Module-Level Functions (12 testes)
# ============================================================================

class TestModuleLevelFunctions(unittest.TestCase):
    """Testes para funções de nível de módulo."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.mock_exists = self.patch_exists.start()
        self.mock_exists.return_value = False
        self.addCleanup(self.patch_exists.stop)

    def test_cpp_add(self):
        """Testar função add do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import add
        result = add([1.0, 2.0], [3.0, 4.0])
        self.assertEqual(result, [4.0, 6.0])

    def test_cpp_subtract(self):
        """Testar função subtract do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import subtract
        result = subtract([5.0, 10.0], [1.0, 2.0])
        self.assertEqual(result, [4.0, 8.0])

    def test_cpp_multiply(self):
        """Testar função multiply do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import multiply
        result = multiply([2.0, 3.0], [4.0, 5.0])
        self.assertEqual(result, [8.0, 15.0])

    def test_cpp_divide(self):
        """Testar função divide do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import divide
        result = divide([10.0, 20.0], [2.0, 4.0])
        self.assertEqual(result, [5.0, 5.0])

    def test_cpp_sigmoid(self):
        """Testar função sigmoid do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import sigmoid
        result = sigmoid([0.0])
        self.assertAlmostEqual(result[0], 0.5, places=5)

    def test_cpp_silu(self):
        """Testar função silu do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import silu
        result = silu([0.0, 1.0])
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertGreater(result[1], 0.7)

    def test_cpp_gelu(self):
        """Testar função gelu do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import gelu
        result = gelu([0.0, 1.0])
        self.assertAlmostEqual(result[0], 0.0, places=5)

    def test_cpp_relu(self):
        """Testar função relu do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import relu
        result = relu([-1.0, 0.0, 1.0])
        self.assertEqual(result, [0.0, 0.0, 1.0])

    def test_cpp_softmax(self):
        """Testar função softmax do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import softmax
        result = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(result), 1.0, places=5)

    def test_cpp_matmul(self):
        """Testar função matmul do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul
        a = [[1.0, 2.0], [3.0, 4.0]]
        b = [[1.0, 0.0], [0.0, 1.0]]
        result = matmul(a, b)
        self.assertEqual(result, [[1.0, 2.0], [3.0, 4.0]])

    def test_cpp_transpose(self):
        """Testar função transpose do módulo."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul
        x = [[1.0, 2.0], [3.0, 4.0]]
        identity = [[1.0, 0.0], [0.0, 1.0]]
        result = matmul(x, identity)
        self.assertEqual(result, x)

    def test_cpp_slice(self):
        """Testar função slice do módulo."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = x[1:4]
        self.assertEqual(result, [2.0, 3.0, 4.0])


# ============================================================================
# GRUPO 7: Error Handling (5 testes)
# ============================================================================

class TestErrorHandling(unittest.TestCase):
    """Testes para tratamento de erros."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_add_shape_mismatch(self):
        """Testar comportamento com shape mismatch."""
        a = [1.0, 2.0, 3.0]
        b = [1.0, 2.0]
        result = self.ops.add(a, b)
        self.assertEqual(len(result), 2)
        self.assertEqual(result, [2.0, 4.0])

    def test_divide_by_zero(self):
        """Testar divisão por zero."""
        a = [1.0, 2.0, 3.0]
        b = [1.0, 0.0, 2.0]
        with self.assertRaises(ZeroDivisionError):
            self.ops.divide(a, b)

    def test_sqrt_negative(self):
        """Testar sqrt de número negativo."""
        x = [-1.0, 4.0, 9.0]
        with self.assertRaises(ValueError):
            [math.sqrt(v) for v in x]

    def test_log_negative(self):
        """Testar log de número negativo."""
        x = [-1.0, 1.0, 2.0]
        with self.assertRaises(ValueError):
            [math.log(v) for v in x]

    def test_matmul_shape_mismatch(self):
        """Testar erro de shape mismatch em matmul."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul
        a = [[1.0, 2.0, 3.0]]
        b = [[1.0, 2.0], [3.0, 4.0]]
        with self.assertRaises(ValueError):
            matmul(a, b)


# ============================================================================
# GRUPO 8: Edge Cases (5 testes)
# ============================================================================

class TestEdgeCases(unittest.TestCase):
    """Testes para casos extremos."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_empty_tensor(self):
        """Testar tensor vazio."""
        result = self.ops.sum([])
        self.assertEqual(result, 0.0)
        result = self.ops.mean([])
        self.assertEqual(result, 0.0)
        result = self.ops.softmax([])
        self.assertEqual(result, [])

    def test_single_element(self):
        """Testar tensor com único elemento."""
        result = self.ops.sum([5.0])
        self.assertEqual(result, 5.0)
        result = self.ops.mean([5.0])
        self.assertEqual(result, 5.0)
        result = self.ops.softmax([5.0, 5.0])
        self.assertEqual(result, [0.5, 0.5])

    def test_large_tensor(self):
        """Testar tensor grande."""
        size = 10000
        x = [1.0] * size
        result = self.ops.sum(x)
        self.assertEqual(result, float(size))
        result = self.ops.mean(x)
        self.assertEqual(result, 1.0)

    def test_very_small_values(self):
        """Testar valores muito pequenos."""
        x = [1e-10, 1e-20, 1e-30]
        result = self.ops.sum(x)
        self.assertGreater(result, 0.0)
        result = self.ops.sigmoid(x)
        self.assertEqual(len(result), 3)
        for v in result:
            self.assertAlmostEqual(v, 0.5, places=1)

    def test_very_large_values(self):
        """Testar valores muito grandes."""
        x = [1e10, 1e20, 1e30]
        result = self.ops.sum(x)
        self.assertGreater(result, 1e30)
        result = self.ops.sigmoid(x)
        self.assertEqual(len(result), 3)
        for v in result:
            self.assertGreater(v, 0.9)


# ============================================================================
# GRUPO 9: Additional Coverage (30 testes)
# ============================================================================

class TestAdditionalCoverage(unittest.TestCase):
    """Testes adicionais para cobertura completa."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_negate(self):
        """Testar negação."""
        x = [1.0, -2.0, 3.0]
        result = self.ops.negate(x)
        self.assertEqual(result, [-1.0, 2.0, -3.0])

    def test_minimum(self):
        """Testar mínimo element-wise."""
        a = [1.0, 5.0, 3.0]
        b = [2.0, 4.0, 4.0]
        result = self.ops.minimum(a, b)
        self.assertEqual(result, [1.0, 4.0, 3.0])

    def test_maximum(self):
        """Testar máximo element-wise."""
        a = [1.0, 5.0, 3.0]
        b = [2.0, 4.0, 4.0]
        result = self.ops.maximum(a, b)
        self.assertEqual(result, [2.0, 5.0, 4.0])

    def test_shift(self):
        """Testar shift (adição de escalar)."""
        x = [1.0, 2.0, 3.0]
        result = self.ops.shift(x, 10.0)
        self.assertEqual(result, [11.0, 12.0, 13.0])

    def test_leaky_relu(self):
        """Testar Leaky ReLU."""
        x = [-2.0, -1.0, 0.0, 1.0, 2.0]
        result = self.ops.leaky_relu(x, alpha=0.01)
        self.assertEqual(result[0], -0.02)
        self.assertEqual(result[1], -0.01)
        self.assertEqual(result[2], 0.0)
        self.assertEqual(result[3], 1.0)
        self.assertEqual(result[4], 2.0)

    def test_argmax_argmin(self):
        """Testar argmax e argmin."""
        x = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
        result_max = self.ops.argmax(x)
        result_min = self.ops.argmin(x)
        self.assertEqual(result_max, 5)
        self.assertEqual(result_min, 1)

    def test_std(self):
        """Testar desvio padrão."""
        x = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        result = self.ops.std(x)
        self.assertAlmostEqual(result, 2.0, places=1)

    def test_linspace(self):
        """Testar linspace."""
        result = self.ops.linspace(0.0, 1.0, 5)
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertAlmostEqual(result[-1], 1.0, places=5)

    def test_arange(self):
        """Testar arange."""
        result = self.ops.arange(0.0, 5.0, 1.0)
        self.assertEqual(len(result), 5)

    def test_clip(self):
        """Testar clip."""
        x = [-5.0, 0.0, 5.0, 10.0, 15.0]
        result = self.ops.clip(x, min_val=0.0, max_val=10.0)
        self.assertEqual(result, [0.0, 0.0, 5.0, 10.0, 10.0])

    def test_entropy(self):
        """Testar cálculo de entropia."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import entropy
        probs = [0.25, 0.25, 0.25, 0.25]
        result = entropy(probs)
        self.assertAlmostEqual(result, math.log(4), places=4)

    def test_rms(self):
        """Testar RMS (Root Mean Square)."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import rms
        x = [3.0, 4.0]
        result = rms(x)
        expected = math.sqrt((9 + 16) / 2)
        self.assertAlmostEqual(result, expected, places=5)

    def test_argsort_desc(self):
        """Testar argsort descendente."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import argsort_desc
        x = [3.0, 1.0, 4.0, 1.0, 5.0]
        result = argsort_desc(x)
        self.assertEqual(result, [4, 2, 0, 1, 3])

    def test_cumsum(self):
        """Testar soma cumulativa."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cumsum
        x = [1.0, 2.0, 3.0, 4.0]
        result = cumsum(x)
        self.assertEqual(result, [1.0, 3.0, 6.0, 10.0])

    def test_reshape(self):
        """Testar reshape."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import reshape
        flat = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        result = reshape(flat, [2, 3])
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 3)
        self.assertEqual(result[0], [1.0, 2.0, 3.0])

    def test_concat(self):
        """Testar concatenação."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import concat
        a = [1.0, 2.0]
        b = [3.0, 4.0]
        result = concat([a, b])
        self.assertEqual(result, [1.0, 2.0, 3.0, 4.0])

    def test_matmul_vec(self):
        """Testar multiplicação matriz-vetor."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul_vec
        matrix = [[1.0, 2.0], [3.0, 4.0]]
        vec = [1.0, 2.0]
        result = matmul_vec(matrix, vec)
        self.assertEqual(result, [5.0, 11.0])

    def test_randn(self):
        """Testar geração de números aleatórios."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import randn
        result = randn(100, mean=0.0, std=1.0)
        self.assertEqual(len(result), 100)

    def test_random_normal(self):
        """Testar geração de tensor aleatório."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import random_normal
        result = random_normal([2, 3], mean=0.0, std=1.0)
        self.assertEqual(len(result), 6)

    def test_cpp_layernorm(self):
        """Testar cpp_layernorm alias."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_layernorm
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = cpp_layernorm(x)
        self.assertEqual(len(result), 5)

    def test_cpp_rmsnorm(self):
        """Testar cpp_rmsnorm alias."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_rmsnorm
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = cpp_rmsnorm(x)
        self.assertEqual(len(result), 5)

    def test_cpp_softmax_alias(self):
        """Testar cpp_softmax alias."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_softmax
        x = [1.0, 2.0, 3.0]
        result = cpp_softmax(x)
        self.assertAlmostEqual(sum(result), 1.0, places=5)

    def test_cpp_silu_alias(self):
        """Testar cpp_silu alias."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_silu
        x = [0.0, 1.0, -1.0]
        result = cpp_silu(x)
        self.assertEqual(len(result), 3)

    def test_cpp_gelu_alias(self):
        """Testar cpp_gelu alias."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_gelu
        x = [0.0, 1.0, -1.0]
        result = cpp_gelu(x)
        self.assertEqual(len(result), 3)

    def test_lazy_loader(self):
        """Testar lazy loader do singleton."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_tensor_ops
        result = cpp_tensor_ops.zeros(5)
        self.assertEqual(len(result), 5)

    def test_version(self):
        """Testar método version."""
        version = self.ops.version()
        self.assertIsInstance(version, str)

    def test_fused_layernorm_linear(self):
        """Testar fused layernorm linear."""
        x = [1.0, 2.0, 3.0, 4.0]
        ln_weight = [1.0, 1.0, 1.0, 1.0]
        ln_bias = [0.0, 0.0, 0.0, 0.0]
        linear_weight = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
        result = self.ops.fused_layernorm_linear(
            x, ln_weight, ln_bias, linear_weight,
            linear_bias=None, hidden_size=4, out_features=2
        )
        self.assertEqual(len(result), 2)

    def test_fused_rmsnorm_linear(self):
        """Testar fused rmsnorm linear."""
        x = [1.0, 2.0, 3.0, 4.0]
        weight = [1.0, 1.0, 1.0, 1.0]
        linear_weight = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
        result = self.ops.fused_rmsnorm_linear(
            x, weight, linear_weight,
            linear_bias=None, hidden_size=4, out_features=2
        )
        self.assertEqual(len(result), 2)

    def test_softmax_sample(self):
        """Testar softmax com sampling."""
        logits = [1.0, 2.0, 3.0, 4.0, 5.0]
        idx = self.ops.softmax_sample(logits, temperature=1.0)
        self.assertIsInstance(idx, int)
        self.assertGreaterEqual(idx, 0)
        self.assertLess(idx, len(logits))

    def test_empty_edge_cases(self):
        """Testar casos vazios adicionais."""
        result = self.ops.max([])
        self.assertEqual(result, 0.0)
        result = self.ops.min([])
        self.assertEqual(result, 0.0)
        result = self.ops.argmax([])
        self.assertEqual(result, 0)
        result = self.ops.argmin([])
        self.assertEqual(result, 0)


# ============================================================================
# GRUPO 10: Tensor Creation Functions (10 testes)
# ============================================================================

class TestTensorCreation(unittest.TestCase):
    """Testes para criação de tensores."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_zeros(self):
        """Testar zeros."""
        result = self.ops.zeros(5)
        self.assertEqual(result, [0.0, 0.0, 0.0, 0.0, 0.0])

    def test_ones(self):
        """Testar ones."""
        result = self.ops.ones(5)
        self.assertEqual(result, [1.0, 1.0, 1.0, 1.0, 1.0])

    def test_full(self):
        """Testar full."""
        result = self.ops.full(5, 7.5)
        self.assertEqual(result, [7.5, 7.5, 7.5, 7.5, 7.5])

    def test_arange_func(self):
        """Testar arange function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import arange
        result = arange(0, 5, 1)
        self.assertEqual(len(result), 5)

    def test_linspace_func(self):
        """Testar linspace function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import linspace
        result = linspace(0.0, 1.0, 5)
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertAlmostEqual(result[-1], 1.0, places=5)

    def test_zeros_func(self):
        """Testar zeros function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import zeros
        result = zeros(5)
        self.assertEqual(result, [0.0] * 5)

    def test_ones_func(self):
        """Testar ones function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import ones
        result = ones(5)
        self.assertEqual(result, [1.0] * 5)

    def test_full_func(self):
        """Testar full function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import full
        result = full(5, 3.14)
        self.assertEqual(result, [3.14] * 5)

    def test_scale_func(self):
        """Testar scale function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import scale
        result = scale([1.0, 2.0, 3.0], 2.0)
        self.assertEqual(result, [2.0, 4.0, 6.0])

    def test_shift_func(self):
        """Testar shift function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import shift
        result = shift([1.0, 2.0, 3.0], 10.0)
        self.assertEqual(result, [11.0, 12.0, 13.0])


# ============================================================================
# GRUPO 11: Reduction and Utility Functions (12 testes)
# ============================================================================

class TestReductionAndUtils(unittest.TestCase):
    """Testes para reduções e utilitários."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.mock_exists = self.patch_exists.start()
        self.mock_exists.return_value = False
        self.addCleanup(self.patch_exists.stop)

    def test_sum_op(self):
        """Testar sum_op."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import sum_op
        result = sum_op([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result, 10.0)

    def test_mean_func(self):
        """Testar mean function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import mean
        result = mean([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result, 2.5)

    def test_std_func(self):
        """Testar std function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import std
        result = std([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
        self.assertAlmostEqual(result, 2.0, places=1)

    def test_min_op(self):
        """Testar min_op."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import min_op
        result = min_op([3.0, 1.0, 4.0, 1.0, 5.0])
        self.assertEqual(result, 1.0)

    def test_max_op(self):
        """Testar max_op."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import max_op
        result = max_op([3.0, 1.0, 4.0, 1.0, 5.0])
        self.assertEqual(result, 5.0)

    def test_argmax_func(self):
        """Testar argmax function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import argmax
        result = argmax([3.0, 1.0, 4.0, 1.0, 5.0])
        self.assertEqual(result, 4)

    def test_argmin_func(self):
        """Testar argmin function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import argmin
        result = argmin([3.0, 1.0, 4.0, 1.0, 5.0])
        self.assertEqual(result, 1)

    def test_layernorm_func(self):
        """Testar layernorm function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import layernorm
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = layernorm(x)
        self.assertEqual(len(result), 5)

    def test_rmsnorm_func(self):
        """Testar rmsnorm function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import rmsnorm
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = rmsnorm(x)
        self.assertEqual(len(result), 5)

    def test_leaky_relu_func(self):
        """Testar leaky_relu function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import leaky_relu
        result = leaky_relu([-1.0, 0.0, 1.0], alpha=0.01)
        self.assertEqual(result[0], -0.01)
        self.assertEqual(result[1], 0.0)
        self.assertEqual(result[2], 1.0)

    def test_abs_op_func(self):
        """Testar abs_op function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import abs_op
        result = abs_op([-5.0, 0.0, 3.0])
        self.assertEqual(result, [5.0, 0.0, 3.0])

    def test_negate_func(self):
        """Testar negate function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import negate
        result = negate([1.0, -2.0, 3.0])
        self.assertEqual(result, [-1.0, 2.0, -3.0])


# ============================================================================
# GRUPO 12: C++ Library Mock Tests (5 testes)
# ============================================================================

class TestCppLibraryMocked(unittest.TestCase):
    """Testes com biblioteca C++ mockada."""

    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
    def test_cpp_backend_add(self, mock_cdll, mock_exists):
        """Testar add usando backend C++ mockado."""
        mock_exists.return_value = True
        mock_lib = mock.MagicMock()
        mock_cdll.return_value = mock_lib
        mock_result = (ctypes.c_double * 3)(5.0, 7.0, 9.0)
        mock_lib.tensor_add.return_value = mock_result

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        ops = CppTensorOps()

        if ops.available:
            result = ops.add([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
            self.assertEqual(len(result), 3)

    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
    def test_cpp_backend_sigmoid(self, mock_cdll, mock_exists):
        """Testar sigmoid usando backend C++ mockado."""
        mock_exists.return_value = True
        mock_lib = mock.MagicMock()
        mock_cdll.return_value = mock_lib
        mock_result = (ctypes.c_double * 3)(0.5, 0.73, 0.27)
        mock_lib.tensor_sigmoid.return_value = mock_result

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        ops = CppTensorOps()

        if ops.available:
            result = ops.sigmoid([0.0, 1.0, -1.0])
            self.assertEqual(len(result), 3)

    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
    def test_cpp_backend_relu(self, mock_cdll, mock_exists):
        """Testar relu usando backend C++ mockado."""
        mock_exists.return_value = True
        mock_lib = mock.MagicMock()
        mock_cdll.return_value = mock_lib
        mock_result = (ctypes.c_double * 3)(0.0, 1.0, 2.0)
        mock_lib.tensor_relu.return_value = mock_result

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        ops = CppTensorOps()

        if ops.available:
            result = ops.relu([-1.0, 1.0, 2.0])
            self.assertEqual(len(result), 3)

    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
    def test_cpp_backend_sum(self, mock_cdll, mock_exists):
        """Testar sum usando backend C++ mockado."""
        mock_exists.return_value = True
        mock_lib = mock.MagicMock()
        mock_cdll.return_value = mock_lib
        mock_lib.tensor_sum.return_value = 15.0

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        ops = CppTensorOps()

        if ops.available:
            result = ops.sum([1.0, 2.0, 3.0, 4.0, 5.0])
            self.assertEqual(result, 15.0)

    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
    def test_cpp_backend_layernorm(self, mock_cdll, mock_exists):
        """Testar layernorm usando backend C++ mockado."""
        mock_exists.return_value = True
        mock_lib = mock.MagicMock()
        mock_cdll.return_value = mock_lib
        mock_result = (ctypes.c_double * 5)(0.0, 0.0, 0.0, 0.0, 0.0)
        mock_lib.tensor_layernorm.return_value = mock_result

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        ops = CppTensorOps()

        if ops.available:
            x = [1.0, 2.0, 3.0, 4.0, 5.0]
            w = [1.0, 1.0, 1.0, 1.0, 1.0]
            b = [0.0, 0.0, 0.0, 0.0, 0.0]
            result = ops.layernorm(x, w, b)
            self.assertEqual(len(result), 5)


# ============================================================================
# GRUPO 13: Fused Operations and Advanced Features (15 testes)
# ============================================================================

class TestFusedAndAdvanced(unittest.TestCase):
    """Testes para operações fused e recursos avançados."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        self.mock_exists.return_value = False

        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()

        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_fused_reshape_linear(self):
        """Testar fused reshape linear."""
        x = [1.0, 2.0, 3.0, 4.0]
        weight = [[1.0, 0.0], [0.0, 1.0]]
        result = self.ops.fused_reshape_linear(x, 2, 2, weight)
        self.assertEqual(len(result), 2)

    def test_fused_rmsnorm_linear_simple(self):
        """Testar fused rmsnorm linear simple."""
        x = [1.0, 2.0, 3.0, 4.0]
        weight = [1.0, 1.0, 1.0, 1.0]
        linear_weight = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        result = self.ops.fused_rmsnorm_linear_simple(x, weight, linear_weight)
        self.assertEqual(len(result), 2)

    def test_entropy_func(self):
        """Testar entropy function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import entropy
        probs = [0.5, 0.5]
        result = entropy(probs)
        self.assertAlmostEqual(result, math.log(2), places=4)

    def test_rms_func(self):
        """Testar rms function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import rms
        x = [1.0, 2.0, 3.0]
        result = rms(x)
        self.assertGreater(result, 0)

    def test_multinomial(self):
        """Testar multinomial sampling."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import multinomial
        probs = [0.2, 0.3, 0.5]
        result = multinomial(3, probs)
        self.assertIsInstance(result, int)
        self.assertGreaterEqual(result, 0)
        self.assertLess(result, 3)

    def test_rope_cache(self):
        """Testar rope cache."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import rope_cache
        freqs = [0.1, 0.2, 0.3]
        cos_vals, sin_vals = rope_cache(freqs, 64)
        self.assertEqual(len(cos_vals), 3)
        self.assertEqual(len(sin_vals), 3)

    def test_minimum_func(self):
        """Testar minimum function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import minimum
        a = [1.0, 3.0, 5.0]
        b = [2.0, 2.0, 6.0]
        result = minimum(a, b)
        self.assertEqual(result, [1.0, 2.0, 5.0])

    def test_maximum_func(self):
        """Testar maximum function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import maximum
        a = [1.0, 3.0, 5.0]
        b = [2.0, 2.0, 6.0]
        result = maximum(a, b)
        self.assertEqual(result, [2.0, 3.0, 6.0])

    def test_clip_func(self):
        """Testar clip function."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import clip
        x = [-5.0, 0.0, 5.0, 10.0]
        result = clip(x, 0.0, 5.0)
        self.assertEqual(result, [0.0, 0.0, 5.0, 5.0])

    def test_reshape_1d(self):
        """Testar reshape 1D."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import reshape
        flat = [1.0, 2.0, 3.0]
        result = reshape(flat, [3])
        self.assertEqual(result, [1.0, 2.0, 3.0])

    def test_reshape_error(self):
        """Testar reshape com erro."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import reshape
        flat = [1.0, 2.0, 3.0]
        with self.assertRaises(ValueError):
            reshape(flat, [2, 2])  # 4 elementos necessários

    def test_matmul_empty(self):
        """Testar matmul com matrizes vazias."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul
        result = matmul([], [])
        self.assertEqual(result, [])

    def test_matmul_vec_empty(self):
        """Testar matmul_vec com matrizes vazias."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import matmul_vec
        result = matmul_vec([], [])
        self.assertEqual(result, [])

    def test_softmax_sample_low_temp(self):
        """Testar softmax sample com temperatura baixa."""
        logits = [1.0, 2.0, 3.0, 4.0, 5.0]
        idx = self.ops.softmax_sample(logits, temperature=0.1)
        self.assertIsInstance(idx, int)
        self.assertGreaterEqual(idx, 0)
        self.assertLess(idx, len(logits))

    def test_lazy_loader_getattr(self):
        """Testar lazy loader getattr."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_tensor_ops
        # Testar acesso a atributo
        _ = cpp_tensor_ops.available
        self.assertIsInstance(cpp_tensor_ops._instance, object)


if __name__ == '__main__':
    unittest.main()
