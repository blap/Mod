"""
Testes Unitários para cpp_tensor_ops_wrapper.py

Cobertura esperada: >85%
"""

import unittest
from unittest import mock
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))


class TestCppTensorOpsInit(unittest.TestCase):
    """Testes para inicialização do CppTensorOps."""

    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
    def test_init_library_not_found(self, mock_cdll, mock_exists):
        """Testar inicialização quando DLL não é encontrada."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        
        mock_exists.return_value = False
        
        ops = CppTensorOps()
        
        self.assertFalse(ops.available)
        self.assertIsNone(ops.lib)

    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
    @mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
    def test_init_dll_load_failure(self, mock_cdll, mock_exists):
        """Testar falha ao carregar DLL."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        
        mock_exists.return_value = True
        mock_cdll.side_effect = OSError("DLL load failed")
        
        ops = CppTensorOps()
        
        self.assertFalse(ops.available)


class TestCppTensorOpsBasic(unittest.TestCase):
    """Testes para operações básicas."""

    def setUp(self):
        """Configurar mock para operações."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.patch_cdll = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.ctypes.CDLL')
        self.mock_exists = self.patch_exists.start()
        self.mock_cdll = self.patch_cdll.start()
        
        self.mock_exists.return_value = False  # Usar fallback Python
        
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import CppTensorOps
        self.ops = CppTensorOps()
        
        self.addCleanup(self.patch_exists.stop)
        self.addCleanup(self.patch_cdll.stop)

    def test_add(self):
        """Testar operação add."""
        a = [1.0, 2.0, 3.0]
        b = [4.0, 5.0, 6.0]
        
        result = self.ops.add(a, b)
        
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], 5.0)
        self.assertEqual(result[1], 7.0)
        self.assertEqual(result[2], 9.0)

    def test_subtract(self):
        """Testar operação subtract."""
        a = [4.0, 5.0, 6.0]
        b = [1.0, 2.0, 3.0]
        
        result = self.ops.subtract(a, b)
        
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], 3.0)
        self.assertEqual(result[1], 3.0)
        self.assertEqual(result[2], 3.0)

    def test_multiply(self):
        """Testar operação multiply."""
        a = [1.0, 2.0, 3.0]
        b = [2.0, 3.0, 4.0]
        
        result = self.ops.multiply(a, b)
        
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], 2.0)
        self.assertEqual(result[1], 6.0)
        self.assertEqual(result[2], 12.0)

    def test_divide(self):
        """Testar operação divide."""
        a = [6.0, 12.0, 18.0]
        b = [2.0, 3.0, 6.0]
        
        result = self.ops.divide(a, b)
        
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], 3.0)
        self.assertEqual(result[1], 4.0)
        self.assertEqual(result[2], 3.0)

    def test_scale(self):
        """Testar operação scale."""
        a = [1.0, 2.0, 3.0]
        scalar = 2.0
        
        result = self.ops.scale(a, scalar)
        
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], 2.0)
        self.assertEqual(result[1], 4.0)
        self.assertEqual(result[2], 6.0)


class TestCppTensorOpsActivations(unittest.TestCase):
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
        """Testar função sigmoid."""
        x = [0.0, 1.0, -1.0]
        
        result = self.ops.sigmoid(x)
        
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result[0], 0.5, places=5)
        self.assertGreater(result[1], 0.7)
        self.assertLess(result[2], 0.3)

    def test_silu(self):
        """Testar função SiLU."""
        x = [0.0, 1.0, -1.0]
        
        result = self.ops.silu(x)
        
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertGreater(result[1], 0.7)
        self.assertLess(result[2], -0.2)

    def test_gelu(self):
        """Testar função GELU."""
        x = [0.0, 1.0, -1.0]
        
        result = self.ops.gelu(x)
        
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result[0], 0.0, places=5)

    def test_softmax(self):
        """Testar função softmax."""
        x = [1.0, 2.0, 3.0]
        
        result = self.ops.softmax(x)
        
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(sum(result), 1.0, places=5)
        self.assertEqual(max(result), result[2])

    def test_relu(self):
        """Testar função ReLU."""
        x = [-1.0, 0.0, 1.0, 2.0]
        
        result = self.ops.relu(x)
        
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0], 0.0)
        self.assertEqual(result[1], 0.0)
        self.assertEqual(result[2], 1.0)
        self.assertEqual(result[3], 2.0)


class TestCppTensorOpsReductions(unittest.TestCase):
    """Testes para operações de redução."""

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

    def test_sum(self):
        """Testar operação sum."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        result = self.ops.sum(x)
        
        self.assertEqual(result, 15.0)

    def test_mean(self):
        """Testar operação mean."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        result = self.ops.mean(x)
        
        self.assertEqual(result, 3.0)

    def test_max(self):
        """Testar operação max."""
        x = [1.0, 5.0, 3.0, 2.0, 4.0]
        
        result = self.ops.max(x)
        
        self.assertEqual(result, 5.0)

    def test_min(self):
        """Testar operação min."""
        x = [3.0, 1.0, 4.0, 2.0, 5.0]
        
        result = self.ops.min(x)
        
        self.assertEqual(result, 1.0)

    def test_std(self):
        """Testar operação standard deviation."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        result = self.ops.std(x)
        
        self.assertAlmostEqual(result, 1.414, places=2)


class TestCppTensorOpsCreation(unittest.TestCase):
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
        """Testar criação de zeros."""
        result = self.ops.zeros(5)
        
        self.assertEqual(len(result), 5)
        self.assertEqual(result, [0.0, 0.0, 0.0, 0.0, 0.0])

    def test_ones(self):
        """Testar criação de ones."""
        result = self.ops.ones(5)
        
        self.assertEqual(len(result), 5)
        self.assertEqual(result, [1.0, 1.0, 1.0, 1.0, 1.0])

    def test_full(self):
        """Testar criação de tensor preenchido."""
        result = self.ops.full(5, 7.5)
        
        self.assertEqual(len(result), 5)
        self.assertEqual(result, [7.5, 7.5, 7.5, 7.5, 7.5])

    def test_arange(self):
        """Testar criação de arange."""
        result = self.ops.arange(0, 5, 1)
        
        self.assertEqual(len(result), 5)
        self.assertEqual(result, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_linspace(self):
        """Testar criação de linspace."""
        result = self.ops.linspace(0.0, 1.0, 5)
        
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertAlmostEqual(result[-1], 1.0, places=5)


class TestCppTensorOpsNormalization(unittest.TestCase):
    """Testes para normalização."""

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

    def test_layernorm(self):
        """Testar LayerNorm."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        result = self.ops.layernorm(x)
        
        self.assertEqual(len(result), 5)

    def test_rmsnorm(self):
        """Testar RMSNorm."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        result = self.ops.rmsnorm(x)
        
        self.assertEqual(len(result), 5)


class TestCppTensorOpsMisc(unittest.TestCase):
    """Testes para operações diversas."""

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

    def test_clip(self):
        """Testar operação clip."""
        x = [-1.0, 0.0, 1.0, 2.0, 3.0]
        
        result = self.ops.clip(x, min_val=0.0, max_val=2.0)
        
        self.assertEqual(result[0], 0.0)
        self.assertEqual(result[1], 0.0)
        self.assertEqual(result[2], 1.0)
        self.assertEqual(result[3], 2.0)
        self.assertEqual(result[4], 2.0)

    def test_argmax(self):
        """Testar operação argmax."""
        x = [1.0, 3.0, 2.0, 5.0, 4.0]
        
        result = self.ops.argmax(x)
        
        self.assertEqual(result, 3)

    def test_argmin(self):
        """Testar operação argmin."""
        x = [3.0, 1.0, 4.0, 2.0, 5.0]
        
        result = self.ops.argmin(x)
        
        self.assertEqual(result, 1)


class TestCppTensorOpsErrorHandling(unittest.TestCase):
    """Testes para error handling."""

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

    def test_empty_list(self):
        """Testar lista vazia."""
        result = self.ops.sum([])
        
        self.assertEqual(result, 0.0)

    def test_single_element(self):
        """Testar elemento único."""
        result = self.ops.sum([5.0])
        
        self.assertEqual(result, 5.0)


class TestFunctionalAPI(unittest.TestCase):
    """Testes para API funcional."""

    def setUp(self):
        """Configurar mock."""
        self.patch_exists = mock.patch('inference_pio.plugins.common.cpp_tensor_ops_wrapper.os.path.exists')
        self.mock_exists = self.patch_exists.start()
        self.mock_exists.return_value = False
        
        self.addCleanup(self.patch_exists.stop)

    def test_module_add(self):
        """Testar add via API funcional."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import add
        
        result = add([1.0, 2.0], [3.0, 4.0])
        self.assertEqual(result, [4.0, 6.0])

    def test_module_sigmoid(self):
        """Testar sigmoid via API funcional."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import sigmoid
        
        result = sigmoid([0.0])
        self.assertAlmostEqual(result[0], 0.5, places=5)

    def test_module_softmax(self):
        """Testar softmax via API funcional."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import softmax
        
        result = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(result), 1.0, places=5)

    def test_module_zeros(self):
        """Testar zeros via API funcional."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import zeros
        
        result = zeros(5)
        self.assertEqual(len(result), 5)
        self.assertEqual(result, [0.0] * 5)

    def test_module_cumsum(self):
        """Testar cumsum via API funcional."""
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cumsum
        
        result = cumsum([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result, [1.0, 3.0, 6.0, 10.0])


if __name__ == '__main__':
    unittest.main()
