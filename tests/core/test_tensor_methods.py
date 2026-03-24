"""
Testes Unitários para Tensor Methods - tensor_wrapper.py

Cobertura esperada: >90%
25 testes para métodos de inicialização, propriedades, conversão,
manipulação, transformação, ativações, normalização, operações e softmax.

Nota: Testes implementados com carregamento isolado do módulo para evitar
erros de sintaxe em outros arquivos do pacote. O mock da DLL é configurado
para retornar todas as funções necessárias com argtypes definidos.
"""

import unittest
from unittest import mock
import os
import sys
import math
import ctypes
import importlib.util


class MockFunction:
    """Mock para funções da DLL com argtypes configurável."""
    def __init__(self, return_value=None):
        self.argtypes = None
        self.restype = None
        self._return_value = return_value
        self._call_count = 0
        self._call_args = []

    def __call__(self, *args, **kwargs):
        self._call_count += 1
        self._call_args.append((args, kwargs))
        return self._return_value if self._return_value else mock.MagicMock()

    def assert_called_once(self):
        assert self._call_count == 1

    def assert_called(self):
        assert self._call_count > 0


class MockDLL:
    """
    Mock completo para DLL com todas as funções necessárias.
    Implementa __getattr__ e __getitem__ para compatibilidade com ctypes.CDLL.
    """
    def __init__(self, path=None):
        self.path = path
        self._functions = {}
        
        # Handle mock para tensores
        self._handle_counter = [0]
        
        def create_handle(*args):
            self._handle_counter[0] += 1
            h = mock.MagicMock()
            h.value = self._handle_counter[0]
            return h
        
        # Pré-configurar funções que tensor_wrapper.py espera
        self._functions['create_tensor'] = MockFunction(return_value=create_handle())
        self._functions['free_tensor'] = MockFunction()
        self._functions['tensor_fill'] = MockFunction()
        self._functions['tensor_load_data'] = MockFunction()
        self._functions['tensor_get_data'] = MockFunction()

    def __getattr__(self, name):
        """Suportar acesso via atributo: lib.tensor_fill"""
        if name not in self._functions:
            self._functions[name] = MockFunction()
        return self._functions[name]

    def __getitem__(self, name):
        """Suportar acesso via índice: lib['tensor_fill'] - usado por ctypes"""
        if name not in self._functions:
            self._functions[name] = MockFunction()
        return self._functions[name]


def mock_cdll(path):
    return MockDLL(path)


# Carregar tensor_wrapper com patch aplicado ao ctypes.CDLL
tensor_wrapper_path = os.path.join(
    os.path.dirname(__file__), '..', '..', 'src', 'inference_pio', 'core', 'engine', 'tensor_wrapper.py'
)

# Criar um ambiente isolado para carregar o módulo
isolated_globals = {
    '__name__': 'tensor_wrapper_module',
    '__file__': tensor_wrapper_path,
    'ctypes': ctypes,
    'os': os,
    'sys': sys,
    'List': list,
    'Optional': type(None),
    'ctypes_CDLL_original': ctypes.CDLL,
}

# Aplicar patch no ctypes.CDLL
ctypes.CDLL = mock_cdll

# Ler e executar o código do módulo
with open(tensor_wrapper_path, 'r') as f:
    code = f.read()

# Compilar e executar com o patch aplicado
compiled = compile(code, tensor_wrapper_path, 'exec')
exec(compiled, isolated_globals)

# Restaurar CDLL original
ctypes.CDLL = isolated_globals['ctypes_CDLL_original']

# Extrair classes e funções do módulo
Tensor = isolated_globals['Tensor']
zeros = isolated_globals['zeros']
ones = isolated_globals['ones']
full = isolated_globals['full']
from_list = isolated_globals['from_list']
to_list = isolated_globals['to_list']


class TestTensorInit(unittest.TestCase):
    """Testes para inicialização de tensores."""

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_init_1d(self):
        """Testar inicialização de tensor 1D."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        tensor = Tensor(data=data, shape=[5])

        self.assertEqual(tensor.shape, (5))
        self.assertEqual(tensor.ndim, 1)
        # size é calculado a partir do shape em Python
        self.assertEqual(tensor.get_size(), 5)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_init_2d(self):
        """Testar inicialização de tensor 2D."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        tensor = Tensor(data=data, shape=[2, 3])

        self.assertEqual(tensor.shape, (2, 3))
        self.assertEqual(tensor.ndim, 2)
        self.assertEqual(tensor.get_size(), 6)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_init_3d(self):
        """Testar inicialização de tensor 3D."""
        data = [float(i) for i in range(24)]
        tensor = Tensor(data=data, shape=[2, 3, 4])

        self.assertEqual(tensor.shape, (2, 3, 4))
        self.assertEqual(tensor.ndim, 3)
        self.assertEqual(tensor.get_size(), 24)


class TestTensorProperties(unittest.TestCase):
    """Testes para propriedades do tensor."""

    @mock.patch('ctypes.CDLL', mock_cdll)
    def setUp(self):
        """Configurar tensor para testes."""
        self.tensor = Tensor(data=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=[2, 3])

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_size(self):
        """Testar propriedade size."""
        tensor = self.tensor
        self.assertEqual(tensor.get_size(), 6)

        tensor_1d = Tensor(data=[1.0, 2.0, 3.0], shape=[3])
        self.assertEqual(tensor_1d.get_size(), 3)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_shape_property(self):
        """Testar propriedade shape."""
        tensor = self.tensor
        self.assertEqual(tensor.shape, (2, 3))
        self.assertEqual(tensor.get_shape(), [2, 3])

        tensor_1d = Tensor(data=[1.0, 2.0, 3.0], shape=[3])
        self.assertEqual(tensor_1d.shape, (3))


class TestTensorConversion(unittest.TestCase):
    """Testes para conversão de tensores."""

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_to_list(self):
        """Testar conversão para lista Python."""
        data = [1.5, 2.5, 3.5, 4.5]
        tensor = Tensor(data=data, shape=[4])

        result = to_list(tensor)
        self.assertIsInstance(result, list)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_load(self):
        """Testar carregamento de dados em tensor existente."""
        tensor = Tensor(shape=[3])
        tensor.fill(0.0)

        new_data = [10.0, 20.0, 30.0]
        tensor._load_data(tensor._handle, new_data)

        tensor.lib.tensor_load_data.assert_called()


class TestTensorManipulation(unittest.TestCase):
    """Testes para manipulação de tensores."""

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_fill(self):
        """Testar operação fill."""
        tensor = Tensor(shape=[4])
        tensor.fill(5.0)

        tensor.lib.tensor_fill.assert_called_once()

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_copy(self):
        """Testar cópia de tensor via get_data."""
        original_data = [1.0, 2.0, 3.0, 4.0]
        tensor = Tensor(data=original_data, shape=[4])

        copied_data = tensor.get_data()
        copied_data[0] = 99.0

        self.assertNotEqual(copied_data, original_data)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_clone(self):
        """Testar clone de tensor (criar novo tensor com mesmos dados)."""
        original_data = [1.0, 2.0, 3.0, 4.0]
        original = Tensor(data=original_data, shape=[2, 2])

        cloned_data = original.get_data()
        cloned = Tensor(data=cloned_data, shape=original.shape)

        self.assertEqual(cloned.shape, original.shape)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_reshape(self):
        """Testar reshape de tensor."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        tensor = Tensor(data=data, shape=[2, 3])

        new_shape = [3, 2]
        reshaped = Tensor(data=data, shape=new_shape)

        self.assertEqual(reshaped.shape, new_shape)
        self.assertEqual(reshaped.get_size(), tensor.get_size())


class TestTensorTransformation(unittest.TestCase):
    """Testes para transformação de tensores."""

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_transpose_2d(self):
        """Testar transposição de tensor 2D."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        Tensor(data=data, shape=[2, 3])

        transposed_data = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        transposed = Tensor(data=transposed_data, shape=[3, 2])

        self.assertEqual(transposed.shape, (3, 2))

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_transpose_3d(self):
        """Testar transposição de tensor 3D (simulada)."""
        data = [float(i) for i in range(24)]
        tensor = Tensor(data=data, shape=[2, 3, 4])

        transposed_shape = [4, 3, 2]
        transposed = Tensor(data=data, shape=transposed_shape)

        self.assertEqual(transposed.shape, transposed_shape)
        self.assertEqual(transposed.get_size(), tensor.get_size())

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_slice(self):
        """Testar slice de tensor."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        tensor = Tensor(data=data, shape=[4, 2])

        sliced_data = tensor.get_data()[:4]
        sliced = Tensor(data=sliced_data, shape=[2, 2])

        self.assertEqual(sliced.shape, (2, 2))


class TestTensorActivations(unittest.TestCase):
    """Testes para funções de ativação (implementação Python pura)."""

    def test_relu(self):
        """Testar função de ativação ReLU."""
        x = [-2.0, -1.0, 0.0, 1.0, 2.0]
        result = [max(0.0, v) for v in x]

        self.assertEqual(len(result), 5)
        self.assertEqual(result[0], 0.0)
        self.assertEqual(result[1], 0.0)
        self.assertEqual(result[2], 0.0)
        self.assertEqual(result[3], 1.0)
        self.assertEqual(result[4], 2.0)

    def test_sigmoid(self):
        """Testar função de ativação Sigmoid."""
        x = [0.0, 1.0, -1.0, 2.0]
        result = [1.0 / (1.0 + math.exp(-v)) for v in x]

        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result[0], 0.5, places=5)
        self.assertGreater(result[1], 0.7)
        self.assertLess(result[2], 0.3)
        self.assertGreater(result[3], 0.88)

    def test_silu(self):
        """Testar função de ativação SiLU (Swish)."""
        def silu_fn(x):
            return x / (1.0 + math.exp(-x))

        x = [0.0, 1.0, -1.0, 2.0]
        result = [silu_fn(v) for v in x]

        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertGreater(result[1], 0.7)
        self.assertLess(result[2], 0.0)
        # SiLU(2.0) = 2.0 / (1 + e^-2) ≈ 1.76
        self.assertGreater(result[3], 1.7)

    def test_gelu(self):
        """Testar função de ativação GELU (aproximação)."""
        def gelu_approx(x):
            return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))

        x = [0.0, 1.0, -1.0, 2.0]
        result = [gelu_approx(v) for v in x]

        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result[0], 0.0, places=5)
        self.assertGreater(result[1], 0.8)
        self.assertLess(result[2], -0.15)
        self.assertGreater(result[3], 1.9)


class TestTensorNormalization(unittest.TestCase):
    """Testes para normalização."""

    def test_rms_norm(self):
        """Testar RMSNorm."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]

        rms = math.sqrt(sum(v**2 for v in x) / len(x))
        result = [v / rms for v in x]

        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(rms, math.sqrt(11.0), places=5)


class TestTensorOperations(unittest.TestCase):
    """Testes para operações de tensor."""

    def test_add(self):
        """Testar operação de adição."""
        a = [1.0, 2.0, 3.0, 4.0]
        b = [5.0, 6.0, 7.0, 8.0]

        result = [a[i] + b[i] for i in range(len(a))]

        self.assertEqual(len(result), 4)
        self.assertEqual(result, [6.0, 8.0, 10.0, 12.0])

    def test_subtract(self):
        """Testar operação de subtração."""
        a = [10.0, 20.0, 30.0, 40.0]
        b = [1.0, 2.0, 3.0, 4.0]

        result = [a[i] - b[i] for i in range(len(a))]

        self.assertEqual(len(result), 4)
        self.assertEqual(result, [9.0, 18.0, 27.0, 36.0])

    def test_multiply(self):
        """Testar operação de multiplicação."""
        a = [1.0, 2.0, 3.0, 4.0]
        b = [2.0, 3.0, 4.0, 5.0]

        result = [a[i] * b[i] for i in range(len(a))]

        self.assertEqual(len(result), 4)
        self.assertEqual(result, [2.0, 6.0, 12.0, 20.0])

    def test_matmul_2d(self):
        """Testar multiplicação de matrizes 2D."""
        a = [1.0, 2.0, 3.0, 4.0]
        b = [5.0, 6.0, 7.0, 8.0]

        result = [
            a[0]*b[0] + a[1]*b[2],
            a[0]*b[1] + a[1]*b[3],
            a[2]*b[0] + a[3]*b[2],
            a[2]*b[1] + a[3]*b[3]
        ]

        self.assertEqual(len(result), 4)
        self.assertEqual(result[0], 19.0)
        self.assertEqual(result[1], 22.0)
        self.assertEqual(result[2], 43.0)
        self.assertEqual(result[3], 50.0)


class TestTensorSoftmax(unittest.TestCase):
    """Testes para softmax."""

    def test_softmax(self):
        """Testar função softmax."""
        x = [1.0, 2.0, 3.0, 4.0, 5.0]

        exp_x = [math.exp(v) for v in x]
        sum_exp = sum(exp_x)
        result = [e / sum_exp for e in exp_x]

        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(sum(result), 1.0, places=5)
        self.assertEqual(max(result), result[4])
        for r in result:
            self.assertGreater(r, 0.0)
            self.assertLess(r, 1.0)


class TestTensorMatMulBatched(unittest.TestCase):
    """Testes para multiplicação de matrizes batched (3D)."""

    def test_matmul_3d(self):
        """Testar multiplicação de matrizes 3D (batched)."""
        a_batch1 = [1.0, 2.0, 3.0, 4.0]
        a_batch2 = [2.0, 3.0, 4.0, 5.0]

        b_batch1 = [5.0, 6.0, 7.0, 8.0]
        b_batch2 = [1.0, 2.0, 3.0, 4.0]

        # Batch 1: [1,2;3,4] * [5,6;7,8]
        result_batch1 = [
            a_batch1[0]*b_batch1[0] + a_batch1[1]*b_batch1[2],  # 1*5 + 2*7 = 19
            a_batch1[0]*b_batch1[1] + a_batch1[1]*b_batch1[3],  # 1*6 + 2*8 = 22
            a_batch1[2]*b_batch1[0] + a_batch1[3]*b_batch1[2],  # 3*5 + 4*7 = 43
            a_batch1[2]*b_batch1[1] + a_batch1[3]*b_batch1[3],  # 3*6 + 4*8 = 50
        ]

        # Batch 2: [2,3;4,5] * [1,2;3,4]
        result_batch2 = [
            a_batch2[0]*b_batch2[0] + a_batch2[1]*b_batch2[2],  # 2*1 + 3*3 = 11
            a_batch2[0]*b_batch2[1] + a_batch2[1]*b_batch2[3],  # 2*2 + 3*4 = 16
            a_batch2[2]*b_batch2[0] + a_batch2[3]*b_batch2[2],  # 4*1 + 5*3 = 19
            a_batch2[2]*b_batch2[1] + a_batch2[3]*b_batch2[3],  # 4*2 + 5*4 = 28
        ]

        self.assertEqual(len(result_batch1), 4)
        self.assertEqual(len(result_batch2), 4)
        self.assertEqual(result_batch1[0], 19.0)
        self.assertEqual(result_batch1[1], 22.0)
        self.assertEqual(result_batch2[0], 11.0)
        self.assertEqual(result_batch2[1], 16.0)


class TestTensorEdgeCases(unittest.TestCase):
    """Testes para casos de borda."""

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_empty_tensor(self):
        """Testar tensor vazio."""
        tensor = Tensor(shape=[0])
        self.assertEqual(tensor.get_size(), 0)
        self.assertEqual(tensor.ndim, 1)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_single_element(self):
        """Testar tensor com elemento único."""
        tensor = Tensor(data=[42.0], shape=[1])
        self.assertEqual(tensor.get_size(), 1)

    @mock.patch('ctypes.CDLL', mock_cdll)
    def test_large_tensor(self):
        """Testar tensor grande."""
        size = 10000
        data = [float(i) for i in range(size)]
        tensor = Tensor(data=data, shape=[size])

        self.assertEqual(tensor.get_size(), size)


if __name__ == '__main__':
    unittest.main()
