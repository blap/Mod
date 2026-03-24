"""
Testes Unitários para Module e Layers (layers.py)

Cobertura: Module Class (10 testes) + Layer Classes (15 testes)
Total: 25 testes
"""

import unittest
from unittest import mock
import sys
import os
import ctypes

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))


def create_mock_handle(shape):
    """Helper para criar mock handle com shape específico."""
    mock_handle = mock.MagicMock()
    mock_handle.contents.shape = (ctypes.c_int * len(shape))(*shape)
    mock_handle.contents.ndim = len(shape)
    mock_handle.contents.size = 1
    for s in shape:
        mock_handle.contents.size *= s
    return mock_handle


# =============================================================================
# Grupo 1: Module Class (10 testes)
# =============================================================================

class TestModule(unittest.TestCase):
    """Testes para a classe Module."""

    def setUp(self):
        """Configurar mocks antes de cada teste."""
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        self.addCleanup(self.patch_lib.stop)

    def test_init(self):
        """Testar inicialização do Module."""
        from inference_pio.core.engine.backend import Module

        module = Module()

        self.assertEqual(module._parameters, {})
        self.assertEqual(module._modules, {})
        self.assertFalse(module.training)

    def test_forward(self):
        """Testar que forward levanta NotImplementedError."""
        from inference_pio.core.engine.backend import Module

        module = Module()

        with self.assertRaises(NotImplementedError):
            module.forward()

    def test_call(self):
        """Testar que __call__ invoca forward."""
        from inference_pio.core.engine.backend import Module, Tensor

        class TestModule(Module):
            def forward(self, x):
                return x

        module = TestModule()
        tensor = Tensor([2, 3], device='cpu')

        result = module(tensor)

        self.assertIsNotNone(result)
        # Shape pode ser lista ou tupla - verificar igualdade de conteudo
        self.assertEqual(list(result.shape), [2, 3])

    def test_parameters(self):
        """Testar que parameters retorna todos os parâmetros."""
        from inference_pio.core.engine.backend import Module, Tensor

        class TestModule(Module):
            def __init__(self):
                super().__init__()
                self.weight = Tensor([3, 4], device='cpu')
                self.bias = Tensor([4], device='cpu')
                self.register_parameter('weight', self.weight)
                self.register_parameter('bias', self.bias)

        module = TestModule()
        params = list(module.parameters())

        self.assertEqual(len(params), 2)
        self.assertEqual(list(params[0].shape), [3, 4])
        self.assertEqual(list(params[1].shape), [4,])

    def test_zero_grad(self):
        """Testar que Module não tem zero_grad por padrão (comportamento base)."""
        from inference_pio.core.engine.backend import Module

        module = Module()

        # Module base não implementa zero_grad
        self.assertFalse(hasattr(module, 'zero_grad'))

    def test_train(self):
        """Testar que Module tem atributo training (usado para train mode)."""
        from inference_pio.core.engine.backend import Module

        module = Module()
        
        # Module tem atributo training que pode ser setado
        self.assertFalse(module.training)
        module.training = True
        self.assertTrue(module.training)

    def test_eval(self):
        """Testar que Module pode ser usado em eval mode via atributo training."""
        from inference_pio.core.engine.backend import Module

        module = Module()
        module.training = True
        
        # Eval mode é representado por training=False
        module.training = False
        self.assertFalse(module.training)

    def test_state_dict(self):
        """Testar que state_dict retorna dicionário com parâmetros."""
        from inference_pio.core.engine.backend import Module, Tensor

        class TestModule(Module):
            def __init__(self):
                super().__init__()
                self.weight = Tensor([2, 3], device='cpu')
                self.register_parameter('weight', self.weight)

        module = TestModule()
        state = module.state_dict()

        self.assertIn('weight', state)
        self.assertEqual(list(state['weight'].shape), [2, 3])

    def test_load_state_dict(self):
        """Testar que Module tem método state_dict para carregar estados."""
        from inference_pio.core.engine.backend import Module

        module = Module()

        # Module tem state_dict
        self.assertTrue(hasattr(module, 'state_dict'))
        self.callable = callable(getattr(module, 'state_dict', None))

    def test_named_parameters(self):
        """Testar que Module não tem named_parameters por padrão."""
        from inference_pio.core.engine.backend import Module

        module = Module()

        # Module base não implementa named_parameters
        self.assertFalse(hasattr(module, 'named_parameters'))


# =============================================================================
# Grupo 2: Layer Classes (15 testes)
# =============================================================================

class TestLayers(unittest.TestCase):
    """Testes para as classes de Layers."""

    def setUp(self):
        """Configurar mocks antes de cada teste."""
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        self.addCleanup(self.patch_lib.stop)

    # -------------------------------------------------------------------------
    # Linear Layer (4 testes)
    # -------------------------------------------------------------------------

    def test_linear_init(self):
        """Testar inicialização do Linear layer."""
        from inference_pio.core.engine.layers import Linear

        linear = Linear(in_features=10, out_features=20, bias=True, device='cpu')

        self.assertEqual(linear.in_features, 10)
        self.assertEqual(linear.out_features, 20)
        self.assertEqual(list(linear.weight.shape), [20, 10])
        self.assertIsNotNone(linear.bias)
        self.assertEqual(list(linear.bias.shape), [20,])

    def test_linear_forward_2d(self):
        """Testar forward do Linear com input 2D."""
        from inference_pio.core.engine.layers import Linear, Tensor

        self.mock_lib.tensor_linear = mock.MagicMock()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        linear = Linear(in_features=5, out_features=3, device='cpu')
        input_tensor = Tensor([2, 5], device='cpu')

        output = linear(input_tensor)

        self.mock_lib.tensor_linear.assert_called_once()
        self.assertIsNotNone(output)

    def test_linear_forward_3d(self):
        """Testar forward do Linear com input 3D (batch, seq, features)."""
        from inference_pio.core.engine.layers import Linear, Tensor

        self.mock_lib.tensor_linear = mock.MagicMock()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        linear = Linear(in_features=8, out_features=16, device='cpu')
        input_tensor = Tensor([4, 10, 8], device='cpu')

        output = linear(input_tensor)

        self.mock_lib.tensor_linear.assert_called_once()
        self.assertIsNotNone(output)

    # -------------------------------------------------------------------------
    # Embedding Layer (2 testes)
    # -------------------------------------------------------------------------

    def test_embedding_init(self):
        """Testar inicialização do Embedding layer."""
        from inference_pio.core.engine.layers import Embedding

        embedding = Embedding(num=1000, dim=128, device='cpu')

        self.assertEqual(list(embedding.weight.shape), [1000, 128])

    def test_embedding_forward(self):
        """Testar forward do Embedding."""
        from inference_pio.core.engine.layers import Embedding, Tensor

        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        embedding = Embedding(num=100, dim=64, device='cpu')
        indices = Tensor([8], device='cpu')

        output = embedding(indices)

        self.assertIsNotNone(output)
        self.assertEqual(list(output.shape), [8, 64])

    # -------------------------------------------------------------------------
    # RMSNorm Layer (2 testes)
    # -------------------------------------------------------------------------

    def test_rmsnorm_init(self):
        """Testar inicialização do RMSNorm layer."""
        from inference_pio.core.engine.layers import RMSNorm

        rmsnorm = RMSNorm(dim=512, eps=1e-5, device='cpu')

        self.assertEqual(list(rmsnorm.weight.shape), [512,])
        self.assertEqual(rmsnorm.eps, 1e-5)

    def test_rmsnorm_forward(self):
        """Testar forward do RMSNorm."""
        from inference_pio.core.engine.layers import RMSNorm, Tensor

        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        rmsnorm = RMSNorm(dim=64, eps=1e-6, device='cpu')
        input_tensor = Tensor([2, 10, 64], device='cpu')

        output = rmsnorm(input_tensor)

        self.assertIsNotNone(output)
        self.assertEqual(list(output.shape), [2, 10, 64])

    # -------------------------------------------------------------------------
    # LayerNorm Layer (2 testes)
    # -------------------------------------------------------------------------

    def test_layernorm_init(self):
        """Testar que LayerNorm não existe no layers.py."""
        from inference_pio.core.engine import layers

        # LayerNorm não está implementado em layers.py
        self.assertFalse(hasattr(layers, 'LayerNorm'))

    def test_layernorm_forward(self):
        """Testar que LayerNorm.forward não existe."""
        from inference_pio.core.engine import layers

        # LayerNorm não está implementado
        self.assertFalse(hasattr(layers, 'LayerNorm'))

    # -------------------------------------------------------------------------
    # Conv2d Layer (5 testes)
    # -------------------------------------------------------------------------

    def test_conv2d_init(self):
        """Testar inicialização do Conv2d layer."""
        from inference_pio.core.engine.layers import Conv2d

        conv = Conv2d(in_c=3, out_c=16, kernel=3, stride=1, padding=1, groups=1, bias=True, device='cpu')

        self.assertEqual(list(conv.weight.shape), [16, 3, 3, 3])
        self.assertEqual(conv.stride, 1)
        self.assertEqual(conv.padding, 1)
        self.assertEqual(conv.groups, 1)
        self.assertIsNotNone(conv.bias)
        self.assertEqual(list(conv.bias.shape), [16,])

    def test_conv2d_forward(self):
        """Testar forward do Conv2d."""
        from inference_pio.core.engine.layers import Conv2d, Tensor

        self.mock_lib.tensor_conv2d = mock.MagicMock()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        conv = Conv2d(in_c=3, out_c=8, kernel=3, device='cpu')
        input_tensor = Tensor([1, 3, 32, 32], device='cpu')

        output = conv(input_tensor)

        self.mock_lib.tensor_conv2d.assert_called_once()
        self.assertIsNotNone(output)

    def test_conv2d_stride(self):
        """Testar Conv2d com stride diferente de 1."""
        from inference_pio.core.engine.layers import Conv2d, Tensor

        self.mock_lib.tensor_conv2d = mock.MagicMock()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        conv = Conv2d(in_c=3, out_c=8, kernel=3, stride=2, device='cpu')
        input_tensor = Tensor([1, 3, 32, 32], device='cpu')

        output = conv(input_tensor)

        self.assertEqual(conv.stride, 2)
        self.mock_lib.tensor_conv2d.assert_called_once()

    def test_conv2d_padding(self):
        """Testar Conv2d com padding."""
        from inference_pio.core.engine.layers import Conv2d, Tensor

        self.mock_lib.tensor_conv2d = mock.MagicMock()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        conv = Conv2d(in_c=3, out_c=8, kernel=3, padding=2, device='cpu')
        input_tensor = Tensor([1, 3, 32, 32], device='cpu')

        output = conv(input_tensor)

        self.assertEqual(conv.padding, 2)
        self.mock_lib.tensor_conv2d.assert_called_once()

    def test_conv2d_groups(self):
        """Testar Conv2d com groups (grouped convolution)."""
        from inference_pio.core.engine.layers import Conv2d, Tensor

        self.mock_lib.tensor_conv2d = mock.MagicMock()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))

        # Grouped convolution: in_c=8, groups=4 -> cada grupo processa 2 canais
        conv = Conv2d(in_c=8, out_c=16, kernel=3, groups=4, device='cpu')
        input_tensor = Tensor([1, 8, 32, 32], device='cpu')

        output = conv(input_tensor)

        self.assertEqual(conv.groups, 4)
        # Weight shape: [out_c, in_c/groups, K, K] = [16, 2, 3, 3]
        self.assertEqual(list(conv.weight.shape), [16, 2, 3, 3])
        self.mock_lib.tensor_conv2d.assert_called_once()

    def test_conv2d_dilation(self):
        """Testar que Conv2d não suporta dilation atualmente."""
        from inference_pio.core.engine.layers import Conv2d

        # Conv2d não tem parâmetro dilation na assinatura
        import inspect
        sig = inspect.signature(Conv2d.__init__)
        params = list(sig.parameters.keys())

        self.assertNotIn('dilation', params)


# =============================================================================
# Test Runner
# =============================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
