#!/usr/bin/env python3
"""
Testes de Cobertura para backend.py - Tensor Operations

Objetivo: Aumentar cobertura de 55% para 90%
Foco: Linhas não cobertas, edge cases, caminhos alternativos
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


def mock_plugin_manager():
    """Criar mock de plugin manager para testes OpenCL."""
    mock_pm = mock.MagicMock()
    mock_backend = mock.MagicMock()
    mock_backend.allocate.return_value = mock.MagicMock()
    mock_pm.return_value.active_backends = {'opencl:amd:0': mock_backend}
    return mock_pm, mock_backend


class TestLoadLibrary(unittest.TestCase):
    """Testes para função _load_library."""

    @mock.patch('inference_pio.core.engine.backend.os.path.exists')
    @mock.patch('inference_pio.core.engine.backend.ctypes.CDLL')
    def test_load_library_success(self, mock_cdll, mock_exists):
        """Testar carregamento de biblioteca com sucesso."""
        from inference_pio.core.engine.backend import _load_library

        mock_exists.return_value = True
        mock_cdll.return_value = mock.MagicMock()

        result = _load_library("libtensor_ops.so")

        self.assertIsNotNone(result)

    @mock.patch('inference_pio.core.engine.backend.os.path.exists')
    def test_load_library_not_found(self, mock_exists):
        """Testar carregamento de biblioteca não encontrada."""
        from inference_pio.core.engine.backend import _load_library

        mock_exists.return_value = False

        result = _load_library("nonexistent.so")

        self.assertIsNone(result)

    @mock.patch('inference_pio.core.engine.backend.os.path.exists')
    @mock.patch('inference_pio.core.engine.backend.ctypes.CDLL')
    def test_load_library_os_error(self, mock_cdll, mock_exists):
        """Testar OSError no carregamento de biblioteca."""
        from inference_pio.core.engine.backend import _load_library

        mock_exists.return_value = True
        mock_cdll.side_effect = OSError("Failed to load")

        result = _load_library("libtensor_ops.so")

        self.assertIsNone(result)


class TestSetupSigs(unittest.TestCase):
    """Testes para função _setup_sigs."""

    def test_setup_sigs_none_lib(self):
        """Testar _setup_sigs com lib None."""
        from inference_pio.core.engine.backend import _setup_sigs

        _setup_sigs(None)

    @mock.patch('inference_pio.core.engine.backend.ctypes.CDLL')
    def test_setup_sigs_basic(self, mock_cdll):
        """Testar configuração de sinais básicos."""
        from inference_pio.core.engine.backend import _setup_sigs

        lib = mock_cdll.return_value
        lib.create_tensor = mock.MagicMock()
        lib.tensor_load_data = mock.MagicMock()
        lib.tensor_get_data = mock.MagicMock()

        _setup_sigs(lib)

        self.assertIsNotNone(lib.create_tensor.argtypes)


class TestCUDAStream(unittest.TestCase):
    """Testes para classe CUDAStream."""

    @mock.patch('inference_pio.core.engine.backend._lib_cuda')
    def test_cuda_stream_init(self, mock_lib):
        """Testar inicialização do CUDAStream."""
        from inference_pio.core.engine.backend import CUDAStream

        mock_lib.create_stream.return_value = mock.MagicMock()
        stream = CUDAStream(mock_lib)

        self.assertIsNotNone(stream._handle)

    @mock.patch('inference_pio.core.engine.backend._lib_cuda')
    def test_cuda_stream_synchronize(self, mock_lib):
        """Testar sincronização do CUDAStream."""
        from inference_pio.core.engine.backend import CUDAStream

        mock_handle = mock.MagicMock()
        mock_lib.create_stream.return_value = mock_handle

        stream = CUDAStream(mock_lib)
        stream.synchronize()

        mock_lib.stream_synchronize.assert_called_once()

    @mock.patch('inference_pio.core.engine.backend._lib_cuda')
    def test_cuda_stream_context_manager(self, mock_lib):
        """Testar CUDAStream como context manager."""
        from inference_pio.core.engine.backend import CUDAStream

        mock_handle = mock.MagicMock()
        mock_lib.create_stream.return_value = mock_handle
        mock_lib.set_current_stream = mock.MagicMock()

        stream = CUDAStream(mock_lib)
        with stream:
            pass

        self.assertTrue(mock_lib.set_current_stream.called)


class TestPinnedMemory(unittest.TestCase):
    """Testes para funções de memória pinned."""

    @mock.patch('inference_pio.core.engine.backend._lib_cuda')
    def test_allocate_pinned_success(self, mock_lib):
        """Testar alocação de memória pinned."""
        from inference_pio.core.engine.backend import allocate_pinned

        mock_lib.allocate_pinned_memory.return_value = mock.MagicMock()
        result = allocate_pinned(1024)

        self.assertIsNotNone(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cuda')
    def test_allocate_pinned_no_attr(self, mock_lib):
        """Testar alocação sem atributo."""
        from inference_pio.core.engine.backend import allocate_pinned

        result = allocate_pinned(1024)

        self.assertIsNone(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cuda')
    def test_free_pinned(self, mock_lib):
        """Testar liberação de memória pinned."""
        from inference_pio.core.engine.backend import free_pinned

        mock_ptr = mock.MagicMock()
        free_pinned(mock_ptr)

        self.assertTrue(mock_lib.free_pinned_memory.called)


class TestTensorToDevice(unittest.TestCase):
    """Testes para método Tensor.to()."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_to_same_device(self, mock_lib):
        """Testar to() com mesmo dispositivo."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.return_value = create_mock_handle([2, 3])
        tensor = Tensor([2, 3], device='cpu')
        result = tensor.to('cpu')

        self.assertIs(result, tensor)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_to_list(self, mock_lib):
        """Testar to_list()."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.return_value = create_mock_handle([2, 3])
        mock_lib.tensor_get_data = mock.MagicMock(side_effect=lambda h, b, s: [1.0] * s)

        tensor = Tensor([2, 3], device='cpu')
        result = tensor.to_list()

        self.assertEqual(len(result), 6)


class TestTensorSwiGLU(unittest.TestCase):
    """Testes para operações SwiGLU."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_swiglu(self, mock_lib):
        """Testar operação swiglu."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_swiglu = mock.MagicMock()

        tensor = Tensor([2, 4], device='cpu')
        up_proj = Tensor([2, 4], device='cpu')
        result = tensor.swiglu(up_proj)

        self.assertIsNotNone(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_swiglu_fallback(self, mock_lib):
        """Testar swiglu com fallback."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_silu = mock.MagicMock()
        mock_lib.tensor_mul = mock.MagicMock()
        del mock_lib.tensor_swiglu

        tensor = Tensor([2, 4], device='cpu')
        up_proj = Tensor([2, 4], device='cpu')
        result = tensor.swiglu(up_proj)

        self.assertIsNotNone(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    @mock.patch('inference_pio.core.engine.backend.get_plugin_manager')
    def test_tensor_swiglu_opencl_not_impl(self, mock_pm, mock_lib):
        """Testar swiglu não implementado em OpenCL."""
        from inference_pio.core.engine.backend import Tensor

        mock_pm.return_value.active_backends = {'opencl:amd:0': mock.MagicMock()}
        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))

        tensor = Tensor([2, 4], device='opencl:amd:0')
        up_proj = Tensor([2, 4], device='opencl:amd:0')

        with self.assertRaises(NotImplementedError):
            tensor.swiglu(up_proj)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_fused_swiglu(self, mock_lib):
        """Testar fused_swiglu."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_fused_gate_up_swiglu = mock.MagicMock()

        tensor = Tensor([2, 8], device='cpu')
        result = tensor.fused_swiglu()

        self.assertEqual(result.shape, (2, 4))


class TestTensorPermute(unittest.TestCase):
    """Testes para operação permute."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_permute(self, mock_lib):
        """Testar permute."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_permute = mock.MagicMock()

        tensor = Tensor([2, 3], device='cpu')
        result = tensor.permute([1, 0])

        self.assertEqual(result.shape, (3, 2))

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_permute_dim_mismatch(self, mock_lib):
        """Testar permute com dimensão incorreta."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.return_value = create_mock_handle([2, 3])
        tensor = Tensor([2, 3], device='cpu')

        with self.assertRaises(ValueError):
            tensor.permute([0])

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_permute_not_impl(self, mock_lib):
        """Testar permute não implementado."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        del mock_lib.tensor_permute

        tensor = Tensor([2, 3], device='cpu')

        with self.assertRaises(NotImplementedError):
            tensor.permute([1, 0])


class TestTensorGatherScatter(unittest.TestCase):
    """Testes para operações gather e scatter."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_gather(self, mock_lib):
        """Testar gather."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_gather = mock.MagicMock()

        tensor = Tensor([4, 3], device='cpu')
        indices = Tensor([2], device='cpu')
        result = tensor.gather(indices, axis=0)

        self.assertIsNotNone(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_scatter_add(self, mock_lib):
        """Testar scatter_add."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_scatter_add = mock.MagicMock()

        tensor = Tensor([4, 3], device='cpu')
        indices = Tensor([2], device='cpu')
        src = Tensor([2, 3], device='cpu')

        tensor.scatter_add(indices, src, axis=0)

        self.assertTrue(mock_lib.tensor_scatter_add.called)


class TestTensorTopK(unittest.TestCase):
    """Testes para operação topk."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_topk(self, mock_lib):
        """Testar topk."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_topk = mock.MagicMock()

        tensor = Tensor([2, 10], device='cpu')
        values, indices = tensor.topk(k=5)

        self.assertIsNotNone(values)
        self.assertIsNotNone(indices)


class TestTensorLinear(unittest.TestCase):
    """Testes para operação linear."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_linear_with_bias(self, mock_lib):
        """Testar linear com bias."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_linear = mock.MagicMock()

        tensor = Tensor([2, 3], device='cpu')
        weight = Tensor([4, 3], device='cpu')
        bias = Tensor([4], device='cpu')

        result = tensor.linear(weight, bias)

        self.assertEqual(result.shape, (2, 4))

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_linear_shape_mismatch(self, mock_lib):
        """Testar linear com shape mismatch."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))

        tensor = Tensor([2, 5], device='cpu')
        weight = Tensor([4, 3], device='cpu')

        with self.assertRaises(ValueError):
            tensor.linear(weight)


class TestTensorConv2d(unittest.TestCase):
    """Testes para operação conv2d."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_conv2d_with_bias(self, mock_lib):
        """Testar conv2d com bias."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_conv2d = mock.MagicMock()

        tensor = Tensor([1, 3, 32, 32], device='cpu')
        weight = Tensor([16, 3, 3, 3], device='cpu')
        bias = Tensor([16], device='cpu')

        result = tensor.conv2d(weight, bias, stride=1, padding=1)

        self.assertEqual(result.shape, (1, 16, 32, 32))

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_conv2d_not_impl(self, mock_lib):
        """Testar conv2d não implementado."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        del mock_lib.tensor_conv2d

        tensor = Tensor([1, 3, 32, 32], device='cpu')
        weight = Tensor([16, 3, 3, 3], device='cpu')

        with self.assertRaises(NotImplementedError):
            tensor.conv2d(weight)


class TestTensorActivationFunctions(unittest.TestCase):
    """Testes para funções de ativação."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_gelu_fallback(self, mock_lib):
        """Testar gelu com fallback para silu."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_silu = mock.MagicMock()
        del mock_lib.tensor_gelu

        tensor = Tensor([2, 3], device='cpu')
        result = tensor.gelu()

        self.assertIsNotNone(result)


class TestTensorNormalization(unittest.TestCase):
    """Testes para normalização."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_fused_add_rms_norm_fallback(self, mock_lib):
        """Testar fused_add_rms_norm com fallback."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_add = mock.MagicMock()
        mock_lib.tensor_rms_norm = mock.MagicMock()
        del mock_lib.tensor_fused_add_rms_norm

        tensor = Tensor([2, 3], device='cpu')
        residual = Tensor([2, 3], device='cpu')
        weight = Tensor([3], device='cpu')

        result = tensor.fused_add_rms_norm(residual, weight, eps=1e-6)

        self.assertIsNotNone(result)


class TestTensorROPE(unittest.TestCase):
    """Testes para operações ROPE."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_rope(self, mock_lib):
        """Testar rope."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_rope = mock.MagicMock()

        q = Tensor([2, 4, 8], device='cpu')
        k = Tensor([2, 4, 8], device='cpu')
        cos = Tensor([100, 4], device='cpu')
        sin = Tensor([100, 4], device='cpu')

        out_q, out_k = q.rope(k, cos, sin)

        self.assertIsNotNone(out_q)
        self.assertIsNotNone(out_k)


class TestTensorDequantize(unittest.TestCase):
    """Testes para operação dequantize."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_dequantize(self, mock_lib):
        """Testar dequantize."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_dequantize = mock.MagicMock()

        tensor = Tensor([2, 3], device='cpu')
        scale = Tensor([2, 3], device='cpu')

        result = tensor.dequantize(scale)

        self.assertIsNotNone(result)


class TestTensorFusedSplitROPE(unittest.TestCase):
    """Testes para operação fused_split_rope."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_fused_split_rope(self, mock_lib):
        """Testar fused_split_rope."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_fused_split_rope = mock.MagicMock()

        tensor = Tensor([2, 4, 24], device='cpu')
        cos = Tensor([100, 4], device='cpu')
        sin = Tensor([100, 4], device='cpu')

        out_q, out_k, out_v = tensor.fused_split_rope(cos, sin, heads=2, head_dim=4)

        self.assertEqual(out_q.shape, (2, 4, 2, 4))

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_fused_split_rope_fallback(self, mock_lib):
        """Testar fused_split_rope com fallback."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_slice = mock.MagicMock()
        mock_lib.tensor_reshape = mock.MagicMock()
        mock_lib.tensor_rope = mock.MagicMock()
        del mock_lib.tensor_fused_split_rope

        tensor = Tensor([2, 4, 24], device='cpu')
        cos = Tensor([100, 4], device='cpu')
        sin = Tensor([100, 4], device='cpu')

        out_q, out_k, out_v = tensor.fused_split_rope(cos, sin, heads=2, head_dim=4)

        self.assertIsNotNone(out_q)


class TestTensorResizeImage(unittest.TestCase):
    """Testes para operação resize_image."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_resize_image(self, mock_lib):
        """Testar resize_image."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.image_resize_bilinear = mock.MagicMock()

        tensor = Tensor([3, 32, 32], device='cpu')
        result = tensor.resize_image(64, 64)

        self.assertEqual(result.shape, (3, 64, 64))

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_resize_image_invalid_ndim(self, mock_lib):
        """Testar resize_image com ndim inválido."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.return_value = create_mock_handle([2, 3])
        tensor = Tensor([2, 3], device='cpu')

        with self.assertRaises(ValueError):
            tensor.resize_image(64, 64)


class TestTensorMoEOperations(unittest.TestCase):
    """Testes para operações MoE."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_deltanet_recurrence(self, mock_lib):
        """Testar deltanet_recurrence."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_deltanet_recurrence = mock.MagicMock()

        tensor = Tensor([2, 4, 8], device='cpu')
        k = Tensor([2, 4, 8], device='cpu')
        v = Tensor([2, 4, 8], device='cpu')
        beta = Tensor([2, 4, 8], device='cpu')
        state = Tensor([2, 4, 8], device='cpu')

        result = tensor.deltanet_recurrence(k, v, beta, state)

        self.assertIsNotNone(result)


class TestModuleMethods(unittest.TestCase):
    """Testes para Module."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_module_forward_not_impl(self, mock_lib):
        """Testar Module.forward() não implementado."""
        from inference_pio.core.engine.backend import Module

        mock_lib.create_tensor.return_value = create_mock_handle([2, 3])
        module = Module()

        with self.assertRaises(NotImplementedError):
            module.forward()

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_module_call(self, mock_lib):
        """Testar Module.__call__()."""
        from inference_pio.core.engine.backend import Module, Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))

        class TestModule(Module):
            def forward(self, x):
                return x

        module = TestModule()
        tensor = Tensor([2, 3], device='cpu')
        result = module(tensor)

        self.assertIs(result, tensor)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_module_state_dict_with_submodule(self, mock_lib):
        """Testar Module.state_dict() com submodule."""
        from inference_pio.core.engine.backend import Module, Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))

        class ChildModule(Module):
            def __init__(self):
                super().__init__()
                self.child_weight = Tensor([2, 3], device='cpu')
                self.register_parameter('child_weight', self.child_weight)

        class ParentModule(Module):
            def __init__(self):
                super().__init__()
                self.weight = Tensor([3, 4], device='cpu')
                self.register_parameter('weight', self.weight)
                self.child = ChildModule()
                self._modules['child'] = self.child

        parent = ParentModule()
        state = parent.state_dict()

        self.assertIn('weight', state)
        self.assertIn('child.child_weight', state)


class TestLayerClasses(unittest.TestCase):
    """Testes para classes de Layer."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_linear_no_bias(self, mock_lib):
        """Testar Linear sem bias."""
        from inference_pio.core.engine.backend import Linear

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        linear = Linear(in_features=3, out_features=4, bias=False)

        self.assertIsNone(linear.bias)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_conv2d_no_bias(self, mock_lib):
        """Testar Conv2d sem bias."""
        from inference_pio.core.engine.backend import Conv2d

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        conv = Conv2d(in_channels=3, out_channels=16, kernel_size=3, bias=False)

        self.assertIsNone(conv.bias)


class TestFunctionalAPI(unittest.TestCase):
    """Testes para API funcional."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_cat_empty_list(self, mock_lib):
        """Testar cat com lista vazia."""
        from inference_pio.core.engine.backend import cat

        result = cat([])

        self.assertIsNone(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_zeros(self, mock_lib):
        """Testar zeros."""
        from inference_pio.core.engine.backend import zeros

        mock_lib.create_tensor.return_value = create_mock_handle([2, 3])
        mock_lib.tensor_fill = mock.MagicMock()

        result = zeros([2, 3], device='cpu')

        self.assertEqual(result.shape, (2, 3))


class TestScaledDotProductAttention(unittest.TestCase):
    """Testes para função scaled_dot_product_attention."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_sdpa_fallback(self, mock_lib):
        """Testar SDPA com fallback."""
        from inference_pio.core.engine.backend import scaled_dot_product_attention, Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_matmul = mock.MagicMock()
        mock_lib.tensor_softmax = mock.MagicMock()
        del mock_lib.tensor_scaled_dot_product_attention

        q = Tensor([2, 4, 8, 16], device='cpu')
        k = Tensor([2, 4, 8, 16], device='cpu')
        v = Tensor([2, 4, 8, 16], device='cpu')

        result = scaled_dot_product_attention(q, k, v)

        self.assertIsNotNone(result)


class TestPrecomputeFreqsCis(unittest.TestCase):
    """Testes para função precompute_freqs_cis."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_precompute_freqs_cis(self, mock_lib):
        """Testar precompute_freqs_cis."""
        from inference_pio.core.engine.backend import precompute_freqs_cis

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_precompute_freqs_cis = mock.MagicMock()

        cos, sin = precompute_freqs_cis(dim=64, end=100, theta=10000.0, device='cpu')

        self.assertIsNotNone(cos)
        self.assertIsNotNone(sin)


class TestLoadSafetensors(unittest.TestCase):
    """Testes para load_safetensors."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    @mock.patch('inference_pio.core.engine.backend.os.path.exists')
    def test_load_safetensors_no_lib(self, mock_exists, mock_lib):
        """Testar load_safetensors sem biblioteca."""
        from inference_pio.core.engine.backend import load_safetensors

        mock_exists.return_value = True

        with mock.patch('inference_pio.core.engine.backend._lib_cpu', None):
            result = load_safetensors('model.safetensors', {})
            self.assertFalse(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    @mock.patch('inference_pio.core.engine.backend.os.path.exists')
    def test_load_safetensors_file_not_found(self, mock_exists, mock_lib):
        """Testar load_safetensors com arquivo não encontrado."""
        from inference_pio.core.engine.backend import load_safetensors

        mock_exists.return_value = False
        result = load_safetensors('nonexistent.safetensors', {})

        self.assertFalse(result)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    @mock.patch('inference_pio.core.engine.backend.os.path.exists')
    def test_load_safetensors_open_ctx_failed(self, mock_exists, mock_lib):
        """Testar load_safetensors com falha ao abrir contexto."""
        from inference_pio.core.engine.backend import load_safetensors

        mock_exists.return_value = True
        mock_lib.open_safetensors.return_value = None

        result = load_safetensors('model.safetensors', {})

        self.assertFalse(result)


class TestTensorSetSliceDevice(unittest.TestCase):
    """Testes para tensor_set_slice_device."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_set_slice_with_tensor_indices_cpu_fallback(self, mock_lib):
        """Testar set_slice com Tensor indices fallback CPU."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_set_slice = mock.MagicMock()
        mock_lib.tensor_get_data = mock.MagicMock(side_effect=lambda h, b, s: [0, 0])
        del mock_lib.tensor_set_slice_device

        tensor = Tensor([4, 4], device='cpu')
        src = Tensor([2, 2], device='cpu')
        indices = Tensor([2], device='cpu')

        tensor.set_slice(src, indices)

        mock_lib.tensor_set_slice.assert_called_once()


class TestTensorSliceDevice(unittest.TestCase):
    """Testes para tensor_slice_device."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_slice_with_tensor_indices_cpu_fallback(self, mock_lib):
        """Testar slice com Tensor indices fallback CPU."""
        from inference_pio.core.engine.backend import Tensor

        mock_lib.create_tensor.side_effect = lambda s, n, d: create_mock_handle(list(s))
        mock_lib.tensor_slice = mock.MagicMock()
        mock_lib.tensor_get_data = mock.MagicMock(side_effect=lambda h, b, s: [0, 0])
        del mock_lib.tensor_slice_device

        tensor = Tensor([4, 4], device='cpu')
        indices = Tensor([2], device='cpu')

        result = tensor.slice(indices, [2, 2])

        self.assertIsNotNone(result)


if __name__ == '__main__':
    unittest.main()
