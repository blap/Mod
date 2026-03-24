"""
Testes Unitários para backend.py - Tensor Operations

Cobertura esperada: >90%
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


class TestTensorCreation(unittest.TestCase):
    """Testes para criação de tensores e propriedades básicas."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_creation_cpu(self, mock_lib):
        """Testar criação de tensor CPU."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_handle = create_mock_handle([2, 3])
        mock_lib.create_tensor.return_value = mock_handle
        
        tensor = Tensor([2, 3], device='cpu')
        
        mock_lib.create_tensor.assert_called_once()
        self.assertEqual(tensor.device, 'cpu')
        self.assertIsNotNone(tensor._handle)

    @mock.patch('inference_pio.core.engine.backend.HAS_CUDA', False)
    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_creation_cuda_fallback(self, mock_lib):
        """Testar fallback para CPU quando CUDA indisponível."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_handle = create_mock_handle([4])
        mock_lib.create_tensor.return_value = mock_handle
        
        tensor = Tensor([4], device='cuda:0')
        
        self.assertEqual(tensor.device, 'cpu')

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_with_data(self, mock_lib):
        """Testar criação de tensor com dados."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_handle = create_mock_handle([3])
        mock_lib.create_tensor.return_value = mock_handle
        
        data = [1.0, 2.0, 3.0]
        tensor = Tensor([3], data=data, device='cpu')
        
        mock_lib.tensor_load_data.assert_called_once()

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_properties(self, mock_lib):
        """Testar propriedades do tensor."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_handle = create_mock_handle([2, 3])
        mock_lib.create_tensor.return_value = mock_handle
        
        tensor = Tensor([2, 3], device='cpu')
        
        self.assertEqual(tensor.shape, (2, 3))
        self.assertEqual(tensor.ndim, 2)
        self.assertEqual(tensor.size, 6)
        self.assertEqual(tensor.dtype, 'float32')


class TestTensorOperations(unittest.TestCase):
    """Testes para operações de tensor."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        
        self.mock_handle = create_mock_handle([2, 3])
        self.mock_lib.create_tensor.return_value = self.mock_handle
        
        self.addCleanup(self.patch_lib.stop)

    def test_tensor_fill(self):
        """Testar operação fill."""
        from inference_pio.core.engine.backend import Tensor
        
        tensor = Tensor([2, 3], device='cpu')
        tensor.fill(5.0)
        
        self.mock_lib.tensor_fill.assert_called_once()

    def test_tensor_add(self):
        """Testar operação add."""
        from inference_pio.core.engine.backend import Tensor
        
        tensor1 = Tensor([2, 3], device='cpu')
        tensor2 = Tensor([2, 3], device='cpu')
        
        result = tensor1.add(tensor2)
        
        self.mock_lib.tensor_add.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_mul_elementwise(self):
        """Testar operação mul element-wise."""
        from inference_pio.core.engine.backend import Tensor
        
        tensor1 = Tensor([2, 3], device='cpu')
        tensor2 = Tensor([2, 3], device='cpu')
        
        result = tensor1.mul(tensor2)
        
        self.mock_lib.tensor_mul.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_scale(self):
        """Testar operação scale."""
        from inference_pio.core.engine.backend import Tensor
        
        tensor = Tensor([2, 3], device='cpu')
        self.mock_lib.tensor_scale = mock.MagicMock()
        
        result = tensor.mul(2.0)
        
        self.mock_lib.tensor_scale.assert_called_once()

    def test_tensor_matmul(self):
        """Testar operação matmul."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_a = create_mock_handle([2, 3])
        mock_b = create_mock_handle([3, 4])
        mock_out = create_mock_handle([2, 4])
        
        self.mock_lib.create_tensor.side_effect = [mock_a, mock_b, mock_out]
        
        tensor_a = Tensor([2, 3], device='cpu')
        tensor_b = Tensor([3, 4], device='cpu')
        
        result = tensor_a.matmul(tensor_b)
        
        self.mock_lib.tensor_matmul.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_matmul_transpose(self):
        """Testar matmul com transposição."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_a = create_mock_handle([2, 3])
        mock_b = create_mock_handle([4, 3])
        mock_out = create_mock_handle([2, 4])
        
        self.mock_lib.create_tensor.side_effect = [mock_a, mock_b, mock_out]
        self.mock_lib.tensor_matmul_transposed = mock.MagicMock()
        
        tensor_a = Tensor([2, 3], device='cpu')
        tensor_b = Tensor([4, 3], device='cpu')
        
        result = tensor_a.matmul(tensor_b, transpose_b=True)
        
        self.mock_lib.tensor_matmul_transposed.assert_called_once()


class TestTensorActivationFunctions(unittest.TestCase):
    """Testes para funções de ativação."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_handle = create_mock_handle([2, 3])
        self.mock_lib.create_tensor.return_value = self.mock_handle
        self.addCleanup(self.patch_lib.stop)

    def test_tensor_silu(self):
        """Testar SiLU."""
        from inference_pio.core.engine.backend import Tensor
        
        tensor = Tensor([2, 3], device='cpu')
        result = tensor.silu()
        
        self.mock_lib.tensor_silu.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_gelu(self):
        """Testar GELU."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_gelu = mock.MagicMock()
        tensor = Tensor([2, 3], device='cpu')
        result = tensor.gelu()
        
        self.mock_lib.tensor_gelu.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_softmax(self):
        """Testar Softmax."""
        from inference_pio.core.engine.backend import Tensor
        
        tensor = Tensor([2, 3], device='cpu')
        result = tensor.softmax()
        
        self.mock_lib.tensor_softmax.assert_called_once()
        self.assertIsNotNone(result)


class TestTensorNormalization(unittest.TestCase):
    """Testes para normalização."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_handle = create_mock_handle([2, 3])
        self.mock_lib.create_tensor.return_value = self.mock_handle
        self.addCleanup(self.patch_lib.stop)

    def test_tensor_rms_norm(self):
        """Testar RMSNorm."""
        from inference_pio.core.engine.backend import Tensor
        
        weight = Tensor([3], device='cpu')
        tensor = Tensor([2, 3], device='cpu')
        
        result = tensor.rms_norm(weight, eps=1e-6)
        
        self.mock_lib.tensor_rms_norm.assert_called_once()

    def test_fused_add_rms_norm(self):
        """Testar fused add + rms_norm."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_fused_add_rms_norm = mock.MagicMock()
        
        residual = Tensor([2, 3], device='cpu')
        weight = Tensor([3], device='cpu')
        tensor = Tensor([2, 3], device='cpu')
        
        result = tensor.fused_add_rms_norm(residual, weight, eps=1e-6)
        
        self.mock_lib.tensor_fused_add_rms_norm.assert_called_once()


class TestTensorManipulation(unittest.TestCase):
    """Testes para manipulação de tensores."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_handle = create_mock_handle([2, 3])
        self.mock_lib.create_tensor.return_value = self.mock_handle
        self.addCleanup(self.patch_lib.stop)

    def test_tensor_reshape(self):
        """Testar reshape."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_reshape = mock.MagicMock()
        tensor = Tensor([2, 3], device='cpu')
        result = tensor.reshape([6])
        
        self.mock_lib.tensor_reshape.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_slice(self):
        """Testar slice."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_slice = mock.MagicMock()
        tensor = Tensor([4, 4], device='cpu')
        result = tensor.slice([0, 0], [2, 2])
        
        self.mock_lib.tensor_slice.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_set_slice(self):
        """Testar set_slice."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_set_slice = mock.MagicMock()
        tensor = Tensor([4, 4], device='cpu')
        src = Tensor([2, 2], device='cpu')
        
        tensor.set_slice(src, [0, 0])
        
        self.mock_lib.tensor_set_slice.assert_called_once()

    def test_tensor_permute(self):
        """Testar permute."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_permute = mock.MagicMock()
        tensor = Tensor([2, 3], device='cpu')
        result = tensor.permute([1, 0])
        
        self.mock_lib.tensor_permute.assert_called_once()
        self.assertIsNotNone(result)


class TestTensorAdvancedOps(unittest.TestCase):
    """Testes para operações avançadas."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_handle = create_mock_handle([2, 3])
        self.mock_lib.create_tensor.return_value = self.mock_handle
        self.addCleanup(self.patch_lib.stop)

    def test_tensor_linear(self):
        """Testar operação linear."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_weight = create_mock_handle([4, 3])
        mock_out = create_mock_handle([2, 4])
        
        self.mock_lib.create_tensor.side_effect = [self.mock_handle, mock_weight, mock_out]
        
        tensor = Tensor([2, 3], device='cpu')
        weight = Tensor([4, 3], device='cpu')
        
        result = tensor.linear(weight)
        
        self.mock_lib.tensor_linear.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_conv2d(self):
        """Testar conv2d."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_input = create_mock_handle([1, 3, 32, 32])
        mock_weight = create_mock_handle([16, 3, 3, 3])
        mock_out = create_mock_handle([1, 16, 32, 32])
        
        self.mock_lib.create_tensor.side_effect = [mock_input, mock_weight, mock_out]
        self.mock_lib.tensor_conv2d = mock.MagicMock()
        
        tensor = Tensor([1, 3, 32, 32], device='cpu')
        weight = Tensor([16, 3, 3, 3], device='cpu')
        
        result = tensor.conv2d(weight, stride=1, padding=1)
        
        self.mock_lib.tensor_conv2d.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_argmax(self):
        """Testar argmax."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_argmax = mock.MagicMock()
        tensor = Tensor([2, 3], device='cpu')
        result = tensor.argmax()
        
        self.mock_lib.tensor_argmax.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_topk(self):
        """Testar topk."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_topk = mock.MagicMock()
        tensor = Tensor([2, 10], device='cpu')
        values, indices = tensor.topk(k=5)
        
        self.mock_lib.tensor_topk.assert_called_once()
        self.assertIsNotNone(values)
        self.assertIsNotNone(indices)

    def test_tensor_gather(self):
        """Testar gather."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_gather = mock.MagicMock()
        tensor = Tensor([4, 3], device='cpu')
        indices = Tensor([2], device='cpu')
        
        result = tensor.gather(indices, axis=0)
        
        self.mock_lib.tensor_gather.assert_called_once()
        self.assertIsNotNone(result)

    def test_tensor_scatter_add(self):
        """Testar scatter_add."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_scatter_add = mock.MagicMock()
        tensor = Tensor([4, 3], device='cpu')
        indices = Tensor([2], device='cpu')
        src = Tensor([2, 3], device='cpu')
        
        tensor.scatter_add(indices, src, axis=0)
        
        self.mock_lib.tensor_scatter_add.assert_called_once()


class TestTensorMoEOperations(unittest.TestCase):
    """Testes para operações MoE."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_handle = create_mock_handle([4, 8])
        self.mock_lib.create_tensor.return_value = self.mock_handle
        self.addCleanup(self.patch_lib.stop)

    def test_tensor_count_value(self):
        """Testar count_value."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_count_value = mock.MagicMock(return_value=2)
        tensor = Tensor([4, 8], device='cpu')
        count = tensor.count_value(0.0)
        
        self.mock_lib.tensor_count_value.assert_called_once()
        self.assertIsInstance(count, int)

    def test_tensor_gather_by_value(self):
        """Testar gather_by_value - testa que método existe."""
        from inference_pio.core.engine.backend import Tensor
        
        # Testa que o método existe e pode ser chamado
        tensor = Tensor([4, 8], device='cpu')
        indices = Tensor([4], device='cpu')
        
        # Sem mock, count_value retorna 0 (MagicMock default)
        # gather_by_value retorna (None, None) quando count == 0
        out_data, out_indices = tensor.gather_by_value(indices, value=0.0)
        
        # Verifica que retorna None quando count == 0
        self.assertIsNone(out_data)
        self.assertIsNone(out_indices)

    def test_tensor_scatter_add_by_index(self):
        """Testar scatter_add_by_index."""
        from inference_pio.core.engine.backend import Tensor
        
        self.mock_lib.tensor_scatter_add_by_index = mock.MagicMock()
        tensor = Tensor([4, 8], device='cpu')
        src = Tensor([2, 8], device='cpu')
        indices = Tensor([2], device='cpu')
        
        tensor.scatter_add_by_index(src, indices)
        
        self.mock_lib.tensor_scatter_add_by_index.assert_called_once()


class TestModuleClasses(unittest.TestCase):
    """Testes para classes Module."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        self.addCleanup(self.patch_lib.stop)

    def test_module_init(self):
        """Testar Module init."""
        from inference_pio.core.engine.backend import Module
        
        module = Module()
        
        self.assertEqual(module._parameters, {})
        self.assertEqual(module._modules, {})
        self.assertFalse(module.training)

    def test_module_state_dict(self):
        """Testar Module.state_dict()."""
        from inference_pio.core.engine.backend import Module, Tensor
        
        class TestModule(Module):
            def __init__(self):
                super().__init__()
                self.weight = Tensor([2, 3], device='cpu')
                self.register_parameter('weight', self.weight)
        
        module = TestModule()
        state = module.state_dict()
        
        self.assertIn('weight', state)

    def test_linear_module(self):
        """Testar Linear module."""
        from inference_pio.core.engine.backend import Linear
        
        linear = Linear(in_features=3, out_features=4, bias=True)
        
        self.assertEqual(linear.weight.shape, (4, 3))
        self.assertIsNotNone(linear.bias)
        self.assertEqual(linear.bias.shape, (4,))

    def test_conv2d_module(self):
        """Testar Conv2d module."""
        from inference_pio.core.engine.backend import Conv2d
        
        conv = Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        
        self.assertEqual(conv.weight.shape, (16, 3, 3, 3))
        self.assertEqual(conv.stride, 1)
        self.assertEqual(conv.padding, 1)

    def test_embedding_module(self):
        """Testar Embedding module."""
        from inference_pio.core.engine.backend import Embedding
        
        embedding = Embedding(num_embeddings=100, embedding_dim=64)
        
        self.assertEqual(embedding.weight.shape, (100, 64))

    def test_rmsnorm_module(self):
        """Testar RMSNorm module."""
        from inference_pio.core.engine.backend import RMSNorm
        
        rmsnorm = RMSNorm(normalized_shape=64, eps=1e-6)
        
        self.assertEqual(rmsnorm.weight.shape, (64,))
        self.assertEqual(rmsnorm.eps, 1e-6)

    def test_silu_module(self):
        """Testar SiLU module."""
        from inference_pio.core.engine.backend import SiLU
        
        silu = SiLU()
        self.assertIsInstance(silu, SiLU)

    def test_gelu_module(self):
        """Testar GELU module."""
        from inference_pio.core.engine.backend import GELU
        
        gelu = GELU()
        self.assertIsInstance(gelu, GELU)


class TestFunctionalAPI(unittest.TestCase):
    """Testes para API funcional."""

    def setUp(self):
        self.patch_lib = mock.patch('inference_pio.core.engine.backend._lib_cpu')
        self.mock_lib = self.patch_lib.start()
        self.mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        self.addCleanup(self.patch_lib.stop)

    def test_zeros(self):
        """Testar zeros."""
        from inference_pio.core.engine.backend import zeros
        
        tensor = zeros([2, 3], device='cpu')
        
        self.mock_lib.tensor_fill.assert_called_once()
        self.assertEqual(tensor.shape, (2, 3))

    def test_precompute_freqs_cis(self):
        """Testar precompute_freqs_cis."""
        from inference_pio.core.engine.backend import precompute_freqs_cis
        
        self.mock_lib.tensor_precompute_freqs_cis = mock.MagicMock()
        
        cos, sin = precompute_freqs_cis(dim=64, end=100, theta=10000.0)
        
        self.mock_lib.tensor_precompute_freqs_cis.assert_called_once()
        self.assertIsNotNone(cos)
        self.assertIsNotNone(sin)

    def test_scaled_dot_product_attention(self):
        """Testar scaled_dot_product_attention."""
        from inference_pio.core.engine.backend import scaled_dot_product_attention, Tensor
        
        self.mock_lib.tensor_scaled_dot_product_attention = mock.MagicMock()
        
        q = Tensor([2, 4, 8, 16], device='cpu')
        k = Tensor([2, 4, 8, 16], device='cpu')
        v = Tensor([2, 4, 8, 16], device='cpu')
        
        result = scaled_dot_product_attention(q, k, v)
        
        self.assertIsNotNone(result)


class TestMemoryPool(unittest.TestCase):
    """Testes para memory pool."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_init_memory_pool(self, mock_lib):
        """Testar init_memory_pool."""
        from inference_pio.core.engine.backend import init_memory_pool
        
        mock_lib.init_memory_pool = mock.MagicMock()
        init_memory_pool(size_mb=1024)
        mock_lib.init_memory_pool.assert_called_once()

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_reset_memory_pool(self, mock_lib):
        """Testar reset_memory_pool."""
        from inference_pio.core.engine.backend import reset_memory_pool
        
        mock_lib.reset_memory_pool = mock.MagicMock()
        reset_memory_pool()
        mock_lib.reset_memory_pool.assert_called_once()


class TestCUDAGraph(unittest.TestCase):
    """Testes para CUDA Graph."""

    @mock.patch('inference_pio.core.engine.backend._lib_cuda')
    def test_cuda_graph_capture(self, mock_lib):
        """Testar CUDA Graph capture."""
        from inference_pio.core.engine.backend import CUDAGraph
        
        mock_lib.begin_capture = mock.MagicMock()
        mock_lib.end_capture = mock.MagicMock()
        mock_lib.replay_graph = mock.MagicMock()
        
        graph = CUDAGraph()
        graph.capture_begin()
        graph.capture_end()
        graph.replay()
        
        mock_lib.begin_capture.assert_called_once()
        mock_lib.end_capture.assert_called_once()
        mock_lib.replay_graph.assert_called_once()


class TestSafetensorsLoader(unittest.TestCase):
    """Testes para Safetensors loader."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    @mock.patch('inference_pio.core.engine.backend.os.path.exists')
    def test_load_safetensors(self, mock_exists, mock_lib):
        """Testar load_safetensors."""
        from inference_pio.core.engine.backend import load_safetensors, Tensor
        
        mock_exists.return_value = True
        mock_ctx = mock.MagicMock()
        mock_lib.open_safetensors.return_value = mock_ctx
        mock_lib.load_tensor_data.return_value = 0
        mock_lib.close_safetensors = mock.MagicMock()
        mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        
        model_layers = {'layer1.weight': Tensor([2, 3], device='cpu')}
        
        result = load_safetensors('model.safetensors', model_layers)
        
        self.assertTrue(result)
        mock_lib.open_safetensors.assert_called_once()
        mock_lib.close_safetensors.assert_called_once()


class TestErrorHandling(unittest.TestCase):
    """Testes para error handling."""

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_device_mismatch(self, mock_lib):
        """Testar device mismatch em matmul."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        
        tensor_cpu = Tensor([2, 3], device='cpu')
        tensor_cuda = Tensor([3, 4], device='cuda')
        
        # CUDA faz fallback para CPU
        self.assertEqual(tensor_cuda.device, 'cpu')

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_tensor_matmul_shape_mismatch(self, mock_lib):
        """Testar shape mismatch em matmul."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        
        tensor_a = Tensor([2, 3], device='cpu')
        tensor_b = Tensor([5, 4], device='cpu')
        
        with self.assertRaises(ValueError):
            tensor_a.matmul(tensor_b)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_conv2d_invalid_input_dim(self, mock_lib):
        """Testar dimensão inválida em conv2d."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        
        tensor = Tensor([2, 3], device='cpu')
        weight = Tensor([16, 3, 3, 3], device='cpu')
        
        with self.assertRaises(ValueError):
            tensor.conv2d(weight)

    @mock.patch('inference_pio.core.engine.backend._lib_cpu')
    def test_reshape_size_mismatch(self, mock_lib):
        """Testar size mismatch em reshape."""
        from inference_pio.core.engine.backend import Tensor
        
        mock_lib.create_tensor.side_effect = lambda shape, ndim, dev: create_mock_handle(list(shape))
        
        tensor = Tensor([2, 3], device='cpu')
        
        with self.assertRaises(ValueError):
            tensor.reshape([10])


if __name__ == '__main__':
    unittest.main()
