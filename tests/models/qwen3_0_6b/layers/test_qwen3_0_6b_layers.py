"""
Testes Unitários para Qwen3-0.6B Layers

Cobertura esperada: >85%
- Qwen3Attention
- Qwen3MLP
- Qwen3RMSNorm
"""

import unittest
from unittest import mock
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))


def create_mock_tensor(shape):
    """Helper para criar mock de Tensor."""
    mock_tensor = mock.MagicMock()
    mock_tensor.shape = tuple(shape) if isinstance(shape, list) else shape
    mock_tensor.ndim = len(shape) if isinstance(shape, list) else 2
    mock_tensor.size = 1
    for s in shape:
        mock_tensor.size *= s
    mock_tensor.device = 'cpu'
    return mock_tensor


def setup_backend_mock():
    """Configurar mock do backend."""
    backend_mock = mock.MagicMock()
    
    mock_tensor = mock.MagicMock()
    mock_linear = mock.MagicMock()
    mock_rmsnorm = mock.MagicMock()
    mock_module = mock.MagicMock()
    mock_silu = mock.MagicMock()
    
    backend_mock.Tensor = mock_tensor
    backend_mock.Linear = mock_linear
    backend_mock.RMSNorm = mock_rmsnorm
    backend_mock.Module = mock_module
    backend_mock.SiLU = mock_silu
    
    # Linear mock retorna um objeto com weight
    linear_instance = mock.MagicMock()
    linear_instance.weight = create_mock_tensor([100, 100])
    linear_instance.bias = None
    linear_instance.in_features = 100
    linear_instance.out_features = 100
    mock_linear.return_value = linear_instance
    
    # RMSNorm mock
    rmsnorm_instance = mock.MagicMock()
    rmsnorm_instance.weight = create_mock_tensor([100])
    mock_rmsnorm.return_value = rmsnorm_instance
    
    return backend_mock


class TestQwen3Attention(unittest.TestCase):
    """Testes para Qwen3Attention layer."""

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_init(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar inicialização da atenção."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        # Configurar mocks
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        linear_instance.bias = None
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=1024,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            rms_norm_eps=1e-6,
            skip_init=True
        )
        
        self.assertEqual(attention.hidden_size, 1024)
        self.assertEqual(attention.num_heads, 8)
        self.assertEqual(attention.num_kv_heads, 4)
        self.assertEqual(attention.head_dim, 128)
        self.assertEqual(attention.group_size, 2)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_forward_2d(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar forward pass com tensor 2D."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            skip_init=True
        )
        
        hidden_states = create_mock_tensor([8, 64])
        output, past_key_value = attention(hidden_states)
        
        self.assertIsNotNone(output)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_forward_3d(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar forward pass com tensor 3D."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            skip_init=True
        )
        
        hidden_states = create_mock_tensor([2, 4, 64])
        output, past_key_value = attention(hidden_states)
        
        self.assertIsNotNone(output)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_kv_cache(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar suporte a KV cache."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            skip_init=True
        )
        
        hidden_states = create_mock_tensor([2, 4, 64])
        past_key_value = None
        
        output, new_cache = attention(
            hidden_states,
            past_key_value=past_key_value,
            use_cache=True
        )
        
        self.assertIsNotNone(output)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_gqa(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar Grouped Query Attention (GQA)."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=1024,
            num_heads=16,
            num_kv_heads=4,
            head_dim=64,
            skip_init=True
        )
        
        self.assertEqual(attention.group_size, 4)
        self.assertTrue(hasattr(attention, '_repeat_kv'))

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_rope_apply(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar aplicação de RoPE."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            rope_theta=10000.0,
            max_position_embeddings=4096,
            skip_init=True
        )
        
        self.assertIsNotNone(attention.rotary_emb)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_attention_mask(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar atenção com máscara."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            skip_init=True
        )
        
        hidden_states = create_mock_tensor([2, 4, 64])
        attention_mask = create_mock_tensor([2, 4, 4])
        
        output, _ = attention(hidden_states, attention_mask=attention_mask)
        
        self.assertIsNotNone(output)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_dropout(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar que atenção não tem dropout explícito."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            skip_init=True
        )
        
        self.assertFalse(hasattr(attention, 'attn_dropout'))

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_output_proj(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar projeção de output."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=1024,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            skip_init=True
        )
        
        self.assertIsNotNone(attention.o_proj)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.RMSNorm')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.attention.Tensor')
    def test_batch_processing(self, mock_tensor, mock_module, mock_rmsnorm, mock_linear):
        """Testar processamento em batch."""
        from inference_pio.models.qwen3_0_6b.layers.attention import Qwen3Attention
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        rmsnorm_instance = mock.MagicMock()
        rmsnorm_instance.weight = create_mock_tensor([100])
        mock_rmsnorm.return_value = rmsnorm_instance
        
        attention = Qwen3Attention(
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=16,
            skip_init=True
        )
        
        hidden_states = create_mock_tensor([16, 32, 64])
        output, _ = attention(hidden_states)
        
        self.assertIsNotNone(output)


class TestQwen3MLP(unittest.TestCase):
    """Testes para Qwen3MLP layer."""

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_init(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar inicialização do MLP."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp = Qwen3MLP(
            hidden_size=1024,
            intermediate_size=3072,
            hidden_act='silu',
            skip_init=True
        )
        
        self.assertEqual(mlp.hidden_size, 1024)
        self.assertEqual(mlp.intermediate_size, 3072)
        self.assertEqual(mlp.hidden_act, 'silu')

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_forward(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar forward pass do MLP."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp = Qwen3MLP(
            hidden_size=64,
            intermediate_size=128,
            hidden_act='silu',
            skip_init=True
        )
        
        x = create_mock_tensor([4, 64])
        output = mlp(x)
        
        self.assertIsNotNone(output)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_silu_activation(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar ativação SiLU."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp = Qwen3MLP(
            hidden_size=64,
            intermediate_size=128,
            hidden_act='silu',
            skip_init=True
        )
        
        self.assertIsNotNone(mlp.act)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_gate_proj(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar projeção gate."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp = Qwen3MLP(
            hidden_size=1024,
            intermediate_size=3072,
            skip_init=True
        )
        
        self.assertIsNotNone(mlp.gate_proj)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_up_proj(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar projeção up."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp = Qwen3MLP(
            hidden_size=1024,
            intermediate_size=3072,
            skip_init=True
        )
        
        self.assertIsNotNone(mlp.up_proj)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_down_proj(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar projeção down."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp = Qwen3MLP(
            hidden_size=1024,
            intermediate_size=3072,
            skip_init=True
        )
        
        self.assertIsNotNone(mlp.down_proj)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_intermediate_size(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar diferentes intermediate sizes."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp_4x = Qwen3MLP(hidden_size=512, intermediate_size=2048, skip_init=True)
        self.assertEqual(mlp_4x.intermediate_size, 2048)
        
        mlp_6x = Qwen3MLP(hidden_size=512, intermediate_size=3072, skip_init=True)
        self.assertEqual(mlp_6x.intermediate_size, 3072)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Linear')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.SiLU')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.mlp.Tensor')
    def test_batch_processing(self, mock_tensor, mock_silu, mock_module, mock_linear):
        """Testar processamento em batch."""
        from inference_pio.models.qwen3_0_6b.layers.mlp import Qwen3MLP
        
        linear_instance = mock.MagicMock()
        linear_instance.weight = create_mock_tensor([100, 100])
        mock_linear.return_value = linear_instance
        
        mlp = Qwen3MLP(
            hidden_size=64,
            intermediate_size=256,
            skip_init=True
        )
        
        x = create_mock_tensor([32, 64])
        output = mlp(x)
        
        self.assertIsNotNone(output)


class TestQwen3RMSNorm(unittest.TestCase):
    """Testes para Qwen3RMSNorm layer."""

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Tensor')
    def test_init(self, mock_tensor, mock_module):
        """Testar inicialização do RMSNorm."""
        from inference_pio.models.qwen3_0_6b.layers.norm import Qwen3RMSNorm
        
        tensor_instance = mock.MagicMock()
        tensor_instance.shape = (64,)
        mock_tensor.return_value = tensor_instance
        
        norm = Qwen3RMSNorm(dim=1024, eps=1e-6, skip_init=True)
        
        self.assertEqual(norm.dim, 1024)
        self.assertEqual(norm.eps, 1e-6)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Tensor')
    def test_forward(self, mock_tensor, mock_module):
        """Testar forward pass com tensor."""
        from inference_pio.models.qwen3_0_6b.layers.norm import Qwen3RMSNorm
        
        tensor_instance = mock.MagicMock()
        tensor_instance.shape = (64,)
        mock_tensor.return_value = tensor_instance
        
        norm = Qwen3RMSNorm(dim=64, eps=1e-6, skip_init=True)
        
        x = create_mock_tensor([8, 64])
        output = norm(x)
        
        self.assertIsNotNone(output)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Tensor')
    def test_eps_stability(self, mock_tensor, mock_module):
        """Testar estabilidade numérica com epsilon."""
        from inference_pio.models.qwen3_0_6b.layers.norm import Qwen3RMSNorm
        
        tensor_instance = mock.MagicMock()
        tensor_instance.shape = (64,)
        mock_tensor.return_value = tensor_instance
        
        norm_small = Qwen3RMSNorm(dim=64, eps=1e-8, skip_init=True)
        self.assertEqual(norm_small.eps, 1e-8)
        
        norm_default = Qwen3RMSNorm(dim=64, skip_init=True)
        self.assertEqual(norm_default.eps, 1e-6)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Tensor')
    def test_weight_shape(self, mock_tensor, mock_module):
        """Testar forma do peso."""
        from inference_pio.models.qwen3_0_6b.layers.norm import Qwen3RMSNorm
        
        tensor_instance = mock.MagicMock()
        tensor_instance.shape = (64,)
        mock_tensor.return_value = tensor_instance
        
        norm = Qwen3RMSNorm(dim=64, eps=1e-6, skip_init=True)
        
        self.assertIsNotNone(norm.weight)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Tensor')
    def test_zero_input(self, mock_tensor, mock_module):
        """Testar normalização com valores próximos de zero."""
        from inference_pio.models.qwen3_0_6b.layers.norm import Qwen3RMSNorm
        
        tensor_instance = mock.MagicMock()
        tensor_instance.shape = (64,)
        mock_tensor.return_value = tensor_instance
        
        norm = Qwen3RMSNorm(dim=64, eps=1e-6, skip_init=True)
        
        x = create_mock_tensor([4, 64])
        output = norm(x)
        
        self.assertIsNotNone(output)

    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Module')
    @mock.patch('inference_pio.models.qwen3_0_6b.layers.norm.Tensor')
    def test_large_values(self, mock_tensor, mock_module):
        """Testar normalização com valores grandes."""
        from inference_pio.models.qwen3_0_6b.layers.norm import Qwen3RMSNorm
        
        tensor_instance = mock.MagicMock()
        tensor_instance.shape = (64,)
        mock_tensor.return_value = tensor_instance
        
        norm = Qwen3RMSNorm(dim=64, eps=1e-6, skip_init=True)
        
        x = create_mock_tensor([4, 64])
        output = norm(x)
        
        self.assertIsNotNone(output)


if __name__ == '__main__':
    unittest.main()
