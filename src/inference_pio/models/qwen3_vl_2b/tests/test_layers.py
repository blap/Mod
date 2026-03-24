"""
Testes Unitários para Layers do Qwen3-VL-2B

Testa os componentes migrados para layers/:
- Attention (GQA)
- MLP (SwiGLU)
- Norm (RMSNorm)
- MRoPE
- DeepStack
"""

import unittest
from inference_pio.core.engine.backend import Tensor


class MockConfig:
    """Mock configuration for testing."""

    def __init__(self):
        self.text_config = self
        self.hidden_size = 2048
        self.num_attention_heads = 16
        self.num_key_value_heads = 8
        self.head_dim = 128
        self.intermediate_size = 6144
        self.max_position_embeddings = 262144
        self.rope_theta = 5000000.0
        self.attention_bias = False
        self.rms_norm_eps = 1e-6
        self.num_hidden_layers = 28
        self.use_flash_attention_2 = False  # Use Python fallback for tests


class TestQwen3VLGQAAttention(unittest.TestCase):
    """Testes para GQA Attention."""

    def test_attention_init(self):
        """Testar inicialização da attention."""
        from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLGQAAttention

        config = MockConfig()
        attn = Qwen3VLGQAAttention(config, device="cpu", skip_init=True)

        self.assertEqual(attn.hidden_size, 2048)
        self.assertEqual(attn.num_heads, 16)
        self.assertEqual(attn.num_kv_heads, 8)
        self.assertEqual(attn.head_dim, 128)
        self.assertEqual(attn.group_size, 2)

    def test_attention_forward(self):
        """Testar forward pass da attention."""
        from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLGQAAttention

        config = MockConfig()
        attn = Qwen3VLGQAAttention(config, device="cpu", skip_init=False)

        # Create dummy input [batch=1, seq_len=4, hidden=2048]
        B, S, D = 1, 4, 2048
        hidden_states = Tensor([B, S, D])
        hidden_states.load([0.1] * (B * S * D))

        # Forward pass
        output, kv_cache = attn(hidden_states)

        # Check output shape
        self.assertEqual(output.shape, [B, S, D])

    def test_attention_kv_cache(self):
        """Testar KV cache da attention."""
        from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLGQAAttention

        config = MockConfig()
        attn = Qwen3VLGQAAttention(config, device="cpu", skip_init=False)

        B, S, D = 1, 2, 2048
        hidden_states = Tensor([B, S, D])
        hidden_states.load([0.1] * (B * S * D))

        # Create KV cache
        from inference_pio.core.engine.backend import Tensor

        kv_shape = [B, 10, attn.num_kv_heads, attn.head_dim]
        k_cache = Tensor(kv_shape)
        k_cache.load([0.0] * (kv_shape[0] * kv_shape[1] * kv_shape[2] * kv_shape[3]))
        v_cache = Tensor(kv_shape)
        v_cache.load([0.0] * (kv_shape[0] * kv_shape[1] * kv_shape[2] * kv_shape[3]))

        # Forward with cache
        output, present_kv = attn(
            hidden_states,
            past_key_value=(k_cache, v_cache),
            use_cache=True,
            cache_position=0,
        )

        self.assertIsNotNone(present_kv)


class TestQwen3VLSwiGLUMLP(unittest.TestCase):
    """Testes para SwiGLU MLP."""

    def test_mlp_init(self):
        """Testar inicialização do MLP."""
        from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLSwiGLUMLP

        config = MockConfig()
        mlp = Qwen3VLSwiGLUMLP(config, device="cpu", skip_init=True)

        self.assertEqual(mlp.hidden_size, 2048)
        self.assertEqual(mlp.intermediate_size, 6144)

    def test_mlp_forward(self):
        """Testar forward pass do MLP."""
        from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLSwiGLUMLP

        config = MockConfig()
        mlp = Qwen3VLSwiGLUMLP(config, device="cpu", skip_init=False)

        # Create dummy input [batch=1, seq_len=4, hidden=2048]
        B, S, D = 1, 4, 2048
        hidden_states = Tensor([B, S, D])
        hidden_states.load([0.1] * (B * S * D))

        # Forward pass
        output = mlp(hidden_states)

        # Check output shape
        self.assertEqual(output.shape, [B, S, D])


class TestQwen3VLRMSNorm(unittest.TestCase):
    """Testes para RMSNorm."""

    def test_norm_init(self):
        """Testar inicialização do RMSNorm."""
        from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLRMSNorm

        norm = Qwen3VLRMSNorm(hidden_size=2048, eps=1e-6, device="cpu")

        self.assertEqual(norm.hidden_size, 2048)
        self.assertEqual(norm.eps, 1e-6)

    def test_norm_forward(self):
        """Testar forward pass do RMSNorm."""
        from inference_pio.models.qwen3_vl_2b.layers import Qwen3VLRMSNorm

        norm = Qwen3VLRMSNorm(hidden_size=128, eps=1e-6, device="cpu")

        # Create dummy input [batch=1, seq_len=4, hidden=128]
        B, S, D = 1, 4, 128
        x = Tensor([B, S, D])
        x.load([1.0] * (B * S * D))

        # Forward pass
        output = norm(x)

        # Check output shape
        self.assertEqual(output.shape, [B, S, D])

        # Check normalization (values should be close to 1.0 after norm)
        output_list = output.to_list()
        # Flatten if nested
        if isinstance(output_list[0], list):
            output_list = [item for sublist in output_list for item in sublist]

        # RMSNorm should normalize to unit variance
        # Values should be around 1.0 (with weight=1.0)
        for val in output_list[:10]:  # Check first 10 values
            self.assertLess(abs(val), 2.0)  # Reasonable range


class TestInterleavedMRoPE(unittest.TestCase):
    """Testes para Interleaved MRoPE."""

    def test_mrope_init(self):
        """Testar inicialização do MRoPE."""
        from inference_pio.models.qwen3_vl_2b.layers import InterleavedMRoPE

        mrope = InterleavedMRoPE(
            head_dim=128,
            mrope_section=[24, 20, 20],
            max_position_embeddings=262144,
            rope_theta=5000000.0,
            device="cpu",
        )

        self.assertEqual(mrope.head_dim, 128)
        self.assertEqual(mrope.mrope_section, [24, 20, 20])
        self.assertEqual(mrope.rope_dim, 64)  # 24 + 20 + 20

    def test_mrope_position_ids(self):
        """Testar geração de position IDs."""
        from inference_pio.models.qwen3_vl_2b.layers import InterleavedMRoPE

        mrope = InterleavedMRoPE(head_dim=128, mrope_section=[24, 20, 20])

        # 1D positions (text)
        pos_ids = mrope.get_position_ids(seq_len=10, position_type="1d")
        self.assertEqual(pos_ids.shape, [10, 3])

        # 2D positions (image)
        pos_ids = mrope.get_position_ids(seq_len=16, position_type="2d", grid_thw=(1, 4, 4))
        self.assertEqual(pos_ids.shape, [16, 3])

    def test_mrope_apply_rope(self):
        """Testar aplicação de RoPE."""
        from inference_pio.models.qwen3_vl_2b.layers import InterleavedMRoPE

        mrope = InterleavedMRoPE(head_dim=128, mrope_section=[24, 20, 20])

        # Create dummy Q/K tensors [batch=1, seq_len=4, heads=16, head_dim=128]
        B, S, H, D = 1, 4, 16, 128
        q = Tensor([B, S, H, D])
        q.load([0.1] * (B * S * H * D))
        k = Tensor([B, S, H, D])
        k.load([0.1] * (B * S * H * D))

        # Get position IDs
        pos_ids = mrope.get_position_ids(seq_len=S, position_type="1d")

        # Apply RoPE
        q_rot, k_rot = mrope.apply_rope(q, k, pos_ids)

        # Check output shapes
        self.assertEqual(q_rot.shape, [B, S, H, D])
        self.assertEqual(k_rot.shape, [B, S, H, D])


class TestDeepStackInjection(unittest.TestCase):
    """Testes para DeepStack injection."""

    def test_deepstack_init(self):
        """Testar inicialização do DeepStack."""
        from inference_pio.models.qwen3_vl_2b.layers import DeepStackInjection

        config = MockConfig()
        deepstack = DeepStackInjection(
            config,
            vision_hidden_size=1024,
            text_hidden_size=2048,
            injection_layers=[0, 7, 14, 21],
            device="cpu",
        )

        self.assertEqual(deepstack.vision_hidden_size, 1024)
        self.assertEqual(deepstack.text_hidden_size, 2048)
        self.assertEqual(deepstack.injection_layers, [0, 7, 14, 21])

    def test_deepstack_forward(self):
        """Testar forward pass do DeepStack."""
        from inference_pio.models.qwen3_vl_2b.layers import DeepStackInjection

        config = MockConfig()
        deepstack = DeepStackInjection(
            config,
            vision_hidden_size=1024,
            text_hidden_size=2048,
            injection_layers=[0],
            device="cpu",
        )

        # Create dummy text hidden states [batch=1, seq_len=4, hidden=2048]
        B, S, D = 1, 4, 2048
        text_hidden = Tensor([B, S, D])
        text_hidden.load([0.1] * (B * S * D))

        # Create dummy vision features [batch=1, seq_len=64, hidden=1024]
        V_S, V_D = 64, 1024
        vision_feat = Tensor([B, V_S, V_D])
        vision_feat.load([0.2] * (B * V_S * V_D))

        # Forward pass (layer 0 should receive injection)
        output = deepstack(text_hidden, [vision_feat], layer_idx=0)

        # Check output shape
        self.assertEqual(output.shape, [B, S, D])

        # Forward pass (layer 1 should NOT receive injection)
        output = deepstack(text_hidden, [vision_feat], layer_idx=1)

        # Output should be unchanged (no injection)
        output_list = output.to_list()
        text_list = text_hidden.to_list()
        self.assertEqual(output_list, text_list)


if __name__ == "__main__":
    unittest.main()
