"""
TDD Tests for Qwen3VL2BModel

Tests for model components:
- Qwen3VL2BModel - forward pass, shapes corretos
- Camadas individuais (attention, mlp, norm)
- Vision encoder (processamento de imagens)
- Multimodal projector (merge vision+text)
- Edge cases (inputs vazios, shapes inválidos)

Following TDD: tests first, implementation later.
"""

import unittest
from typing import List, Optional


class TestQwen3VL2BModel(unittest.TestCase):
    """Tests for Qwen3VL2BModel class."""

    def test_should_create_model_with_config(self):
        """Should create model with valid config."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        # Act
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Assert
        self.assertIsNotNone(model)
        self.assertEqual(model.config, config)

    def test_should_forward_pass_with_correct_shapes(self):
        """Should forward pass with correct output shapes."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)
        batch_size = 1
        seq_len = 10

        # Act
        input_ids = Tensor([batch_size, seq_len])
        input_ids.load([float(i % 100) for i in range(batch_size * seq_len)])
        output = model.forward(input_ids)

        # Assert
        self.assertIsNotNone(output)
        # Output should be [batch_size, seq_len, vocab_size]
        self.assertEqual(len(output.shape), 3)
        self.assertEqual(output.shape[0], batch_size)
        self.assertEqual(output.shape[1], seq_len)
        self.assertEqual(output.shape[2], config.vocab_size)

    def test_should_handle_batch_size_greater_than_one(self):
        """Should handle batch size greater than one."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)
        batch_size = 4
        seq_len = 10

        # Act
        input_ids = Tensor([batch_size, seq_len])
        input_ids.load([float(i % 100) for i in range(batch_size * seq_len)])
        output = model.forward(input_ids)

        # Assert
        self.assertIsNotNone(output)
        self.assertEqual(output.shape[0], batch_size)
        self.assertEqual(output.shape[1], seq_len)
        self.assertEqual(output.shape[2], config.vocab_size)

    def test_should_handle_variable_sequence_lengths(self):
        """Should handle variable sequence lengths."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Act & Assert - Different sequence lengths
        for seq_len in [1, 5, 50, 100]:
            with self.subTest(seq_len=seq_len):
                input_ids = Tensor([1, seq_len])
                input_ids.load([float(i % 100) for i in range(seq_len)])
                output = model.forward(input_ids)
                self.assertEqual(output.shape[1], seq_len)

    def test_should_generate_tokens(self):
        """Should generate tokens from input."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)
        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])
        max_new_tokens = 10

        # Act
        output = model.generate(input_ids, max_new_tokens=max_new_tokens)

        # Assert
        self.assertIsNotNone(output)
        self.assertIsInstance(output, Tensor)
        # Output should have more tokens than input
        self.assertGreaterEqual(output.size, input_ids.size)

    def test_should_have_embed_tokens_layer(self):
        """Should have embed_tokens layer."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        # Act
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Assert
        self.assertTrue(hasattr(model, "embed_tokens"))
        self.assertIsNotNone(model.embed_tokens)

    def test_should_have_decoder_layers(self):
        """Should have decoder layers."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        # Act
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Assert
        self.assertTrue(hasattr(model, "layers"))
        self.assertIsNotNone(model.layers)
        self.assertEqual(len(model.layers), config.num_hidden_layers)

    def test_should_have_norm_layer(self):
        """Should have final norm layer."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        # Act
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Assert
        self.assertTrue(hasattr(model, "norm"))
        self.assertIsNotNone(model.norm)

    def test_should_have_lm_head(self):
        """Should have LM head."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        # Act
        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Assert
        # LM head may be None if tied embeddings
        self.assertTrue(hasattr(model, "lm_head"))


class TestQwen3VLAttention(unittest.TestCase):
    """Tests for Qwen3VLAttention layer."""

    def test_should_create_attention_layer(self):
        """Should create attention layer with correct config."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLGQAAttention

        # Act
        config = Qwen3VL2BConfig()
        attention = Qwen3VLGQAAttention(config)

        # Assert
        self.assertIsNotNone(attention)
        self.assertTrue(hasattr(attention, "q_proj"))
        self.assertTrue(hasattr(attention, "k_proj"))
        self.assertTrue(hasattr(attention, "v_proj"))
        self.assertTrue(hasattr(attention, "o_proj"))

    def test_should_attention_forward_with_correct_shapes(self):
        """Should attention forward pass with correct shapes."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLGQAAttention

        config = Qwen3VL2BConfig()
        attention = Qwen3VLGQAAttention(config)
        batch_size = 1
        seq_len = 10
        hidden_size = config.hidden_size

        # Act
        hidden_states = Tensor([batch_size, seq_len, hidden_size])
        hidden_states.load([0.01] * (batch_size * seq_len * hidden_size))
        output, present_kv = attention.forward(hidden_states)

        # Assert
        self.assertIsNotNone(output)
        self.assertEqual(output.shape, (batch_size, seq_len, hidden_size))

    def test_should_attention_with_kv_cache(self):
        """Should attention work with KV cache."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLGQAAttention

        config = Qwen3VL2BConfig()
        attention = Qwen3VLGQAAttention(config)
        batch_size = 1
        seq_len = 5
        hidden_size = config.hidden_size

        # Act - First pass
        hidden_states = Tensor([batch_size, seq_len, hidden_size])
        hidden_states.load([0.01] * (batch_size * seq_len * hidden_size))
        output1, kv_cache = attention.forward(
            hidden_states, use_cache=True, cache_position=0
        )

        # Second pass with cache
        hidden_states2 = Tensor([batch_size, 1, hidden_size])
        hidden_states2.load([0.01] * (batch_size * 1 * hidden_size))
        output2, _ = attention.forward(
            hidden_states2,
            use_cache=True,
            cache_position=seq_len,
            past_key_value=kv_cache,
        )

        # Assert
        self.assertIsNotNone(output1)
        self.assertIsNotNone(output2)
        self.assertIsNotNone(kv_cache)

    def test_should_attention_with_gqa(self):
        """Should attention work with Grouped Query Attention."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLGQAAttention

        config = Qwen3VL2BConfig()
        attention = Qwen3VLGQAAttention(config)

        # Assert - GQA configuration
        self.assertEqual(attention.num_heads, 16)
        self.assertEqual(attention.num_kv_heads, 8)
        self.assertEqual(attention.group_size, 2)  # 16 / 8 = 2


class TestQwen3MLP(unittest.TestCase):
    """Tests for Qwen3MLP layer."""

    def test_should_create_mlp_layer(self):
        """Should create MLP layer with correct config."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLSwiGLUMLP

        # Act
        config = Qwen3VL2BConfig()
        mlp = Qwen3VLSwiGLUMLP(config)

        # Assert
        self.assertIsNotNone(mlp)
        self.assertTrue(hasattr(mlp, "gate_proj"))
        self.assertTrue(hasattr(mlp, "up_proj"))
        self.assertTrue(hasattr(mlp, "down_proj"))

    def test_should_mlp_forward_with_correct_shapes(self):
        """Should MLP forward pass with correct shapes."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLSwiGLUMLP

        config = Qwen3VL2BConfig()
        mlp = Qwen3VLSwiGLUMLP(config)
        batch_size = 1
        seq_len = 10
        hidden_size = config.hidden_size

        # Act
        hidden_states = Tensor([batch_size, seq_len, hidden_size])
        hidden_states.load([0.01] * (batch_size * seq_len * hidden_size))
        output = mlp.forward(hidden_states)

        # Assert
        self.assertIsNotNone(output)
        self.assertEqual(output.shape, (batch_size, seq_len, hidden_size))


class TestQwen3RMSNorm(unittest.TestCase):
    """Tests for Qwen3RMSNorm layer."""

    def test_should_create_rmsnorm_layer(self):
        """Should create RMSNorm layer with correct config."""
        # Arrange
        from inference_pio.core.engine.backend import RMSNorm
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()
        hidden_size = config.hidden_size
        norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

        # Assert
        self.assertIsNotNone(norm)
        self.assertEqual(norm.weight.shape, (hidden_size))

    def test_should_rmsnorm_forward_with_correct_shapes(self):
        """Should RMSNorm forward pass with correct shapes."""
        # Arrange
        from inference_pio.core.engine.backend import RMSNorm, Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        config = Qwen3VL2BConfig()
        hidden_size = config.hidden_size
        norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        batch_size = 1
        seq_len = 10

        # Act
        hidden_states = Tensor([batch_size, seq_len, hidden_size])
        hidden_states.load([0.01] * (batch_size * seq_len * hidden_size))
        output = norm.forward(hidden_states)

        # Assert
        self.assertIsNotNone(output)
        self.assertEqual(output.shape, (batch_size, seq_len, hidden_size))


class TestVisionEncoder(unittest.TestCase):
    """Tests for Vision Encoder."""

    def test_should_create_vision_encoder(self):
        """Should create vision encoder with correct config."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        # Act
        config = Qwen3VL2BConfig()
        vision_encoder = SigLIP2VisionEncoder(config)

        # Assert
        self.assertIsNotNone(vision_encoder)

    def test_should_vision_encoder_process_image(self):
        """Should vision encoder process image tensor."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        config = Qwen3VL2BConfig()
        vision_encoder = SigLIP2VisionEncoder(config)
        batch_size = 1
        channels = 3
        height = 384
        width = 384

        # Act
        pixel_values = Tensor([batch_size, channels, height, width])
        pixel_values.load([0.5] * (batch_size * channels * height * width))
        output = vision_encoder.forward(pixel_values)

        # Assert
        self.assertIsNotNone(output)
        # Output should have visual features

    def test_should_vision_encoder_handle_variable_image_sizes(self):
        """Should vision encoder handle variable image sizes."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        config = Qwen3VL2BConfig()
        vision_encoder = SigLIP2VisionEncoder(config)

        # Act & Assert
        for size in [224, 384, 512]:
            with self.subTest(size=size):
                pixel_values = Tensor([1, 3, size, size])
                pixel_values.load([0.5] * (3 * size * size))
                output = vision_encoder.forward(pixel_values)
                self.assertIsNotNone(output)


class TestMultimodalProjector(unittest.TestCase):
    """Tests for Multimodal Projector (Merger)."""

    def test_should_create_projector(self):
        """Should create multimodal projector."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.multimodal_projector.merger import (
            Qwen3VLMultimodalProjector,
        )

        # Act
        config = Qwen3VL2BConfig()
        projector = Qwen3VLMultimodalProjector(config)

        # Assert
        self.assertIsNotNone(projector)

    def test_should_projector_merge_vision_text(self):
        """Should projector merge vision and text features."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.multimodal_projector.merger import (
            Qwen3VLMultimodalProjector,
        )

        config = Qwen3VL2BConfig()
        projector = Qwen3VLMultimodalProjector(config)
        batch_size = 1
        num_visual_tokens = 256
        vision_hidden_size = config.vision_config.hidden_size

        # Act
        vision_features = Tensor([batch_size, num_visual_tokens, vision_hidden_size])
        vision_features.load([0.01] * (batch_size * num_visual_tokens * vision_hidden_size))
        output = projector.forward(vision_features)

        # Assert
        self.assertIsNotNone(output)
        # Output should be projected to LLM hidden size
        self.assertEqual(output.shape[2], config.hidden_size)


class TestModelEdgeCases(unittest.TestCase):
    """Edge case tests for model."""

    def test_should_handle_empty_input(self):
        """Should handle empty input gracefully."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Act & Assert
        with self.assertRaises((ValueError, IndexError)):
            input_ids = Tensor([1, 0])
            input_ids.load([])
            model.forward(input_ids)

    def test_should_handle_single_token_input(self):
        """Should handle single token input."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Act
        input_ids = Tensor([1, 1])
        input_ids.load([42.0])
        output = model.forward(input_ids)

        # Assert
        self.assertIsNotNone(output)
        self.assertEqual(output.shape[1], 1)

    def test_should_handle_very_long_sequence(self):
        """Should handle very long sequence."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)
        seq_len = 1000  # Long sequence

        # Act
        input_ids = Tensor([1, seq_len])
        input_ids.load([float(i % 100) for i in range(seq_len)])
        output = model.forward(input_ids)

        # Assert
        self.assertIsNotNone(output)
        self.assertEqual(output.shape[1], seq_len)

    def test_should_handle_invalid_vocab_indices(self):
        """Should handle invalid vocab indices."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config)

        # Act & Assert - Vocab indices >= vocab_size should be handled
        input_ids = Tensor([1, 5])
        # Include invalid index (>= vocab_size)
        input_ids.load([151936.0, 200000.0, 50.0, 60.0, 70.0])
        # Should not crash, may clamp or handle gracefully
        output = model.forward(input_ids)
        self.assertIsNotNone(output)


if __name__ == "__main__":
    unittest.main()
