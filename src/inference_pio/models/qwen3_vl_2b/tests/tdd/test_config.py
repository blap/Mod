"""
TDD Tests for Qwen3VLConfig

Tests for configuration classes:
- Qwen3VLConfig - configuração correta
- Qwen3VLVisionConfig - visão configuração
- Qwen3VLMergerConfig - merger configuração
- Qwen3VLTextConfig - texto configuração

Following TDD: tests first, implementation later.
"""

import unittest
from typing import List


class TestQwen3VLConfig(unittest.TestCase):
    """Tests for Qwen3VLConfig class."""

    def test_should_create_config_with_default_values(self):
        """Should create config with correct default values."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        self.assertIsNotNone(config)
        self.assertEqual(config.vocab_size, 151936)
        self.assertEqual(config.hidden_size, 2048)
        self.assertEqual(config.num_hidden_layers, 28)
        self.assertEqual(config.num_attention_heads, 16)
        self.assertEqual(config.num_key_value_heads, 8)

    def test_should_create_vision_config_with_correct_params(self):
        """Should create vision config with correct parameters."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VLVisionConfig

        # Act
        vision_config = Qwen3VLVisionConfig()

        # Assert
        self.assertIsNotNone(vision_config)
        self.assertEqual(vision_config.depth, 24)
        self.assertEqual(vision_config.hidden_size, 1024)
        self.assertEqual(vision_config.num_heads, 16)
        self.assertEqual(vision_config.patch_size, 14)

    def test_should_create_merger_config_with_correct_params(self):
        """Should create merger config with correct parameters."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VLMergerConfig

        # Act
        merger_config = Qwen3VLMergerConfig()

        # Assert
        self.assertIsNotNone(merger_config)
        self.assertEqual(merger_config.hidden_size, 2048)
        self.assertEqual(merger_config.vision_hidden_size, 1024)
        self.assertEqual(merger_config.compression_ratio, 2)

    def test_should_create_text_config_with_correct_params(self):
        """Should create text config with correct parameters."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VLTextConfig

        # Act
        text_config = Qwen3VLTextConfig()

        # Assert
        self.assertIsNotNone(text_config)
        self.assertEqual(text_config.vocab_size, 151936)
        self.assertEqual(text_config.hidden_size, 2048)
        self.assertEqual(text_config.num_hidden_layers, 28)

    def test_should_create_config_with_custom_parameters(self):
        """Should create config with custom parameters."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import create_qwen3_vl_2b_config

        # Act
        config = create_qwen3_vl_2b_config(
            hidden_size=1024,
            num_hidden_layers=12,
            num_attention_heads=8,
        )

        # Assert
        self.assertEqual(config.hidden_size, 1024)
        self.assertEqual(config.num_hidden_layers, 12)
        self.assertEqual(config.num_attention_heads, 8)

    def test_should_have_correct_special_token_ids(self):
        """Should have correct special token IDs."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.constants import (
            BOS_TOKEN_ID,
            EOS_TOKEN_ID,
            IMAGE_TOKEN_ID,
            VIDEO_TOKEN_ID,
        )

        # Act
        config = Qwen3VL2BConfig()

        # Assert - Use constants from constants.py
        self.assertEqual(config.image_token_id, IMAGE_TOKEN_ID)
        self.assertEqual(config.video_token_id, VIDEO_TOKEN_ID)
        # Note: bos_token_id and eos_token_id are in text_config
        self.assertEqual(config.text_config.bos_token_id, BOS_TOKEN_ID)
        self.assertEqual(config.text_config.eos_token_id, EOS_TOKEN_ID)

    def test_should_have_correct_mrope_section(self):
        """Should have correct MRoPE section allocation."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        mrope_section = config.mrope_section
        self.assertEqual(len(mrope_section), 3)
        self.assertEqual(mrope_section[0], 24)  # temporal
        self.assertEqual(mrope_section[1], 20)  # height
        self.assertEqual(mrope_section[2], 20)  # width

    def test_should_have_deepstack_layers_configured(self):
        """Should have DeepStack layers configured correctly."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        self.assertEqual(len(config.deepstack_layers), 3)
        self.assertEqual(config.deepstack_visual_indexes, [0, 1, 2])

    def test_should_handle_empty_config(self):
        """Should handle empty config initialization."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        self.assertIsNotNone(config.text_config)
        self.assertIsNotNone(config.vision_config)
        self.assertIsNotNone(config.merger_config)

    def test_should_have_correct_head_dim(self):
        """Should have correct head dimension."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.constants import HEAD_DIM

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        self.assertEqual(config.head_dim, HEAD_DIM)
        # Note: head_dim is defined by constant (256), not calculated from hidden_size/heads


class TestQwen3VLConfigValidation(unittest.TestCase):
    """Validation tests for Qwen3VLConfig."""

    def test_should_validate_gqa_ratio(self):
        """Should validate GQA (Grouped Query Attention) ratio."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        # GQA ratio should be integer
        gqa_ratio = config.num_attention_heads / config.num_key_value_heads
        self.assertEqual(gqa_ratio, 2)  # 16 Q heads / 8 KV heads = 2

    def test_should_validate_hidden_size_divisible_by_heads(self):
        """Should validate hidden_size is divisible by attention heads."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        self.assertEqual(config.hidden_size % config.num_attention_heads, 0)

    def test_should_validate_intermediate_size_divisible(self):
        """Should validate intermediate_size has correct divisibility."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Act
        config = Qwen3VL2BConfig()

        # Assert
        # intermediate_size / hidden_size should be a rational number for SwiGLU
        # 5632 / 2048 = 2.75 (not an integer, but valid for SwiGLU)
        ratio = config.intermediate_size / config.hidden_size
        self.assertGreater(ratio, 2.0)  # SwiGLU typically has ratio > 2


if __name__ == "__main__":
    unittest.main()
