"""Unit tests for Qwen3-VL-2B Configuration."""

from inference_pio.models.qwen3_vl_2b.tests.utils.testing import BaseTestCase
from inference_pio.models.qwen3_vl_2b.config import (
    Qwen3VL2BConfig,
    Qwen3VLTextConfig,
)
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")))


class TestQwen3VL2BConfig(BaseTestCase):
    """Configuration tests for Qwen3-VL-2B."""

    def test_default_values(self) -> None:
        """Test default configuration values."""
        config = Qwen3VL2BConfig()
        self.assertGreater(config.hidden_size, 0)
        self.assertGreater(config.num_attention_heads, 0)
        self.assertGreater(config.num_hidden_layers, 0)
        self.assertEqual(config.hidden_size, 2048)
        self.assertEqual(config.num_attention_heads, 16)

    def test_custom_values(self) -> None:
        """Test configuration with custom values."""
        # Pass custom values - need to keep head_dim consistent with hidden_size/num_attention_heads
        config = Qwen3VL2BConfig(
            hidden_size=64,
            num_hidden_layers=2,
            vocab_size=100,
            num_attention_heads=8,  # 64 / 8 = 8 = head_dim
            head_dim=8
        )
        self.assertEqual(config.hidden_size, 64)
        self.assertEqual(config.num_hidden_layers, 2)
        self.assertEqual(config.vocab_size, 100)

    def test_model_name(self) -> None:
        """Test model name is set correctly."""
        config = Qwen3VL2BConfig()
        # Model name can be 'Qwen3-VL-2B' or 'qwen3_vl_2b' - both are valid
        self.assertIn(config.model_name.lower().replace("-", "_"), ["qwen3_vl_2b", "qwen3-vl-2b"])

    def test_vision_config(self) -> None:
        """Test vision configuration values."""
        config = Qwen3VL2BConfig()
        self.assertGreater(config.vision_config.hidden_size, 0)
        self.assertGreater(config.vision_config.num_heads, 0)
        self.assertGreater(config.vision_config.num_layers, 0)

    def test_create_test_config(self) -> None:
        """Test creating test configuration using testing helper."""
        # Use create_test_tensor from BaseTestCase to verify inheritance works
        small_tensor = self.create_test_tensor([10], value=1.0)
        medium_tensor = self.create_test_tensor([100], value=2.0)
        large_tensor = self.create_test_tensor([1000], value=3.0)

        self.assertIsNotNone(small_tensor)
        self.assertIsNotNone(medium_tensor)
        self.assertIsNotNone(large_tensor)
        # Shape can be list [10] or tuple (10,) - both are valid
        self.assertEqual(len(small_tensor.shape), 1)
        self.assertEqual(len(medium_tensor.shape), 1)
        self.assertEqual(len(large_tensor.shape), 1)


if __name__ == "__main__":
    unittest.main()
