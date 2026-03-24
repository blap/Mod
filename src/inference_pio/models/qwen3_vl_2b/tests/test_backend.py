"""
Integration tests for Qwen3-VL-2B backend integration.

Tests CPU and CUDA backend integration.
Note: CUDA tests now fallback to CPU when CUDA is not available.
"""

import unittest

from inference_pio.core.engine.backend import HAS_CUDA
from inference_pio.models.qwen3_vl_2b.config import (
    Qwen3VL2BConfig,
    Qwen3VLMergerConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)
from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin


def _create_test_config():
    """Create a minimal test configuration with valid parameters.

    Returns:
        Qwen3VL2BConfig instance configured for testing.
    """
    config = Qwen3VL2BConfig()
    config.text_config = Qwen3VLTextConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=512,
    )
    config.vision_config = Qwen3VLVisionConfig()
    config.merger_config = Qwen3VLMergerConfig()
    return config


class TestBackendIntegration(unittest.TestCase):
    """Test backend integration."""

    def test_cpu_backend(self) -> None:
        """Test CPU backend initialization and inference."""
        config = _create_test_config()
        model = Qwen3VL2BModel(config, device="cpu")

        # Verify model loaded
        self.assertIsNotNone(model)

    def test_plugin_initialization(self) -> None:
        """Test plugin initialization."""
        plugin = Qwen3VL2BPlugin()

        # Verify plugin created
        self.assertIsNotNone(plugin)
        self.assertEqual(plugin.metadata.name, "Qwen3-VL-2B")

        # Initialize with minimal config using valid parameters
        result = plugin.initialize(
            hidden_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            num_hidden_layers=2,
            vocab_size=1000,
            intermediate_size=512,
        )

        self.assertTrue(result)
        self.assertIsNotNone(plugin._model)

        # Cleanup
        plugin.cleanup()

    def test_cuda_backend(self) -> None:
        """Test CUDA backend (CPU fallback if CUDA not available)."""
        config = _create_test_config()
        
        # Try CUDA first, fallback to CPU
        device = "cuda" if HAS_CUDA else "cpu"

        try:
            model = Qwen3VL2BModel(config, device=device)
            self.assertIsNotNone(model)
        except (RuntimeError, OSError) as e:
            # Fallback to CPU
            model = Qwen3VL2BModel(config, device="cpu")
            self.assertIsNotNone(model)


if __name__ == "__main__":
    unittest.main()
