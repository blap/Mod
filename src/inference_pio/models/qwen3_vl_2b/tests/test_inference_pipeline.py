"""
Integration tests for Qwen3-VL-2B.

Tests complete inference pipeline from input to output.
"""

import unittest

from inference_pio.core.engine.backend import Tensor
from inference_pio.models.qwen3_vl_2b.config import (
    Qwen3VL2BConfig,
    Qwen3VLMergerConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)
from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.sampling import sample_logits


def _create_test_config(
    vocab_size: int = 1000,
    hidden_size: int = 256,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    intermediate_size: int = 512,
) -> Qwen3VL2BConfig:
    """
    Create a test configuration with valid parameters.

    Constraints:
    - head_dim: multiple of 8, >= 64 for RoPE
    - num_key_value_heads <= num_attention_heads
    - hidden_size must equal num_attention_heads * head_dim

    Args:
        vocab_size: Vocabulary size
        hidden_size: Hidden dimension (must equal num_attention_heads * head_dim)
        num_hidden_layers: Number of transformer layers
        num_attention_heads: Number of attention heads
        num_key_value_heads: Number of KV heads for GQA (<= num_attention_heads)
        head_dim: Head dimension (multiple of 8, >= 64)
        intermediate_size: MLP intermediate dimension

    Returns:
        Qwen3VL2BConfig instance configured for testing
    """
    text_config = Qwen3VLTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
    )
    vision_config = Qwen3VLVisionConfig()
    merger_config = Qwen3VLMergerConfig()

    return Qwen3VL2BConfig(
        text_config=text_config,
        vision_config=vision_config,
        merger_config=merger_config,
    )


class TestInferencePipeline(unittest.TestCase):
    """Test complete inference from input to output."""

    def test_full_inference_pipeline(self) -> None:
        """Test complete inference from input to output."""
        config = _create_test_config(
            vocab_size=1000,
            hidden_size=256,  # = num_attention_heads * head_dim = 4 * 64
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            intermediate_size=512,
        )
        # Use skip_weight_init=True for faster testing
        model = Qwen3VL2BModel(config, skip_weight_init=True)

        # Create input (batch=1, seq_len=10)
        input_ids = Tensor([1, 10], device="cpu")
        input_ids.load([float(i) for i in range(10)])

        # Forward pass - model.forward returns Tensor
        output = model.forward(input_ids)

        # Validate output shape [batch, seq_len, vocab_size]
        self.assertEqual(len(output.shape), 3)
        self.assertEqual(output.shape[0], 1)
        self.assertEqual(output.shape[1], 10)
        self.assertEqual(output.shape[2], 1000)

    def test_generation_with_sampling(self) -> None:
        """Test generation with sampling."""
        vocab_size = 100
        seq_len = 5
        config = _create_test_config(
            vocab_size=vocab_size,
            hidden_size=256,  # = num_attention_heads * head_dim = 4 * 64
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            intermediate_size=128,
        )
        # Use skip_weight_init=True for faster testing
        model = Qwen3VL2BModel(config, skip_weight_init=True)

        # Create input (batch=1, seq_len=5)
        input_ids = Tensor([1, seq_len])
        input_ids.load([1.0] * seq_len)

        # Forward pass - model.forward returns Tensor
        output = model.forward(input_ids)

        # Sample from logits at last position
        # output.shape = [batch, seq_len, vocab_size]
        output_list = output.to_list()
        # Get logits for last token (flattened)
        last_token_start = (seq_len - 1) * vocab_size
        last_token_logits = output_list[last_token_start : last_token_start + vocab_size]
        token = sample_logits(last_token_logits, temperature=0.8, top_p=0.9)

        self.assertIsInstance(token, int)
        self.assertGreaterEqual(token, 0)
        self.assertLess(token, vocab_size)

    def test_batch_inference(self) -> None:
        """Test batch inference with multiple sequences."""
        config = _create_test_config(
            vocab_size=500,
            hidden_size=256,  # = num_attention_heads * head_dim = 4 * 64
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            intermediate_size=256,
        )
        model = Qwen3VL2BModel(config, skip_vision=True)

        # Batch of 2 sequences, length 8
        input_ids = Tensor([2, 8], device="cpu")
        input_ids.load([float(i % 10) for i in range(16)])

        # Forward pass - model.forward returns Tensor
        output = model.forward(input_ids)

        # Validate output shape [batch, seq_len, vocab_size]
        self.assertEqual(len(output.shape), 3)
        self.assertEqual(output.shape[0], 2)
        self.assertEqual(output.shape[1], 8)
        self.assertEqual(output.shape[2], 500)


if __name__ == "__main__":
    unittest.main()
