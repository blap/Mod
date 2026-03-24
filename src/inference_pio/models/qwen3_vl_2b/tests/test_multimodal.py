"""
Integration tests for Qwen3-VL-2B multimodal components.

Tests vision encoder, projector, and LLM integration.

Architecture constraints for test configs:
- hidden_size % num_attention_heads == 0
- head_dim >= sum(mrope_section) = 64
- num_key_value_heads <= num_attention_heads

Usage:
    python -m unittest tests.models.qwen3_vl_2b.test_multimodal -v
"""

import random
import time
import unittest

from inference_pio.core.engine.backend import Tensor
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.multimodal_projector.merger import VisionLanguageMerger
from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder


def _create_small_test_config() -> Qwen3VL2BConfig:
    """
    Create small test configuration for multimodal integration tests.

    Architecture constraints:
    - hidden_size % num_attention_heads == 0
    - head_dim >= dim_rope (mrope_section sum = 64 for full config)
    - num_key_value_heads <= num_attention_heads

    Returns:
        Qwen3VL2BConfig with minimal architecture for fast testing
    """
    config = Qwen3VL2BConfig()

    # Text config with valid architecture constraints
    config.text_config.num_hidden_layers = 1
    config.text_config.hidden_size = 128  # Must be divisible by num_attention_heads
    config.text_config.num_attention_heads = 4
    config.text_config.num_key_value_heads = 2  # GQA: must be <= num_attention_heads
    config.text_config.head_dim = 64  # Must be >= sum(mrope_section) = 64
    config.text_config.intermediate_size = 256
    config.text_config.vocab_size = 500

    # Configure MRoPE with reduced dimensions for testing
    config.text_config.rope_scaling = {
        "mrope_interleaved": True,
        "mrope_section": [24, 20, 20],  # Sum = 64, matches head_dim
        "rope_type": "default",
    }

    return config


def _create_multimodal_config() -> Qwen3VL2BConfig:
    """Create configuration for multimodal testing."""
    config = Qwen3VL2BConfig()
    # Use reduced config for faster testing
    config.text_config.num_hidden_layers = 2
    config.text_config.hidden_size = 64
    config.text_config.num_attention_heads = 4
    config.text_config.num_key_value_heads = 2
    config.text_config.head_dim = 64
    config.text_config.intermediate_size = 512
    config.text_config.vocab_size = 1000
    return config


class TestVisionLanguageMerger(unittest.TestCase):
    """Test vision-language merger component."""

    def test_merger_forward(self):
        """Test vision-language merger forward pass."""
        # Use correct parameter names from VisionLanguageMerger.__init__
        merger = VisionLanguageMerger(
            vision_hidden_size=64, hidden_size=128, compression_ratio=4, intermediate_size=256
        )

        # Create dummy vision features
        # After 2x2 spatial merge: [batch, num_tokens, merged_hidden]
        # merged_hidden = vision_hidden_size * compression_ratio = 64 * 4 = 256
        vision_features = Tensor([1, 10, 256])
        vision_features.load([0.1] * (1 * 10 * 256))

        output = merger(vision_features)

        # Validate output shape [batch, seq, hidden_size]
        self.assertEqual(output.shape, (1, 10, 128))

    def test_merger_with_different_batch_sizes(self):
        """Test merger with various batch sizes."""
        merged_hidden = 1024 * 4  # = 4096

        for batch_size in [1, 2, 4]:
            with self.subTest(batch_size=batch_size):
                merger = VisionLanguageMerger(
                    vision_hidden_size=1024,
                    hidden_size=512,
                    compression_ratio=4,
                    intermediate_size=2048,
                )

                num_tokens = 640
                vision_features = Tensor([batch_size, num_tokens, merged_hidden])

                random.seed(42)
                feature_data = [
                    random.gauss(0, 1) for _ in range(batch_size * num_tokens * merged_hidden)
                ]
                vision_features.load(feature_data)

                output = merger(vision_features)

                # Merger projects dimensions, doesn't compress tokens
                self.assertEqual(output.shape, (batch_size, num_tokens, 512))


class TestMultimodalIntegration(unittest.TestCase):
    """Test multimodal component integration."""

    def test_vision_language_merger(self) -> None:
        """Test vision-language merger forward pass."""
        merger = VisionLanguageMerger(
            vision_hidden_size=64, hidden_size=128, compression_ratio=4, intermediate_size=256
        )

        vision_features = Tensor([1, 10, 256])
        vision_features.load([0.1] * (1 * 10 * 256))

        output = merger(vision_features)

        self.assertEqual(output.shape, (1, 10, 128))

    def test_model_creation(self) -> None:
        """Test model creation with valid config."""
        config = _create_small_test_config()
        model = Qwen3VL2BModel(config, device="cpu")

        self.assertIsNotNone(model)
        self.assertIsNotNone(model.embed_tokens)
        self.assertIsNotNone(model.layers)
        self.assertEqual(len(model.layers), config.text_config.num_hidden_layers)

    def test_model_with_skip_vision(self) -> None:
        """Test model creation with skip_vision=True."""
        config = _create_small_test_config()
        model = Qwen3VL2BModel(config, device="cpu", skip_vision=True)

        self.assertIsNotNone(model)
        self.assertIsNotNone(model.embed_tokens)
        self.assertIsNone(model.visual)


class TestVisionEncoderReal(unittest.TestCase):
    """Tests for real vision encoder."""

    def _create_vision_config(self):
        """Helper to create VisionConfig without vision_config = None."""

        class VisionConfig:
            in_channels = 3
            hidden_size = 1024
            intermediate_size = 4096
            num_heads = 16
            depth = 0
            patch_size = 14
            image_size = 112
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = [5, 11, 17]

        return VisionConfig()

    def test_vision_encoder_forward(self):
        """Test vision encoder forward pass with dummy image tensor."""
        config = self._create_vision_config()
        vision_encoder = SigLIP2VisionEncoder(config, device="cpu")

        batch_size = 1
        channels = 3
        height = 112
        width = 112
        image_tensor = Tensor([batch_size, channels, height, width])

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor.load(pixel_data)

        start = time.perf_counter()
        vision_features = vision_encoder(image_tensor)
        elapsed = time.perf_counter() - start

        self.assertIsNotNone(vision_features)
        self.assertTrue(hasattr(vision_features, "shape"))

        _num_patches = (224 // 14) ** 2  # 16*16 = 64  # noqa: F841
        self.assertEqual(vision_features.shape[0], batch_size)
        self.assertEqual(vision_features.shape[1], 64)
        self.assertEqual(vision_features.shape[2], 1024)

        print(f"Vision encoder forward: {elapsed:.3f}s")

    def test_vision_encoder_batched(self):
        """Test vision encoder with batched images."""
        config = self._create_vision_config()
        vision_encoder = SigLIP2VisionEncoder(config, device="cpu")

        batch_size = 2
        channels = 3
        height = 112
        width = 112
        image_tensor = Tensor([batch_size, channels, height, width])

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor.load(pixel_data)

        vision_features = vision_encoder(image_tensor)

        self.assertIsNotNone(vision_features)
        (224 // 14) ** 2
        self.assertEqual(vision_features.shape[0], batch_size)
        self.assertEqual(vision_features.shape[1], 64)


class TestMultimodalForwardReal(unittest.TestCase):
    """Tests for complete multimodal forward pass."""

    def test_multimodal_forward_with_vision(self):
        """Test complete multimodal forward pass with vision features."""
        config = _create_multimodal_config()

        model = Qwen3VL2BModel(
            config,
            device="cpu",
            skip_weight_init=True,
            skip_vision=False,
        )

        self.assertTrue(hasattr(model, "projector"))

        batch_size = 1
        channels = 3
        height = 112
        width = 112
        image_tensor = Tensor([batch_size, channels, height, width])

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor.load(pixel_data)

        class VisionConfig:
            in_channels = 3
            hidden_size = 1024
            intermediate_size = 4096
            num_heads = 16
            depth = 0
            patch_size = 14
            image_size = 112
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = [5, 11, 17]

        vision_config = VisionConfig()
        vision_encoder = SigLIP2VisionEncoder(vision_config, device="cpu")

        vision_start = time.perf_counter()
        vision_features = vision_encoder(image_tensor)
        vision_time = time.perf_counter() - vision_start

        merger_start = time.perf_counter()
        merged_features = model.projector(vision_features)
        merger_time = time.perf_counter() - merger_start

        seq_len = 10
        input_ids = Tensor([batch_size, seq_len])
        input_ids.load([float(i) for i in range(100, 100 + seq_len)])

        forward_start = time.perf_counter()
        output = model(input_ids, vision_features=merged_features)
        forward_time = time.perf_counter() - forward_start

        self.assertIsNotNone(output)
        self.assertEqual(output.shape[0], batch_size)
        self.assertEqual(output.shape[1], seq_len)
        self.assertEqual(output.shape[2], config.text_config.vocab_size)

        print(
            f"Multimodal forward - Vision: {vision_time:.3f}s, Merger: {merger_time:.3f}s, Forward: {forward_time:.3f}s"
        )

    def test_multimodal_text_only_fallback(self):
        """Test model forward pass without vision features (text-only mode)."""
        config = _create_multimodal_config()

        model = Qwen3VL2BModel(
            config,
            device="cpu",
            skip_weight_init=True,
            skip_vision=True,
        )

        batch_size = 1
        seq_len = 8
        input_ids = Tensor([batch_size, seq_len])
        input_ids.load([float(i) for i in range(50, 50 + seq_len)])

        output = model(input_ids)

        self.assertIsNotNone(output)
        self.assertEqual(output.shape, (batch_size, seq_len, config.text_config.vocab_size))


class TestMultimodalPipeline(unittest.TestCase):
    """Integration tests for complete multimodal pipeline."""

    def test_full_multimodal_pipeline(self):
        """Test complete multimodal pipeline: image -> vision -> merger -> LLM."""
        config = _create_multimodal_config()

        model = Qwen3VL2BModel(
            config,
            device="cpu",
            skip_weight_init=True,
            skip_vision=False,
        )

        batch_size = 1
        image_tensor = Tensor([batch_size, 3, 384, 384])
        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * 3 * 384 * 384)]
        image_tensor.load(pixel_data)

        total_start = time.perf_counter()

        class VisionConfig:
            in_channels = 3
            hidden_size = 1024
            intermediate_size = 4096
            num_heads = 16
            depth = 0
            patch_size = 14
            image_size = 112
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = [5, 11, 17]

        vision_config = VisionConfig()
        vision_encoder = SigLIP2VisionEncoder(vision_config, device="cpu")

        image_tensor = Tensor([batch_size, 3, 112, 112])
        image_tensor.load([0.5] * (batch_size * 3 * 112 * 112))

        vision_features = vision_encoder(image_tensor)
        merged_features = model.projector(vision_features)

        seq_len = 5
        input_ids = Tensor([batch_size, seq_len])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])

        output = model(input_ids, vision_features=merged_features)

        total_time = time.perf_counter() - total_start

        self.assertIsNotNone(output)
        self.assertEqual(output.shape[2], config.text_config.vocab_size)

        print(f"Full multimodal pipeline: {total_time:.3f}s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
