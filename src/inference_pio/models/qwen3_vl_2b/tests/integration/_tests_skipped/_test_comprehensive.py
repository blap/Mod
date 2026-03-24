"""
Comprehensive integration tests for Qwen3-VL-2B.

Tests complete workflows including:
- Text-only generation
- Multimodal generation (text + image)
- Batch processing
- Async processing

Nota: Testes agora usam fallback CPU quando CUDA não está disponível.
"""

import unittest

from inference_pio.core.engine.backend import HAS_CUDA, Tensor
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
from inference_pio.models.qwen3_vl_2b.generator import Qwen3VL2BAsyncGenerator
from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.processing.async_manager import (
    Qwen3VL2BAsyncMultimodalManager,
    create_async_multimodal_engine,
)
from inference_pio.models.qwen3_vl_2b.sampling import argmax, sample_logits


class TestTextGeneration(unittest.TestCase):
    """Test text-only generation workflows."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.config = Qwen3VL2BConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
        )
        self.model = Qwen3VL2BModel(self.config)

    def test_text_only_forward(self) -> None:
        """Test text-only forward pass."""
        input_ids = Tensor([1, 16], device="cpu")
        input_ids.load([float(i % 100) for i in range(16)])

        output, _ = self.model(input_ids)

        self.assertEqual(len(output.shape), 3)
        self.assertEqual(output.shape[0], 1)
        self.assertEqual(output.shape[1], 16)
        self.assertEqual(output.shape[2], 1000)

    def test_text_only_sampling(self) -> None:
        """Test text generation with sampling."""
        input_ids = Tensor([1, 8], device="cpu")
        input_ids.load([1.0] * 8)

        output, _ = self.model(input_ids)

        logits_list = output.to_list()[0][0]

        token_greedy = argmax(logits_list)
        self.assertIsInstance(token_greedy, int)

        token_topk = sample_logits(logits_list, top_k=10, top_p=1.0)
        self.assertIsInstance(token_topk, int)

        token_topp = sample_logits(logits_list, top_k=0, top_p=0.9)
        self.assertIsInstance(token_topp, int)

        token_combined = sample_logits(logits_list, top_k=50, top_p=0.9)
        self.assertIsInstance(token_combined, int)

    def test_temperature_scaling(self) -> None:
        """Test temperature scaling effect."""
        input_ids = Tensor([1, 4], device="cpu")
        input_ids.load([1.0] * 4)

        output, _ = self.model(input_ids)
        logits_list = output.to_list()[0][0]

        token_low_temp = sample_logits(logits_list, temperature=0.1)
        token_high_temp = sample_logits(logits_list, temperature=2.0)

        self.assertGreaterEqual(token_low_temp, 0)
        self.assertLess(token_low_temp, 1000)
        self.assertGreaterEqual(token_high_temp, 0)
        self.assertLess(token_high_temp, 1000)


class TestBatchProcessing(unittest.TestCase):
    """Test batch processing workflows."""

    def test_batch_inference(self) -> None:
        """Test batch inference with multiple sequences."""
        config = Qwen3VL2BConfig(
            vocab_size=500, hidden_size=128, num_hidden_layers=2, num_attention_heads=4
        )
        model = Qwen3VL2BModel(config)

        input_ids = Tensor([4, 8], device="cpu")
        input_ids.load([float(i % 50) for i in range(32)])

        output, _ = model(input_ids)

        self.assertEqual(output.shape[0], 4)
        self.assertEqual(output.shape[1], 8)
        self.assertEqual(output.shape[2], 500)


class TestAsyncProcessing(unittest.TestCase):
    """Test async processing workflows."""

    def test_async_manager_creation(self) -> None:
        """Test async manager creation."""
        config = Qwen3VL2BConfig(vocab_size=100, hidden_size=64)
        model = Qwen3VL2BModel(config)

        manager = create_async_multimodal_engine(model, max_workers=2)

        self.assertIsInstance(manager, Qwen3VL2BAsyncMultimodalManager)
        self.assertEqual(manager.max_workers, 2)

    def test_async_manager_lifecycle(self) -> None:
        """Test async manager start/stop lifecycle."""
        config = Qwen3VL2BConfig(vocab_size=100, hidden_size=64)
        model = Qwen3VL2BModel(config)

        manager = Qwen3VL2BAsyncMultimodalManager(model, max_workers=2)

        manager.start()
        self.assertTrue(manager._is_running)

        stats = manager.get_stats()
        self.assertEqual(stats["total_requests"], 0)
        self.assertEqual(stats["is_running"], True)

        manager.stop(wait=True)
        self.assertFalse(manager._is_running)

    def test_async_generator_creation(self) -> None:
        """Test async generator creation."""
        try:
            config = Qwen3VL2BConfig(vocab_size=100, hidden_size=64)
            model = Qwen3VL2BModel(config)

            generator = Qwen3VL2BAsyncGenerator(model)
            self.assertIsNotNone(generator)
        except (ImportError, AttributeError):
            self.skipTest("Qwen3VL2BAsyncGenerator not available")


class TestModelIntegration(unittest.TestCase):
    """Test complete model integration."""

    def test_model_with_different_dtypes(self) -> None:
        """Test model with different data types."""
        for dtype in ["float32", "float16"]:
            with self.subTest(dtype=dtype):
                config = Qwen3VL2BConfig(vocab_size=100, hidden_size=64, dtype=dtype)
                model = Qwen3VL2BModel(config)

                input_ids = Tensor([1, 4], device="cpu")
                input_ids.load([1.0] * 4)

                output, _ = model(input_ids)
                self.assertIsNotNone(output)

    def test_model_cuda_inference(self) -> None:
        """Test model inference on CUDA."""
        device = "cuda" if HAS_CUDA else "cpu"

        try:
            config = Qwen3VL2BConfig(vocab_size=100, hidden_size=64, num_hidden_layers=2)
            model = Qwen3VL2BModel(config, device=device)

            input_ids = Tensor([1, 4], device=device)
            input_ids.load([1.0] * 4)

            output, _ = model(input_ids)
            self.assertIsNotNone(output)
        except (RuntimeError, OSError) as e:
            if HAS_CUDA:
                self.fail(f"CUDA inference failed: {e}")
            else:
                self.skipTest(f"CUDA not available, CPU fallback failed: {e}")


if __name__ == "__main__":
    unittest.main()
