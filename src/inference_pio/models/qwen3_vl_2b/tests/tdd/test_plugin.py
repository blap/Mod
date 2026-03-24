"""
TDD Tests for Qwen3VL2BPlugin

Tests for plugin interface:
- Qwen3VL2BPlugin.initialize() - inicializa com backend
- Qwen3VL2BPlugin.generate_text() - geração funciona
- Qwen3VL2BPlugin.infer() - inferência funciona
- Qwen3VL2BPlugin.tokenize()/detokenize() - tokenização
- Integração com CPU/CUDA plugins
- Edge cases (modelo não carregado, backend inválido)

Following TDD: tests first, implementation later.
"""

import unittest
from typing import Any, Dict, List


class TestQwen3VL2BPlugin(unittest.TestCase):
    """Tests for Qwen3VL2BPlugin class."""

    def test_should_create_plugin(self):
        """Should create plugin instance."""
        # Arrange & Act
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()

        # Assert
        self.assertIsNotNone(plugin)

    def test_should_initialize_plugin(self):
        """Should initialize plugin successfully."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()

        # Act
        result = plugin.initialize()

        # Assert
        self.assertTrue(result)

    def test_should_initialize_with_custom_config(self):
        """Should initialize with custom config."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()

        # Act
        result = plugin.initialize(
            hidden_size=1024,
            num_hidden_layers=12,
            device="cpu",
        )

        # Assert
        self.assertTrue(result)

    def test_should_tokenize_text(self):
        """Should tokenize text to token IDs."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()

        # Act
        tokens = plugin.tokenize("Hello world")

        # Assert
        self.assertIsNotNone(tokens)
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

    def test_should_detokenize_tokens(self):
        """Should detokenize tokens to text."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            text = "Hello world"
            tokens = plugin.tokenize(text)

        # Act
        decoded = plugin.detokenize(tokens)

        # Assert
        self.assertIsNotNone(decoded)
        self.assertIsInstance(decoded, str)

    def test_should_generate_text(self):
        """Should generate text from prompt."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            prompt = "Hello, how are you?"

        # Act
        generated = plugin.generate_text(prompt, max_new_tokens=10)

        # Assert
        self.assertIsNotNone(generated)
        self.assertIsInstance(generated, str)
        self.assertGreater(len(generated), 0)

    def test_should_infer_from_string(self):
        """Should infer from string input."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            prompt = "Test prompt"

        # Act
        result = plugin.infer(prompt)

        # Assert
        self.assertIsNotNone(result)

    def test_should_infer_from_tensor(self):
        """Should infer from tensor input."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.core.engine.backend import Tensor
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            input_tensor = Tensor([1, 5])
            input_tensor.load([1.0, 2.0, 3.0, 4.0, 5.0])

        # Act
        result = plugin.infer(input_tensor)

        # Assert
        self.assertIsNotNone(result)

    def test_should_cleanup_plugin(self):
        """Should cleanup plugin resources."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()

        # Act
        result = plugin.cleanup()

        # Assert
        self.assertTrue(result)

    def test_should_have_device_info(self):
        """Should have device info."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()

        # Act
        info = plugin.get_device_info()

        # Assert
        self.assertIsNotNone(info)
        self.assertIsInstance(info, dict)
        self.assertIn("device", info)


class TestQwen3VL2BPluginBatchInference(unittest.TestCase):
    """Tests for batch inference."""

    def test_should_infer_batch(self):
        """Should infer batch of requests."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            requests = ["Hello", "World", "Test"]

        # Act
        results = plugin.infer_batch(requests)

        # Assert
        self.assertIsNotNone(results)
        self.assertEqual(len(results), len(requests))

    def test_should_handle_empty_batch(self):
        """Should handle empty batch."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            requests = []

        # Act
        results = plugin.infer_batch(requests)

        # Assert
        self.assertIsNotNone(results)
        self.assertEqual(len(results), 0)


class TestQwen3VL2BPluginEdgeCases(unittest.TestCase):
    """Edge case tests for plugin."""

    def test_should_handle_empty_prompt(self):
        """Should handle empty prompt."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            prompt = ""

        # Act
        generated = plugin.generate_text(prompt, max_new_tokens=10)

        # Assert
        self.assertIsNotNone(generated)

    def test_should_handle_long_prompt(self):
        """Should handle long prompt."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            prompt = "Hello world! " * 100

        # Act
        generated = plugin.generate_text(prompt, max_new_tokens=10)

        # Assert
        self.assertIsNotNone(generated)

    def test_should_handle_unicode_text(self):
        """Should handle unicode text."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            prompt = "Hello 世界 Привет"

        # Act
        tokens = plugin.tokenize(prompt)
        decoded = plugin.detokenize(tokens)

        # Assert
        self.assertIsNotNone(tokens)
        self.assertIsNotNone(decoded)

    def test_should_handle_invalid_backend(self):
        """Should handle invalid backend gracefully."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()

        # Act & Assert - Should not crash with invalid device
        result = plugin.initialize(device="invalid_device")
        # May return False or handle gracefully
        self.assertIsInstance(result, bool)

    def test_should_generate_with_different_max_tokens(self):
        """Should generate with different max token counts."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()
            plugin.initialize()
            prompt = "Test"

        # Act & Assert
        for max_tokens in [5, 10, 50]:
            with self.subTest(max_tokens=max_tokens):
                generated = plugin.generate_text(prompt, max_new_tokens=max_tokens)
                self.assertIsNotNone(generated)


class TestQwen3VL2BPluginIntegration(unittest.TestCase):
    """Integration tests for plugin with CPU/CUDA."""

    def test_should_work_with_cpu_backend(self):
        """Should work with CPU backend."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()

        # Act
        result = plugin.initialize(device="cpu")

        # Assert
        self.assertTrue(result)

    def test_should_handle_cuda_if_available(self):
        """Should handle CUDA if available."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()

        # Act
        result = plugin.initialize(device="cuda")

        # Assert - Should not crash even if CUDA unavailable
        self.assertIsInstance(result, bool)

    def test_should_have_plugin_metadata(self):
        """Should have plugin metadata."""
        # Arrange
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin

            plugin = Qwen3VL2BPlugin()

        # Assert
        self.assertIsNotNone(plugin.metadata)
        self.assertEqual(plugin.metadata.name, "Qwen3-VL-2B")


if __name__ == "__main__":
    unittest.main()
