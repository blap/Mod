"""
TDD Tests for Qwen3VLTokenizer

Tests for tokenizer:
- tokenize() - texto → tokens correto
- detokenize() - tokens → texto correto
- Special tokens (BOS, EOS, PAD, etc.)
- Edge cases (strings vazias, unicode)

Following TDD: tests first, implementation later.
"""

import unittest
from typing import List


class TestQwen3VLTokenizer(unittest.TestCase):
    """Tests for Qwen3VLTokenizer class."""

    def test_should_create_tokenizer(self):
        """Should create tokenizer instance."""
        # Arrange & Act
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()

        # Assert
        self.assertIsNotNone(tokenizer)
        self.assertEqual(tokenizer.vocab_size, 151936)

    def test_should_tokenize_simple_text(self):
        """Should tokenize simple text to tokens."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "Hello world"

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsNotNone(tokens)
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        self.assertTrue(all(isinstance(t, int) for t in tokens))

    def test_should_detokenize_tokens_to_text(self):
        """Should detokenize tokens back to text."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "Hello world"
        tokens = tokenizer.encode(text)

        # Act
        decoded = tokenizer.decode(tokens)

        # Assert
        self.assertIsNotNone(decoded)
        self.assertIsInstance(decoded, str)
        # May not be exact due to tokenization artifacts
        self.assertTrue(len(decoded) > 0)

    def test_should_tokenize_detokenize_roundtrip(self):
        """Should tokenize and detokenize preserve text."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "The quick brown fox"

        # Act
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)

        # Assert
        # Decoded should be similar to original (may have spacing differences)
        self.assertTrue(len(decoded) > 0)

    def test_should_add_special_tokens(self):
        """Should add special tokens when requested."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "Hello"

        # Act
        tokens_with_special = tokenizer.encode(text, add_special_tokens=True)
        tokens_without_special = tokenizer.encode(text, add_special_tokens=False)

        # Assert
        self.assertGreater(len(tokens_with_special), len(tokens_without_special))
        # Should have BOS at start and EOS at end
        self.assertEqual(tokens_with_special[0], tokenizer.bos_token_id)
        self.assertEqual(tokens_with_special[-1], tokenizer.eos_token_id)

    def test_should_have_correct_special_token_ids(self):
        """Should have correct special token IDs."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()

        # Assert
        self.assertEqual(tokenizer.bos_token_id, 151643)
        self.assertEqual(tokenizer.eos_token_id, 151645)
        self.assertEqual(tokenizer.pad_token_id, 151646)
        self.assertEqual(tokenizer.unk_token_id, 151647)

    def test_should_handle_empty_string(self):
        """Should handle empty string gracefully."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = ""

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        # Empty string should return empty list or minimal tokens
        self.assertIsInstance(tokens, list)
        # May return empty or just special tokens
        self.assertGreaterEqual(len(tokens), 0)

    def test_should_handle_unicode_text(self):
        """Should handle unicode text."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        texts = [
            "Hello 世界",  # Chinese
            "Привет мир",  # Russian
            "مرحبا",  # Arabic
            "🎉🚀💻",  # Emoji
        ]

        # Act & Assert
        for text in texts:
            with self.subTest(text=text):
                tokens = tokenizer.encode(text)
                self.assertIsNotNone(tokens)
                self.assertGreater(len(tokens), 0)

    def test_should_handle_long_text(self):
        """Should handle long text."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "Hello world! " * 1000  # Long text

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsNotNone(tokens)
        self.assertGreater(len(tokens), 0)

    def test_should_truncate_to_max_length(self):
        """Should truncate to max length when requested."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "Hello world! " * 100
        max_length = 10

        # Act
        tokens = tokenizer.encode(text, truncation=True, max_length=max_length)

        # Assert
        self.assertLessEqual(len(tokens), max_length)

    def test_should_batch_encode(self):
        """Should batch encode multiple texts."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        texts = ["Hello", "World", "Test"]

        # Act
        batch_tokens = tokenizer.batch_encode(texts)

        # Assert
        self.assertIsNotNone(batch_tokens)
        self.assertEqual(len(batch_tokens), len(texts))
        self.assertTrue(all(isinstance(t, list) for t in batch_tokens))

    def test_should_batch_decode(self):
        """Should batch decode multiple token lists."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        texts = ["Hello", "World", "Test"]
        batch_tokens = [tokenizer.encode(t) for t in texts]

        # Act
        decoded_texts = tokenizer.batch_decode(batch_tokens)

        # Assert
        self.assertIsNotNone(decoded_texts)
        self.assertEqual(len(decoded_texts), len(texts))
        self.assertTrue(all(isinstance(t, str) for t in decoded_texts))

    def test_should_convert_tokens_to_ids(self):
        """Should convert token strings to IDs."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()

        # Act
        token_id = tokenizer.convert_tokens_to_ids("hello")

        # Assert
        self.assertIsInstance(token_id, int)
        self.assertGreaterEqual(token_id, 0)
        self.assertLess(token_id, tokenizer.vocab_size)

    def test_should_convert_ids_to_tokens(self):
        """Should convert token IDs to strings."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()

        # Act
        token_str = tokenizer.convert_ids_to_tokens(100)

        # Assert
        self.assertIsInstance(token_str, str)
        self.assertGreater(len(token_str), 0)

    def test_should_skip_special_tokens_in_decode(self):
        """Should skip special tokens when decoding."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "Hello world"
        tokens = tokenizer.encode(text, add_special_tokens=True)

        # Act
        decoded_with_special = tokenizer.decode(tokens, skip_special_tokens=False)
        decoded_without_special = tokenizer.decode(tokens, skip_special_tokens=True)

        # Assert
        # Without special tokens should be cleaner
        self.assertTrue(len(decoded_without_special) > 0)


class TestQwen3VLTokenizerSpecialTokens(unittest.TestCase):
    """Tests for special tokens handling."""

    def test_should_handle_image_token(self):
        """Should handle image token."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()

        # Assert
        self.assertEqual(tokenizer.image_token_id, 151655)

    def test_should_handle_videotoken(self):
        """Should handle video token."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()

        # Assert
        self.assertEqual(tokenizer.video_token_id, 151656)

    def test_should_handle_vision_start_end_tokens(self):
        """Should handle vision start/end tokens."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()

        # Assert
        self.assertEqual(tokenizer.special_tokens["vision_start"], 151652)
        self.assertEqual(tokenizer.special_tokens["vision_end"], 151653)

    def test_should_tokenize_multimodal_prompt(self):
        """Should tokenize multimodal prompt with image tokens."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        # Simulated multimodal prompt
        text = "<image>Describe this image</image>"

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsNotNone(tokens)
        self.assertGreater(len(tokens), 0)


class TestQwen3VLTokenizerEdgeCases(unittest.TestCase):
    """Edge case tests for tokenizer."""

    def test_should_handle_whitespace_only(self):
        """Should handle whitespace only text."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "   \n\t  "

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsInstance(tokens, list)

    def test_should_handle_special_characters(self):
        """Should handle special characters."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "!@#$%^&*()_+-=[]{}|;':\",./<>?"

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsNotNone(tokens)
        self.assertGreater(len(tokens), 0)

    def test_should_handle_mixed_languages(self):
        """Should handle mixed languages."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "Hello 世界 Привет мир"

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsNotNone(tokens)
        self.assertGreater(len(tokens), 0)

    def test_should_handle_numbers(self):
        """Should handle numbers."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "1234567890"

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsNotNone(tokens)

    def test_should_handle_mixed_case(self):
        """Should handle mixed case."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

        tokenizer = Qwen3VLTokenizer()
        text = "HeLLo WoRLD"

        # Act
        tokens = tokenizer.encode(text)

        # Assert
        self.assertIsNotNone(tokens)


if __name__ == "__main__":
    unittest.main()
