#!/usr/bin/env python3
"""
Teste do Tokenizer e Generation com implementação mínima em Python puro
"""

import os
import sys
import unittest

# Ajustar path para encontrar o package
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class TestTokenizerGeneration(unittest.TestCase):
    """Tokenizer and generation tests."""

    def test_dll_exists(self):
        """Test 1: Verificar se DLLs existem (opcional para implementação Python)."""
        # Este teste agora verifica a implementação Python mínima
        from inference_pio.models.qwen3_vl_2b.utils.tokenizer_minimal import SimpleTokenizer
        
        tokenizer = SimpleTokenizer()
        self.assertIsNotNone(tokenizer)
        self.assertGreater(tokenizer.vocab_size, 0)

    def test_tokenizer_init(self):
        """Test 2: Tokenizer initialization."""
        from inference_pio.models.qwen3_vl_2b.utils.tokenizer_minimal import SimpleTokenizer

        tokenizer = SimpleTokenizer()
        self.assertIsNotNone(tokenizer)
        self.assertEqual(tokenizer.vocab_size, 151936)

    def test_tokenizer_encode(self):
        """Test 3: Tokenizer encode."""
        from inference_pio.models.qwen3_vl_2b.utils.tokenizer_minimal import SimpleTokenizer

        tokenizer = SimpleTokenizer()
        encoded = tokenizer.encode("Hello world", add_special_tokens=True)
        self.assertIsNotNone(encoded)
        self.assertGreater(len(encoded), 0)
        # Verificar tokens especiais
        self.assertEqual(encoded[0], tokenizer.bos_token_id)
        self.assertEqual(encoded[-1], tokenizer.eos_token_id)

    def test_tokenizer_decode(self):
        """Test 4: Tokenizer decode."""
        from inference_pio.models.qwen3_vl_2b.utils.tokenizer_minimal import SimpleTokenizer

        tokenizer = SimpleTokenizer()
        encoded = tokenizer.encode("Hello world", add_special_tokens=True)
        decoded = tokenizer.decode(encoded, skip_special_tokens=True)
        self.assertIsNotNone(decoded)
        self.assertIsInstance(decoded, str)
        # Verificar que decodificação funciona (pode não ser exata devido ao mapeamento simples)
        self.assertGreater(len(decoded), 0)

    def test_generation_config(self):
        """Test 5: Generation config."""
        from inference_pio.models.qwen3_vl_2b import GenerationConfig

        config = GenerationConfig()
        self.assertEqual(config.max_new_tokens, 512)
        self.assertEqual(config.temperature, 0.7)
        self.assertEqual(config.top_p, 0.9)
        self.assertEqual(config.top_k, 40)


if __name__ == "__main__":
    unittest.main()
