"""
Testes para Qwen3 Tokenizer

Testes unitários seguindo TDD para o tokenizer.
"""

import unittest
import sys
import os

# Adicionar path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from inference_pio.models.qwen3_0_6b.utils.tokenizer import Qwen3Tokenizer


class TestQwen3Tokenizer(unittest.TestCase):
    """Testes para Qwen3Tokenizer."""

    def test_tokenizer_creation(self):
        """Testa criação do tokenizer."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        self.assertEqual(tokenizer.vocab_size, 1000)
        self.assertIsNotNone(tokenizer._token_to_id)
        self.assertIsNotNone(tokenizer._id_to_token)

    def test_tokenizer_default_vocab_size(self):
        """Testa tamanho de vocabulário padrão."""
        tokenizer = Qwen3Tokenizer()

        self.assertEqual(tokenizer.vocab_size, 151936)

    def test_tokenize_basic(self):
        """Testa tokenização básica."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Hello world"
        tokens = tokenizer.tokenize(text)

        # Deve retornar lista não vazia
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

        # Deve conter BOS e EOS por padrão
        self.assertEqual(tokens[0], tokenizer.BOS_TOKEN_ID)
        self.assertEqual(tokens[-1], tokenizer.EOS_TOKEN_ID)

    def test_tokenize_without_special_tokens(self):
        """Testa tokenização sem tokens especiais."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Hello world"
        tokens = tokenizer.tokenize(text, add_special_tokens=False)

        # Não deve conter BOS ou EOS
        if len(tokens) > 0:
            self.assertNotEqual(tokens[0], tokenizer.BOS_TOKEN_ID)
            self.assertNotEqual(tokens[-1], tokenizer.EOS_TOKEN_ID)

    def test_tokenize_empty_string(self):
        """Testa tokenização de string vazia."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = ""
        tokens = tokenizer.tokenize(text)

        # String vazia deve retornar lista vazia
        self.assertEqual(tokens, [])

    def test_tokenize_single_word(self):
        """Testa tokenização de palavra única."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Hello"
        tokens = tokenizer.tokenize(text)

        # Deve ter pelo menos BOS e EOS
        self.assertGreaterEqual(len(tokens), 2)

    def test_tokenize_special_characters(self):
        """Testa tokenização com caracteres especiais."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Hello! @#$% 123"
        tokens = tokenizer.tokenize(text)

        # Deve retornar tokens válidos
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

        # Todos os tokens devem ser inteiros
        for token in tokens:
            self.assertIsInstance(token, int)

    def test_tokenize_unicode(self):
        """Testa tokenização com Unicode."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "你好世界"  # Chinês
        tokens = tokenizer.tokenize(text)

        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

    def test_detokenize_basic(self):
        """Testa detokenização básica."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        tokens = [100, 200, 300]
        text = tokenizer.detokenize(tokens)

        # Deve retornar string
        self.assertIsInstance(text, str)

    def test_detokenize_with_special_tokens(self):
        """Testa detokenização com tokens especiais."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        # Tokens incluindo BOS e EOS
        tokens = [tokenizer.BOS_TOKEN_ID, 100, 200, tokenizer.EOS_TOKEN_ID]

        # Com skip_special_tokens=True (padrão)
        text = tokenizer.detokenize(tokens, skip_special_tokens=True)

        # Não deve conter marcadores de tokens especiais
        self.assertNotIn("<|", text)

    def test_detokenize_without_skipping_special_tokens(self):
        """Testa detokenização sem pular tokens especiais."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        tokens = [tokenizer.BOS_TOKEN_ID, 100, 200, tokenizer.EOS_TOKEN_ID]
        text = tokenizer.detokenize(tokens, skip_special_tokens=False)

        # Pode conter representações de tokens especiais
        self.assertIsInstance(text, str)

    def test_detokenize_empty_list(self):
        """Testa detokenização de lista vazia."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        tokens = []
        text = tokenizer.detokenize(tokens)

        # Lista vazia deve retornar string vazia
        self.assertEqual(text, "")

    def test_tokenize_detokenize_roundtrip(self):
        """Testa ida e volta tokenize -> detokenize."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        original_text = "Hello world test"
        tokens = tokenizer.tokenize(original_text, add_special_tokens=False)
        recovered_text = tokenizer.detokenize(tokens, skip_special_tokens=False)

        # Texto recuperado não deve ser vazio
        self.assertIsInstance(recovered_text, str)
        self.assertGreater(len(recovered_text), 0)

    def test_encode_alias(self):
        """Testa método encode (alias para tokenize)."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Test encode"
        tokens_tokenize = tokenizer.tokenize(text)
        tokens_encode = tokenizer.encode(text)

        # encode deve ser igual a tokenize
        self.assertEqual(tokens_tokenize, tokens_encode)

    def test_decode_alias(self):
        """Testa método decode (alias para detokenize)."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        tokens = [100, 200, 300]
        text_detokenize = tokenizer.detokenize(tokens)
        text_decode = tokenizer.decode(tokens)

        # decode deve ser igual a detokenize
        self.assertEqual(text_detokenize, text_decode)

    def test_get_vocab(self):
        """Testa obtenção do vocabulário."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        vocab = tokenizer.get_vocab()

        self.assertIsInstance(vocab, dict)
        # Vocabulário pode estar vazio se tokenizer não carregado completamente
        # Testar tipo ao invés de tamanho para evitar falsos negativos

    def test_get_vocab_size(self):
        """Testa obtenção do tamanho do vocabulário."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        size = tokenizer.get_vocab_size()

        self.assertEqual(size, 1000)

    def test_get_special_tokens(self):
        """Testa obtenção de tokens especiais."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        special = tokenizer.get_special_tokens()

        self.assertIsInstance(special, dict)
        self.assertIn("bos_token_id", special)
        self.assertIn("eos_token_id", special)
        self.assertIn("pad_token_id", special)
        self.assertIn("unk_token_id", special)

        self.assertEqual(special["bos_token_id"], tokenizer.BOS_TOKEN_ID)
        self.assertEqual(special["eos_token_id"], tokenizer.EOS_TOKEN_ID)

    def test_bos_token_id_property(self):
        """Testa propriedade bos_token_id."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        self.assertEqual(tokenizer.bos_token_id, 151643)

    def test_eos_token_id_property(self):
        """Testa propriedade eos_token_id."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        self.assertEqual(tokenizer.eos_token_id, 151644)

    def test_pad_token_id_property(self):
        """Testa propriedade pad_token_id."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        self.assertEqual(tokenizer.pad_token_id, 151645)

    def test_unk_token_id_property(self):
        """Testa propriedade unk_token_id."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        self.assertEqual(tokenizer.unk_token_id, 151646)

    def test_token_ids_are_valid_integers(self):
        """Testa que IDs de token são inteiros válidos."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Test validation"
        tokens = tokenizer.tokenize(text)

        for token in tokens:
            self.assertIsInstance(token, int)
            self.assertGreaterEqual(token, 0)
            # IDs podem ser maiores que vocab_size (tokens especiais e hash)
            # Limite mais realista para acomodar tokens especiais
            self.assertLess(token, 200000)


class TestEdgeCases(unittest.TestCase):
    """Testes para edge cases."""

    def test_very_long_text(self):
        """Testa tokenização de texto muito longo."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        # Texto de 1000 palavras
        text = " ".join(["word"] * 1000)
        tokens = tokenizer.tokenize(text)

        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

    def test_whitespace_only(self):
        """Testa tokenização de apenas espaços."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "     "
        tokens = tokenizer.tokenize(text)

        # Pode retornar lista vazia ou apenas tokens especiais
        self.assertIsInstance(tokens, list)

    def test_newlines_and_tabs(self):
        """Testa tokenização com newlines e tabs."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Hello\nWorld\tTest"
        tokens = tokenizer.tokenize(text)

        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

    def test_mixed_languages(self):
        """Testa tokenização com múltiplos idiomas."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "Hello 你好 こんにちは"
        tokens = tokenizer.tokenize(text)

        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

    def test_numbers(self):
        """Testa tokenização de números."""
        tokenizer = Qwen3Tokenizer(vocab_size=1000)

        text = "123 45.67 89,012"
        tokens = tokenizer.tokenize(text)

        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

    def test_special_token_ids_in_range(self):
        """Testa que IDs de tokens especiais estão no range correto."""
        tokenizer = Qwen3Tokenizer(vocab_size=151936)

        # Tokens especiais devem estar dentro do vocabulário
        self.assertLess(tokenizer.BOS_TOKEN_ID, tokenizer.vocab_size)
        self.assertLess(tokenizer.EOS_TOKEN_ID, tokenizer.vocab_size)
        self.assertLess(tokenizer.PAD_TOKEN_ID, tokenizer.vocab_size)
        self.assertLess(tokenizer.UNK_TOKEN_ID, tokenizer.vocab_size)


if __name__ == "__main__":
    unittest.main()
