#!/usr/bin/env python3
"""
Testes unitários para integração do SpeculativeDecoder no Inferencer.

Estes testes validam:
- Criação do SpeculativeDecoder
- Funcionamento do método speculate
- Funcionamento do método verify
- Integração básica

Usage:
    python models/qwen3_vl_2b/tests/test_speculative_integration.py -v
"""

import logging
import math
import random
import sys
import unittest
from pathlib import Path

# Adicionar root do projeto ao path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

logger = logging.getLogger(__name__)


def _generate_random_logits(length: int, mean: float = 0.0, std: float = 1.0) -> list:
    """Gerar lista de logits aleatórios com distribuição normal aproximada.
    
    Args:
        length: Tamanho da lista
        mean: Média da distribuição
        std: Desvio padrão
        
    Returns:
        Lista de floats aleatórios (logits)
    """
    # Usar Box-Muller transform para gerar distribuição normal
    result = []
    for _ in range(length):
        u1 = random.random()
        u2 = random.random()
        # Evitar log(0)
        u1 = max(u1, 1e-10)
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        result.append(mean + std * z)
    return result


class TestSpeculativeDecoderCreation(unittest.TestCase):
    """Testar criação e inicialização do SpeculativeDecoder."""

    def test_speculative_decoder_created(self):
        """Testar se SpeculativeDecoder é criado com sucesso."""
        from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
            SpeculativeDecoder,
        )

        decoder = SpeculativeDecoder(k=5, vocab_size=151936)

        self.assertIsNotNone(decoder)
        self.assertIsNotNone(decoder.handle)
        self.assertEqual(decoder.k, 5)
        self.assertEqual(decoder.vocab_size, 151936)

    def test_speculative_decoder_get_k(self):
        """Testar método get_k."""
        from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
            SpeculativeDecoder,
        )

        decoder = SpeculativeDecoder(k=5, vocab_size=151936)
        k = decoder.get_k()

        self.assertEqual(k, 5)

    def test_speculative_decoder_get_vocab_size(self):
        """Testar método get_vocab_size."""
        from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
            SpeculativeDecoder,
        )

        decoder = SpeculativeDecoder(k=5, vocab_size=151936)
        vocab_size = decoder.get_vocab_size()

        self.assertEqual(vocab_size, 151936)

    def test_speculative_decoder_version(self):
        """Testar método get_version."""
        from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
            SpeculativeDecoder,
        )

        version = SpeculativeDecoder.get_version()
        self.assertIsInstance(version, str)
        self.assertGreater(len(version), 0)


class TestSpeculativeDecoderSpeculate(unittest.TestCase):
    """Testar método speculate do SpeculativeDecoder."""

    def setUp(self):
        """Configurar decoder para testes."""
        from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
            SpeculativeDecoder,
        )

        self.decoder = SpeculativeDecoder(k=5, vocab_size=151936)

    def test_speculate_returns_tokens(self):
        """Testar se speculate retorna tokens."""
        # Criar logits aleatórios [k * vocab_size] para k posições
        k = 5
        logits = _generate_random_logits(k * 151936)
        logits_list = logits

        tokens = self.decoder.speculate(logits_list)

        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        self.assertLessEqual(len(tokens), k)

    def test_speculate_returns_valid_token_ids(self):
        """Testar se speculate retorna IDs de tokens válidos."""
        k = 5
        logits = _generate_random_logits(k * 151936)
        logits_list = logits

        tokens = self.decoder.speculate(logits_list)

        for token in tokens:
            self.assertIsInstance(token, int)
            self.assertGreaterEqual(token, 0)
            self.assertLess(token, 151936)

    def test_speculate_with_input_len(self):
        """Testar speculate com input_len explícito."""
        # Criar logits para múltiplas posições [input_len * vocab_size]
        input_len = 3
        logits = _generate_random_logits(input_len * 151936)
        logits_list = logits

        tokens = self.decoder.speculate(logits_list, input_len=input_len)

        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        self.assertLessEqual(len(tokens), input_len)


class TestSpeculativeDecoderVerify(unittest.TestCase):
    """Testar método verify do SpeculativeDecoder."""

    def setUp(self):
        """Configurar decoder para testes."""
        from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
            SpeculativeDecoder,
        )

        self.decoder = SpeculativeDecoder(k=5, vocab_size=151936)

    def test_verify_returns_accepted_count(self):
        """Testar se verify retorna número de tokens aceitos."""
        # Criar draft tokens
        draft_tokens = [100, 200, 300, 400, 500]

        # Criar target logits [draft_count * vocab_size]
        target_logits = _generate_random_logits(5 * 151936)
        target_logits_list = target_logits

        accepted = self.decoder.verify(draft_tokens, target_logits_list)

        self.assertIsInstance(accepted, int)
        self.assertGreaterEqual(accepted, 0)
        self.assertLessEqual(accepted, len(draft_tokens))


class TestInferencerImport(unittest.TestCase):
    """Testar se Inferencer importa corretamente com SpeculativeDecoder."""

    def test_inferencer_imports_without_error(self):
        """Testar se Inferencer pode ser importado sem erros."""
        try:
            from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import Inferencer: {e}")

    def test_speculative_decoder_import_in_inferencer(self):
        """Testar se SpeculativeDecoder está importado no Inferencer."""
        import inspect
        from inference_pio.models.qwen3_vl_2b import inferencer as inf_module

        # Ler o código fonte do módulo
        source = inspect.getsource(inf_module)

        # Verificar se import do SpeculativeDecoder está presente
        self.assertIn("SpeculativeDecoder", source)
        self.assertIn(
            "from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import",
            source
        )

    def test_generate_speculative_method_exists(self):
        """Testar se método _generate_speculative existe no Inferencer."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        self.assertTrue(hasattr(Inferencer, '_generate_speculative'))
        self.assertTrue(callable(getattr(Inferencer, '_generate_speculative')))


class TestSpeculativeDecoderErrorHandling(unittest.TestCase):
    """Testar tratamento de erros do SpeculativeDecoder."""

    def test_speculative_decoder_error_exception(self):
        """Testar se SpeculativeDecoderError é uma exceção."""
        from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import (
            SpeculativeDecoderError,
        )

        self.assertTrue(issubclass(SpeculativeDecoderError, Exception))


def run_tests():
    """Executar todos os testes e retornar resultados."""
    # Configurar logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Criar test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar todos os testes
    suite.addTests(loader.loadTestsFromTestCase(TestSpeculativeDecoderCreation))
    suite.addTests(loader.loadTestsFromTestCase(TestSpeculativeDecoderSpeculate))
    suite.addTests(loader.loadTestsFromTestCase(TestSpeculativeDecoderVerify))
    suite.addTests(loader.loadTestsFromTestCase(TestInferencerImport))
    suite.addTests(loader.loadTestsFromTestCase(TestSpeculativeDecoderErrorHandling))

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result


if __name__ == "__main__":
    print("=" * 70)
    print("TESTES DE INTEGRAÇÃO SPECULATIVE DECODER")
    print("=" * 70)
    print()

    result = run_tests()

    print()
    print("=" * 70)
    print("RESUMO")
    print("=" * 70)
    print(f"Total de testes: {result.testsRun}")
    print(f"Sucessos: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    print()

    if result.failures:
        print("FALHAS:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback.split('AssertionError:')[0]}")
        print()

    if result.errors:
        print("ERROS:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.split('Error:')[0]}")
        print()

    # Exit code
    sys.exit(0 if result.wasSuccessful() else 1)
