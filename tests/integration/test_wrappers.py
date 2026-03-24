#!/usr/bin/env python3
"""
Testes de compatibilidade para os wrappers Qwen3VLGenerator e Qwen3VLInferencePipeline.

Estes testes validam que:
1. Os wrappers emitem warnings de depreciação corretamente
2. Os wrappers delegam corretamente para Inferencer
3. Código existente continua funcionando sem breaking changes
4. A API é compatível com a implementação antiga

Usage:
    python -m unittest tests.integration.test_wrappers -v
"""

import unittest
import sys
import os
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

# Adicionar build ao path para imports (versão compilada)
BUILD_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'build', 'lib.win-amd64-cpython-312')
sys.path.insert(0, BUILD_DIR)


def create_mock_inferencer_instance():
    """
    Criar mock mínimo do Inferencer para testes.
    
    Returns:
        MagicMock: Mock configurado para simular Inferencer básico
    """
    mock_inferencer = MagicMock()
    
    # Configurar atributos básicos
    mock_inferencer.model_path = "mock/model/path"
    mock_inferencer.device = 'cpu'
    mock_inferencer.max_new_tokens = 20
    mock_inferencer.mode = 'standard'
    mock_inferencer.vocab_path = "vocab.json"
    mock_inferencer.max_batch_size = 16
    
    # Configurar métodos de geração
    mock_inferencer.generate.return_value = "test output"
    mock_inferencer.generate_batch.return_value = ["test output 1", "test output 2", "test output 3"]
    
    # Configurar métodos de encode/decode
    mock_inferencer.encode.return_value = [151643, 12345, 67890]  # [BOS, token1, token2]
    mock_inferencer.decode.return_value = "decoded text"
    
    return mock_inferencer


class TestQwen3VLGeneratorWrapper(unittest.TestCase):
    """Testes para o wrapper Qwen3VLGenerator."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar mock do inferencer para todos os testes
        self.mock_inferencer = create_mock_inferencer_instance()

    def test_deprecation_warning_on_init(self):
        """Testar que warning de depreciação é emitido na inicialização."""
        # Importar com mock do Inferencer
        with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
            from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

            # Capturar warnings
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")

                # Criar generator com mock do Inferencer
                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=10
                )

                # Verificar que warning foi emitido
                self.assertEqual(len(w), 1)
                self.assertTrue(issubclass(w[0].category, DeprecationWarning))
                self.assertIn("deprecated", str(w[0].message).lower())
                self.assertIn("Inferencer", str(w[0].message))

    def test_wrapper_delegates_to_inferencer(self):
        """Testar que wrapper delega corretamente para Inferencer."""
        # Suprimir warning para este teste
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=10
                )

            # Verificar que _inferencer existe
            self.assertTrue(hasattr(generator, '_inferencer'))

            # Verificar que _inferencer é o mock
            self.assertEqual(generator._inferencer, self.mock_inferencer)

    def test_generate_method(self):
        """Testar método generate."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=20
                )

            # Testar geração básica
            output = generator.generate("Hello, world!", max_new_tokens=10)

            # Verificar resultado
            self.assertIsInstance(output, str)
            self.assertTrue(len(output) > 0)
            self.assertEqual(output, "test output")

    def test_generate_batch_method(self):
        """Testar método generate_batch."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=20
                )

            # Testar geração em batch
            texts = [
                "Hello, world!",
                "How are you?",
                "What is AI?"
            ]

            outputs = generator.generate_batch(texts, max_new_tokens=10)

            # Verificar resultados
            self.assertIsInstance(outputs, list)
            self.assertEqual(len(outputs), len(texts))

            for output in outputs:
                self.assertIsInstance(output, str)
                self.assertTrue(len(output) > 0)

    def test_encode_method(self):
        """Testar método encode."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu'
                )

            # Testar encode
            text = "Hello, world!"
            tokens = generator.encode(text, add_bos=True, add_eos=False)

            # Verificar resultado
            self.assertIsInstance(tokens, list)
            self.assertTrue(len(tokens) > 0)
            self.assertEqual(tokens[0], 151643)  # BOS token

    def test_decode_method(self):
        """Testar método decode."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu'
                )

            # Testar encode + decode (round-trip)
            text = "Hello, world!"
            tokens = generator.encode(text, add_bos=False, add_eos=False)
            decoded = generator.decode(tokens)

            # Verificar resultado
            self.assertIsInstance(decoded, str)
            self.assertTrue(len(decoded) > 0)

    def test_getattr_delegation(self):
        """Testar que __getattr__ delega corretamente para _inferencer."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=20
                )

            # Testar acesso a atributos do Inferencer
            self.assertEqual(generator.model_path, "mock/model/path")
            self.assertEqual(generator.max_new_tokens, 20)
            self.assertIn(generator.device, ['cpu', 'cuda'])

    def test_repr_method(self):
        """Testar método __repr__."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=20
                )

            # Testar repr
            repr_str = repr(generator)

            # Verificar que contém informações esperadas
            self.assertIn("Qwen3VLGenerator", repr_str)
            self.assertIn("model_path", repr_str)
            self.assertIn("device", repr_str)
            self.assertIn("DEPRECATED", repr_str)


class TestQwen3VLInferencePipelineWrapper(unittest.TestCase):
    """Testes para o wrapper Qwen3VLInferencePipeline."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar mock do inferencer para todos os testes
        self.mock_inferencer = create_mock_inferencer_instance()

    def test_deprecation_warning_on_init(self):
        """Testar que warning de depreciação é emitido na inicialização."""
        # Importar com mock do Inferencer
        with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
            from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

            # Capturar warnings
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")

                # Criar pipeline com mock do Inferencer
                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",  # Ignorado, mas mantido para compatibilidade
                    mode='standard',
                    device='cpu',
                    max_batch_size=16
                )

                # Verificar que warning foi emitido
                self.assertEqual(len(w), 1)
                self.assertTrue(issubclass(w[0].category, DeprecationWarning))
                self.assertIn("deprecated", str(w[0].message).lower())
                self.assertIn("Inferencer", str(w[0].message))

    def test_wrapper_delegates_to_inferencer(self):
        """Testar que wrapper delega corretamente para Inferencer."""
        # Suprimir warning para este teste
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Verificar que _inferencer existe
            self.assertTrue(hasattr(pipeline, '_inferencer'))

            # Verificar que _inferencer é o mock
            self.assertEqual(pipeline._inferencer, self.mock_inferencer)

    def test_call_method_single(self):
        """Testar método __call__ para texto único."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar geração de texto único
            output = pipeline("Hello, world!", max_new_tokens=10)

            # Verificar resultado
            self.assertIsInstance(output, str)
            self.assertTrue(len(output) > 0)

    def test_call_method_batch(self):
        """Testar método __call__ para batch de textos."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar geração em batch
            texts = [
                "Hello, world!",
                "How are you?",
                "What is AI?"
            ]

            outputs = pipeline(texts, max_new_tokens=10)

            # Verificar resultados
            self.assertIsInstance(outputs, list)
            self.assertEqual(len(outputs), len(texts))

            for output in outputs:
                self.assertIsInstance(output, str)
                self.assertTrue(len(output) > 0)

    def test_generate_method(self):
        """Testar método generate."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar geração básica
            output = pipeline.generate("Hello, world!", max_new_tokens=10)

            # Verificar resultado
            self.assertIsInstance(output, str)
            self.assertTrue(len(output) > 0)

    def test_generate_batch_method(self):
        """Testar método generate_batch."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar geração em batch
            texts = [
                "Hello, world!",
                "How are you?",
                "What is AI?"
            ]

            outputs = pipeline.generate_batch(texts, max_new_tokens=10)

            # Verificar resultados
            self.assertIsInstance(outputs, list)
            self.assertEqual(len(outputs), len(texts))

            for output in outputs:
                self.assertIsInstance(output, str)
                self.assertTrue(len(output) > 0)

    def test_encode_method(self):
        """Testar método encode."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar encode
            text = "Hello, world!"
            tokens = pipeline.encode(text, add_bos=True, add_eos=False)

            # Verificar resultado
            self.assertIsInstance(tokens, list)
            self.assertTrue(len(tokens) > 0)
            self.assertEqual(tokens[0], 151643)  # BOS token

    def test_decode_method(self):
        """Testar método decode."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar encode + decode (round-trip)
            text = "Hello, world!"
            tokens = pipeline.encode(text, add_bos=False, add_eos=False)
            decoded = pipeline.decode(tokens)

            # Verificar resultado
            self.assertIsInstance(decoded, str)
            self.assertTrue(len(decoded) > 0)

    def test_getattr_delegation(self):
        """Testar que __getattr__ delega corretamente para _inferencer."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar acesso a atributos do Inferencer
            self.assertEqual(pipeline.model_path, "mock/model/path")
            self.assertIn(pipeline.device, ['cpu', 'cuda'])

            # Testar acesso a atributos de compatibilidade
            self.assertEqual(pipeline.mode, 'standard')
            self.assertEqual(pipeline.vocab_path, "vocab.json")
            self.assertEqual(pipeline.max_batch_size, 16)

    def test_repr_method(self):
        """Testar método __repr__."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar repr
            repr_str = repr(pipeline)

            # Verificar que contém informações esperadas
            self.assertIn("Qwen3VLInferencePipeline", repr_str)
            self.assertIn("mode", repr_str)
            self.assertIn("model_path", repr_str)
            self.assertIn("DEPRECATED", repr_str)


class TestBackwardCompatibility(unittest.TestCase):
    """Testes para compatibilidade com código existente."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar mock do inferencer para todos os testes
        self.mock_inferencer = create_mock_inferencer_instance()

    def test_old_import_path_still_works(self):
        """Testar que caminho de importação antigo ainda funciona."""
        # Importar diretamente dos módulos (caminho antigo)
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator
        from inference_pio.models.qwen3_vl_2b.inference_pipeline import Qwen3VLInferencePipeline

        # Verificar que classes foram importadas
        self.assertIsNotNone(Qwen3VLGenerator)
        self.assertIsNotNone(Qwen3VLInferencePipeline)

    def test_old_api_signature_compatible(self):
        """Testar que assinatura da API antiga é compatível."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            # Testar Qwen3VLGenerator com assinatura antiga
            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=20
                )

            # Verificar que métodos existem
            self.assertTrue(hasattr(generator, 'generate'))
            self.assertTrue(hasattr(generator, 'generate_batch'))
            self.assertTrue(hasattr(generator, 'encode'))
            self.assertTrue(hasattr(generator, 'decode'))

            # Testar Qwen3VLInferencePipeline com assinatura antiga
            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu',
                    max_batch_size=16
                )

            # Verificar que métodos existem
            self.assertTrue(hasattr(pipeline, '__call__'))
            self.assertTrue(hasattr(pipeline, 'generate'))
            self.assertTrue(hasattr(pipeline, 'generate_batch'))
            self.assertTrue(hasattr(pipeline, 'encode'))
            self.assertTrue(hasattr(pipeline, 'decode'))

    def test_wrapper_preserves_functionality(self):
        """Testar que wrapper preserva funcionalidade original."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            # Criar instâncias com mock
            with patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

                generator = Qwen3VLGenerator(
                    model_path="mock/model/path",
                    device='cpu',
                    max_new_tokens=20
                )

            with patch('inference_pio.models.qwen3_vl_2b.inference_pipeline.Inferencer', return_value=self.mock_inferencer):
                from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

                pipeline = Qwen3VLInferencePipeline(
                    model_path="mock/model/path",
                    vocab_path="vocab.json",
                    mode='standard',
                    device='cpu'
                )

            # Testar que todos produzem resultados similares
            prompt = "Hello, world!"

            gen_output = generator.generate(prompt, max_new_tokens=10)
            pipe_output = pipeline.generate(prompt, max_new_tokens=10)
            inf_output = self.mock_inferencer.generate(prompt, max_new_tokens=10)

            # Verificar que todos são strings válidas
            self.assertIsInstance(gen_output, str)
            self.assertIsInstance(pipe_output, str)
            self.assertIsInstance(inf_output, str)

            # Verificar que todos têm comprimento similar
            self.assertTrue(len(gen_output) > 0)
            self.assertTrue(len(pipe_output) > 0)
            self.assertTrue(len(inf_output) > 0)


if __name__ == '__main__':
    unittest.main()
