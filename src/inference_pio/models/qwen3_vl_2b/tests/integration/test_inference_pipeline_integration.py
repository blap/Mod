#!/usr/bin/env python3
"""
Testes de Integração para Qwen3VLInferencePipeline.

Testa o comportamento atual da API deprecated Qwen3VLInferencePipeline antes da refatoração.
Estes testes capturam o comportamento exato para validação pós-refatoração.

API Testada:
    Qwen3VLInferencePipeline (src/inference_pio/models/qwen3_vl_2b/inference_pipeline.py)

Métodos Testados:
    - __init__: Inicialização em diferentes modos
    - __call__: Geração via chamada direta
    - generate: Geração via método explícito

Modos Testados:
    - standard: Modelo completo em memória
    - lazy: Lazy loading com mmap
    - batched: Continuous batching
    - adaptive: Auto GPU/CPU decision

Cobertura:
    - Inicialização em modo 'standard'
    - Inicialização em modo 'lazy'
    - Inicialização em modo 'batched'
    - Inicialização em modo 'adaptive'
    - Geração com __call__
    - Geração com método generate()
    - Batch de textos

Nota:
    Esta API está DEPRECATED e será removida na versão 2.0.
    Estes testes existem apenas para capturar comportamento legado.
    Novos testes devem usar Qwen3VLGenerator.

Uso:
    python -m unittest discover -s src/inference_pio/models/qwen3_vl_2b/tests/integration/ -v
    python -m unittest tests.integration.test_inference_pipeline_integration -v
"""

from inference_pio.models.qwen3_vl_2b.inference_pipeline import Qwen3VLInferencePipeline
import logging
import os
import sys
import unittest
import warnings
from unittest.mock import Mock, patch

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))


# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestQwen3VLInferencePipelineInitialization(unittest.TestCase):
    """
    Testes de inicialização do Qwen3VLInferencePipeline.

    Comportamento Capturado:
        - Aviso de deprecation é exibido
        - Tokenizer é carregado em todos modos
        - Modelo é carregado baseado no modo
        - Cada modo inicializa componentes diferentes
    """

    def setUp(self):
        """Configurar mocks antes de cada teste."""
        # Mock para tokenizer
        self.mock_tokenizer_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.Qwen3VLTokenizer"
        )
        self.mock_tokenizer = self.mock_tokenizer_patcher.start()
        self.mock_tokenizer_instance = Mock()
        self.mock_tokenizer.return_value = self.mock_tokenizer_instance

        # Mock para Qwen3VL2BModel
        self.mock_model_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.Qwen3VL2BModel"
        )
        self.mock_model = self.mock_model_patcher.start()
        self.mock_model_instance = Mock()
        self.mock_model.return_value = self.mock_model_instance

        # Mock para LazyQwen3VL2BModel
        self.mock_lazy_model_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.LazyQwen3VL2BModel"
        )
        self.mock_lazy_model = self.mock_lazy_model_patcher.start()
        self.mock_lazy_model_instance = Mock()
        self.mock_lazy_model.return_value = self.mock_lazy_model_instance

        # Mock para ContinuousBatchGenerator
        self.mock_batch_generator_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.ContinuousBatchGenerator"
        )
        self.mock_batch_generator = self.mock_batch_generator_patcher.start()
        self.mock_batch_generator_instance = Mock()
        self.mock_batch_generator.return_value = self.mock_batch_generator_instance

        # Mock para AdaptiveQwen3VL2BModel
        self.mock_adaptive_model_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.AdaptiveQwen3VL2BModel"
        )
        self.mock_adaptive_model = self.mock_adaptive_model_patcher.start()
        self.mock_adaptive_model_instance = Mock()
        self.mock_adaptive_model.return_value = self.mock_adaptive_model_instance

        # Mock para Qwen3VL2BConfig
        self.mock_config_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.Qwen3VL2BConfig"
        )
        self.mock_config = self.mock_config_patcher.start()
        self.mock_config_instance = Mock()
        self.mock_config.return_value = self.mock_config_instance

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_tokenizer_patcher.stop()
        self.mock_model_patcher.stop()
        self.mock_lazy_model_patcher.stop()
        self.mock_batch_generator_patcher.stop()
        self.mock_adaptive_model_patcher.stop()
        self.mock_config_patcher.stop()

    def test_initialization_shows_deprecation_warning(self):
        """
        Testar que inicialização exibe aviso de deprecation.

        Comportamento Esperado:
            - DeprecationWarning é exibido
            - Mensagem indica para usar Qwen3VLGenerator
        """
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # Criar pipeline (deve gerar warning)
            with patch.object(Qwen3VLInferencePipeline, "_init_standard"):
                _pipeline = Qwen3VLInferencePipeline(  # noqa: F841
                    model_path="/fake/path/model.safetensors",
                    vocab_path="/fake/path/vocab.json",
                    mode="standard",
                )

            # Verificar que warning foi exibido
            self.assertEqual(len(w), 1)
            self.assertTrue(issubclass(w[-1].category, DeprecationWarning))
            self.assertIn("Qwen3VLInferencePipeline is deprecated", str(w[-1].message))
            self.assertIn("Qwen3VLGenerator", str(w[-1].message))

    def test_initialization_standard_mode(self):
        """
        Testar inicialização em modo 'standard'.

        Comportamento Esperado:
            - Qwen3VL2BConfig é criado
            - Qwen3VL2BModel é instanciado
            - load_weights é chamado
            - Tokenizer é carregado
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            pipeline = Qwen3VLInferencePipeline(
                model_path="/fake/path/model.safetensors",
                vocab_path="/fake/path/vocab.json",
                mode="standard",
                device="cpu",
            )

            # Verificar que modo foi configurado
            self.assertEqual(pipeline.mode, "standard")
            self.assertEqual(pipeline.model_path, "/fake/path/model.safetensors")
            self.assertEqual(pipeline.vocab_path, "/fake/path/vocab.json")

            # Verificar que tokenizer foi carregado
            self.mock_tokenizer.assert_called_once_with("/fake/path/vocab.json")

            # Verificar que modelo standard foi inicializado
            self.mock_config.assert_called_once()
            self.mock_model.assert_called_once()
            self.mock_model_instance.load_weights.assert_called_once_with(
                "/fake/path/model.safetensors"
            )

    def test_initialization_lazy_mode(self):
        """
        Testar inicialização em modo 'lazy'.

        Comportamento Esperado:
            - LazyQwen3VL2BModel é instanciado
            - Modelo usa lazy loading com mmap
            - Tokenizer é carregado
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            pipeline = Qwen3VLInferencePipeline(
                model_path="/fake/path/model.safetensors",
                vocab_path="/fake/path/vocab.json",
                mode="lazy",
                device="cpu",
            )

            # Verificar que modo foi configurado
            self.assertEqual(pipeline.mode, "lazy")

            # Verificar que tokenizer foi carregado
            self.mock_tokenizer.assert_called_once_with("/fake/path/vocab.json")

            # Verificar que lazy model foi inicializado
            self.mock_lazy_model.assert_called_once()
            call_args = self.mock_lazy_model.call_args
            self.assertEqual(call_args[1]["model_path"], "/fake/path/model.safetensors")
            self.assertEqual(call_args[1]["device"], "cpu")

    def test_initialization_batched_mode(self):
        """
        Testar inicialização em modo 'batched'.

        Comportamento Esperado:
            - Qwen3VL2BModel é criado primeiro
            - ContinuousBatchGenerator é criado com modelo base
            - max_batch_size é configurado
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            pipeline = Qwen3VLInferencePipeline(
                model_path="/fake/path/model.safetensors",
                vocab_path="/fake/path/vocab.json",
                mode="batched",
                device="cpu",
                max_batch_size=32,
            )

            # Verificar que modo foi configurado
            self.assertEqual(pipeline.mode, "batched")

            # Verificar que tokenizer foi carregado
            self.mock_tokenizer.assert_called_once_with("/fake/path/vocab.json")

            # Verificar que modelo base foi criado
            self.mock_config.assert_called_once()
            self.mock_model.assert_called_once()
            self.mock_model_instance.load_weights.assert_called_once_with(
                "/fake/path/model.safetensors"
            )

            # Verificar que batch generator foi criado
            self.mock_batch_generator.assert_called_once()
            call_args = self.mock_batch_generator.call_args
            self.assertEqual(call_args[0][0], self.mock_model_instance)
            self.assertEqual(call_args[1]["max_batch_size"], 32)

    def test_initialization_adaptive_mode(self):
        """
        Testar inicialização em modo 'adaptive'.

        Comportamento Esperado:
            - AdaptiveQwen3VL2BModel é instanciado
            - Auto GPU/CPU decision é habilitado
            - skip_weight_init pode ser configurado
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            pipeline = Qwen3VLInferencePipeline(
                model_path="/fake/path/model.safetensors",
                vocab_path="/fake/path/vocab.json",
                mode="adaptive",
                skip_weight_init=True,
            )

            # Verificar que modo foi configurado
            self.assertEqual(pipeline.mode, "adaptive")

            # Verificar que tokenizer foi carregado
            self.mock_tokenizer.assert_called_once_with("/fake/path/vocab.json")

            # Verificar que adaptive model foi inicializado
            self.mock_adaptive_model.assert_called_once()
            call_args = self.mock_adaptive_model.call_args
            self.assertEqual(call_args[1]["model_path"], "/fake/path/model.safetensors")
            self.assertEqual(call_args[1]["skip_weight_init"], True)

    def test_initialization_invalid_mode(self):
        """
        Testar inicialização com modo inválido.

        Comportamento Esperado:
            - ValueError é levantado
            - Mensagem indica modos válidos
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            with self.assertRaises(ValueError) as context:
                Qwen3VLInferencePipeline(
                    model_path="/fake/path/model.safetensors",
                    vocab_path="/fake/path/vocab.json",
                    mode="invalid_mode",
                )

            self.assertIn("Unknown mode", str(context.exception))
            self.assertIn("invalid_mode", str(context.exception))

    def test_initialization_stores_parameters(self):
        """
        Testar que parâmetros são armazenados corretamente.

        Comportamento Esperado:
            - model_path é armazenado
            - vocab_path é armazenado
            - mode é armazenado
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            pipeline = Qwen3VLInferencePipeline(
                model_path="/custom/path/model.safetensors",
                vocab_path="/custom/path/vocab.json",
                mode="standard",
            )

            self.assertEqual(pipeline.model_path, "/custom/path/model.safetensors")
            self.assertEqual(pipeline.vocab_path, "/custom/path/vocab.json")
            self.assertEqual(pipeline.mode, "standard")


class TestQwen3VLInferencePipelineCall(unittest.TestCase):
    """
    Testes para método __call__ do Qwen3VLInferencePipeline.

    Comportamento Capturado:
        - __call__ detecta se entrada é string ou lista
        - Chama _generate_single para string
        - Chama _generate_batch para lista
        - Retorna texto gerado ou lista de textos
    """

    def setUp(self):
        """Configurar mocks para testes de __call__."""
        # Mock para tokenizer
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode.return_value = [101, 102, 103]
        self.mock_tokenizer.decode.return_value = "Generated text"

        # Mock para modelo
        self.mock_model = Mock()
        self.mock_model.generate.return_value = [104, 105, 106]

        # Criar pipeline mockado
        self.pipeline = object.__new__(Qwen3VLInferencePipeline)
        self.pipeline.mode = "standard"
        self.pipeline.tokenizer = self.mock_tokenizer
        self.pipeline.model = self.mock_model
        self.pipeline.model_path = "/fake/path/model.safetensors"
        self.pipeline.vocab_path = "/fake/path/vocab.json"

    def test_call_with_string(self):
        """
        Testar __call__ com string única.

        Comportamento Esperado:
            - _generate_single é chamado
            - Retorna string
        """
        with patch.object(
            self.pipeline, "_generate_single", return_value="Generated text"
        ) as mock_gen:
            result = self.pipeline("Hello world", max_new_tokens=50)

            mock_gen.assert_called_once()
            self.assertIsInstance(result, str)
            self.assertEqual(result, "Generated text")

    def test_call_with_list(self):
        """
        Testar __call__ com lista de strings.

        Comportamento Esperado:
            - _generate_batch é chamado
            - Retorna lista de strings
        """
        with patch.object(
            self.pipeline, "_generate_batch", return_value=["Text 1", "Text 2"]
        ) as mock_gen:
            result = self.pipeline(["Hello 1", "Hello 2"], max_new_tokens=50)

            mock_gen.assert_called_once()
            self.assertIsInstance(result, list)
            self.assertEqual(len(result), 2)
            self.assertTrue(all(isinstance(r, str) for r in result))

    def test_call_with_default_parameters(self):
        """
        Testar __call__ com parâmetros padrão.

        Comportamento Esperado:
            - max_new_tokens=100 por padrão
            - temperature=0.7 por padrão
            - top_p=0.9 por padrão
            - top_k=40 por padrão
        """
        with patch.object(self.pipeline, "_generate_single", return_value="Text") as mock_gen:
            self.pipeline("Hello")

            # Verificar que parâmetros padrão foram usados
            call_kwargs = mock_gen.call_args[1]
            self.assertEqual(call_kwargs.get("max_new_tokens", 100), 100)
            self.assertEqual(call_kwargs.get("temperature", 0.7), 0.7)
            self.assertEqual(call_kwargs.get("top_p", 0.9), 0.9)
            self.assertEqual(call_kwargs.get("top_k", 40), 40)

    def test_call_with_custom_parameters(self):
        """
        Testar __call__ com parâmetros customizados.

        Comportamento Esperado:
            - Parâmetros customizados são passados adiante
        """
        with patch.object(self.pipeline, "_generate_single", return_value="Text") as mock_gen:
            _result = self.pipeline(  # noqa: F841
                "Hello", max_new_tokens=200, temperature=0.9, top_p=0.95, top_k=50
            )

            # Verificar que parâmetros customizados foram usados
            call_kwargs = mock_gen.call_args[1]
            self.assertEqual(call_kwargs["max_new_tokens"], 200)
            self.assertEqual(call_kwargs["temperature"], 0.9)
            self.assertEqual(call_kwargs["top_p"], 0.95)
            self.assertEqual(call_kwargs["top_k"], 50)


class TestQwen3VLInferencePipelineGenerateSingle(unittest.TestCase):
    """
    Testes para método _generate_single do Qwen3VLInferencePipeline.

    Comportamento Capturado:
        - Tokeniza input
        - Gera tokens via modelo
        - Decodifica output
        - Suporta diferentes modos (standard, lazy, batched, adaptive)
    """

    def setUp(self):
        """Configurar mocks para testes de generate_single."""
        # Mock para tokenizer
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode.return_value = [101, 102, 103]
        self.mock_tokenizer.decode.return_value = "Generated text"

        # Mock para modelo standard
        self.mock_model = Mock()
        self.mock_model.generate.return_value = Mock(data=[104, 105, 106])

        # Mock para lazy model
        self.mock_lazy_model = Mock()
        self.mock_lazy_model.generate.return_value = "Lazy generated text"

        # Mock para adaptive tensor
        self.mock_adaptive_tensor = Mock()
        self.mock_adaptive_tensor.data = [104, 105, 106]

    def test_generate_single_standard_mode(self):
        """
        Testar _generate_single em modo 'standard'.

        Comportamento Esperado:
            - Tokeniza input
            - Cria Tensor
            - Chama model.generate
            - Decodifica output
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "standard"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = self.mock_model

        with patch("inference_pio.core.engine.backend.Tensor") as mock_tensor:
            mock_tensor_instance = Mock()
            mock_tensor.return_value = mock_tensor_instance

            result = pipeline._generate_single(
                "Hello", max_new_tokens=50, temperature=0.7, top_p=0.9, top_k=40
            )

            # Verificar que tokenizer.encode foi chamado
            self.mock_tokenizer.encode.assert_called_once()

            # Verificar que Tensor foi criado
            mock_tensor.assert_called()

            # Verificar que model.generate foi chamado
            self.mock_model.generate.assert_called_once()

            # Verificar que tokenizer.decode foi chamado
            self.mock_tokenizer.decode.assert_called_once()

            self.assertIsInstance(result, str)

    def test_generate_single_lazy_mode(self):
        """
        Testar _generate_single em modo 'lazy'.

        Comportamento Esperado:
            - Lazy model aceita texto diretamente
            - Retorna texto gerado diretamente
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "lazy"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = self.mock_lazy_model

        result = pipeline._generate_single(
            "Hello", max_new_tokens=50, temperature=0.7, top_p=0.9, top_k=40
        )

        # Verificar que lazy model.generate foi chamado com texto
        self.mock_lazy_model.generate.assert_called_once()
        call_args = self.mock_lazy_model.generate.call_args
        self.assertEqual(call_args[0][0], "Hello")

        self.assertIsInstance(result, str)

    def test_generate_single_adaptive_mode(self):
        """
        Testar _generate_single em modo 'adaptive'.

        Comportamento Esperado:
            - Cria AdaptiveTensor
            - Chama model.generate com AdaptiveTensor
            - Extrai dados do output tensor
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "adaptive"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = Mock()
        pipeline.model.generate.return_value = self.mock_adaptive_tensor

        with patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.AdaptiveTensor"
        ) as mock_adaptive:
            mock_adaptive.return_value = self.mock_adaptive_tensor

            result = pipeline._generate_single(
                "Hello", max_new_tokens=50, temperature=0.7, top_p=0.9, top_k=40
            )

            # Verificar que AdaptiveTensor foi criado
            mock_adaptive.assert_called_once()

            # Verificar que model.generate foi chamado
            pipeline.model.generate.assert_called_once()

            self.assertIsInstance(result, str)

    def test_generate_single_batched_mode(self):
        """
        Testar _generate_single em modo 'batched'.

        Comportamento Esperado:
            - Usa continuous batching
            - add_request é chamado
            - generate_all é chamado
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "batched"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = Mock()
        pipeline.model.add_request = Mock()
        pipeline.model.generate_all.return_value = {"single": [104, 105, 106]}

        result = pipeline._generate_single(
            "Hello", max_new_tokens=50, temperature=0.7, top_p=0.9, top_k=40
        )

        # Verificar que add_request foi chamado
        pipeline.model.add_request.assert_called_once()

        # Verificar que generate_all foi chamado
        pipeline.model.generate_all.assert_called_once()

        self.assertIsInstance(result, str)

    def test_generate_single_invalid_mode(self):
        """
        Testar _generate_single com modo inválido.

        Comportamento Esperado:
            - ValueError é levantado
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "invalid_mode"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = self.mock_model

        with self.assertRaises(ValueError) as context:
            pipeline._generate_single("Hello", max_new_tokens=50)

        self.assertIn("Unknown mode", str(context.exception))


class TestQwen3VLInferencePipelineGenerateBatch(unittest.TestCase):
    """
    Testes para método _generate_batch do Qwen3VLInferencePipeline.

    Comportamento Capturado:
        - Processa lista de textos
        - Modo 'batched' usa continuous batching
        - Outros modos processam sequencialmente
        - Retorna lista de textos gerados
    """

    def setUp(self):
        """Configurar mocks para testes de generate_batch."""
        # Mock para tokenizer
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode.return_value = [101, 102, 103]
        self.mock_tokenizer.decode.return_value = "Generated text"

    def test_generate_batch_batched_mode(self):
        """
        Testar _generate_batch em modo 'batched'.

        Comportamento Esperado:
            - add_request é chamado para cada texto
            - generate_all é chamado uma vez
            - Resultados são decodificados
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "batched"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = Mock()
        pipeline.model.add_request = Mock()
        pipeline.model.generate_all.return_value = {
            "req0": [104, 105],
            "req1": [106, 107],
            "req2": [108, 109],
        }

        texts = ["Hello 1", "Hello 2", "Hello 3"]
        result = pipeline._generate_batch(
            texts, max_new_tokens=50, temperature=0.7, top_p=0.9, top_k=40
        )

        # Verificar que add_request foi chamado para cada texto
        self.assertEqual(pipeline.model.add_request.call_count, len(texts))

        # Verificar que generate_all foi chamado
        pipeline.model.generate_all.assert_called_once()

        # Verificar que resultados foram decodificados
        self.assertEqual(self.mock_tokenizer.decode.call_count, len(texts))

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), len(texts))

    def test_generate_batch_sequential_mode(self):
        """
        Testar _generate_batch em modo não-batched (sequencial).

        Comportamento Esperado:
            - __call__ é chamado para cada texto
            - Processamento é sequencial
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "standard"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = self.mock_tokenizer  # Mock genérico

        with patch.object(pipeline, "__call__", return_value="Text") as mock_call:
            texts = ["Hello 1", "Hello 2", "Hello 3"]
            result = pipeline._generate_batch(
                texts, max_new_tokens=50, temperature=0.7, top_p=0.9, top_k=40
            )

            # Verificar que __call__ foi chamado para cada texto
            self.assertEqual(mock_call.call_count, len(texts))

            self.assertIsInstance(result, list)
            self.assertEqual(len(result), len(texts))

    def test_generate_batch_empty_list(self):
        """
        Testar _generate_batch com lista vazia.

        Comportamento Esperado:
            - Retorna lista vazia
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "standard"
        pipeline.tokenizer = self.mock_tokenizer
        pipeline.model = self.mock_tokenizer

        result = pipeline._generate_batch([], max_new_tokens=50)

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)


class TestQwen3VLInferencePipelineGenerateMethod(unittest.TestCase):
    """
    Testes para método generate do Qwen3VLInferencePipeline.

    Comportamento Capturado:
        - generate é alias para __call__
        - Mesma assinatura e comportamento
    """

    def setUp(self):
        """Configurar mocks para testes de generate."""
        # Mock para tokenizer
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.encode.return_value = [101, 102, 103]
        self.mock_tokenizer.decode.return_value = "Generated text"

        # Criar pipeline mockado
        self.pipeline = object.__new__(Qwen3VLInferencePipeline)
        self.pipeline.mode = "standard"
        self.pipeline.tokenizer = self.mock_tokenizer
        self.pipeline.model = Mock()
        self.pipeline.model.generate.return_value = Mock(data=[104, 105, 106])
        self.pipeline.model_path = "/fake/path/model.safetensors"
        self.pipeline.vocab_path = "/fake/path/vocab.json"

    def test_generate_is_alias_for_call(self):
        """
        Testar que generate é alias para __call__.

        Comportamento Esperado:
            - generate chama __call__ internamente
            - Mesmos parâmetros e retorno
        """
        with patch.object(self.pipeline, "__call__", return_value="Generated text") as mock_call:
            result = self.pipeline.generate("Hello", max_new_tokens=50)

            mock_call.assert_called_once_with("Hello", max_new_tokens=50)
            self.assertEqual(result, "Generated text")

    def test_generate_with_parameters(self):
        """
        Testar generate com parâmetros.

        Comportamento Esperado:
            - Parâmetros são passados para __call__
        """
        with patch.object(self.pipeline, "__call__", return_value="Text") as mock_call:
            _result = self.pipeline.generate(  # noqa: F841
                "Hello", max_new_tokens=100, temperature=0.8, top_p=0.95
            )

            mock_call.assert_called_once_with(
                "Hello", max_new_tokens=100, temperature=0.8, top_p=0.95
            )


class TestQwen3VLInferencePipelineRepr(unittest.TestCase):
    """
    Testes para método __repr__ do Qwen3VLInferencePipeline.

    Comportamento Capturado:
        - __repr__ retorna string formatada
        - Inclui mode, model_path, vocab_path
    """

    def test_repr_format(self):
        """
        Testar formato de __repr__.

        Comportamento Esperado:
            - String formatada com mode, model_path, vocab_path
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "standard"
        pipeline.model_path = "/fake/path/model.safetensors"
        pipeline.vocab_path = "/fake/path/vocab.json"

        repr_str = pipeline.__repr__()

        self.assertIsInstance(repr_str, str)
        self.assertIn("mode='standard'", repr_str)
        self.assertIn("model_path='/fake/path/model.safetensors'", repr_str)
        self.assertIn("vocab_path='/fake/path/vocab.json'", repr_str)

    def test_repr_multiline(self):
        """
        Testar que __repr__ é multilinha.

        Comportamento Esperado:
            - String contém quebras de linha
        """
        pipeline = object.__new__(Qwen3VLInferencePipeline)
        pipeline.mode = "lazy"
        pipeline.model_path = "/path/model.safetensors"
        pipeline.vocab_path = "/path/vocab.json"

        repr_str = pipeline.__repr__()

        self.assertIn("\n", repr_str)
        lines = repr_str.split("\n")
        self.assertGreater(len(lines), 1)


class TestQwen3VLInferencePipelineModes(unittest.TestCase):
    """
    Testes comparativos entre diferentes modos do Qwen3VLInferencePipeline.

    Comportamento Capturado:
        - Cada modo inicializa componentes diferentes
        - Cada modo tem comportamento de geração diferente
        - Modos são intercambiáveis na API
    """

    def setUp(self):
        """Configurar mocks para testes de modos."""
        # Mock para tokenizer
        self.mock_tokenizer_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.Qwen3VLTokenizer"
        )
        self.mock_tokenizer = self.mock_tokenizer_patcher.start()
        self.mock_tokenizer_instance = Mock()
        self.mock_tokenizer.return_value = self.mock_tokenizer_instance

        # Mock para modelos
        self.mock_model_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.Qwen3VL2BModel"
        )
        self.mock_model = self.mock_model_patcher.start()
        self.mock_model.return_value = Mock()

        self.mock_lazy_model_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.LazyQwen3VL2BModel"
        )
        self.mock_lazy_model = self.mock_lazy_model_patcher.start()
        self.mock_lazy_model.return_value = Mock()

        self.mock_batch_generator_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.ContinuousBatchGenerator"
        )
        self.mock_batch_generator = self.mock_batch_generator_patcher.start()
        self.mock_batch_generator.return_value = Mock()

        self.mock_adaptive_model_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.AdaptiveQwen3VL2BModel"
        )
        self.mock_adaptive_model = self.mock_adaptive_model_patcher.start()
        self.mock_adaptive_model.return_value = Mock()

        self.mock_config_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.inference_pipeline.Qwen3VL2BConfig"
        )
        self.mock_config = self.mock_config_patcher.start()
        self.mock_config.return_value = Mock()

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_tokenizer_patcher.stop()
        self.mock_model_patcher.stop()
        self.mock_lazy_model_patcher.stop()
        self.mock_batch_generator_patcher.stop()
        self.mock_adaptive_model_patcher.stop()
        self.mock_config_patcher.stop()

    def test_all_modes_accept_same_api(self):
        """
        Testar que todos modos aceitam mesma API.

        Comportamento Esperado:
            - Todos modos aceitam model_path, vocab_path
            - Todos modos têm método __call__
            - Todos modos têm método generate
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            modes = ["standard", "lazy", "batched", "adaptive"]

            for mode in modes:
                pipeline = Qwen3VLInferencePipeline(
                    model_path="/fake/path/model.safetensors",
                    vocab_path="/fake/path/vocab.json",
                    mode=mode,
                )

                # Verificar que pipeline tem métodos esperados
                self.assertTrue(hasattr(pipeline, "__call__"))
                self.assertTrue(hasattr(pipeline, "generate"))
                self.assertTrue(hasattr(pipeline, "model_path"))
                self.assertTrue(hasattr(pipeline, "vocab_path"))
                self.assertEqual(pipeline.mode, mode)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Executar testes
    unittest.main(verbosity=2)
