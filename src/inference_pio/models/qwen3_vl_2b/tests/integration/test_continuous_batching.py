#!/usr/bin/env python3
"""
Testes de Integração para ContinuousBatchGenerator.

Testa o comportamento atual do ContinuousBatchGenerator antes da refatoração.
Estes testes capturam o comportamento exato para validação pós-refatoração.

API Testada:
    ContinuousBatchGenerator (src/inference_pio/models/qwen3_vl_2b/generator.py)

Métodos Testados:
    - __init__: Inicialização com configurações
    - add_request: Adicionar requests múltiplos
    - generate_step: Produzir tokens por passo
    - generate_all: Completar todos requests
    - get_stats: Obter estatísticas
    - clear: Limpar recursos

Integrações Testadas:
    - KV Cache Manager integration
    - Token Cache integration
    - Speculative decoding (se disponível)

Cobertura:
    - Adicionar requests múltiplos
    - generate_step() produz tokens
    - generate_all() completa todos requests
    - KV Cache Manager integration
    - Token Cache integration
    - Speculative decoding (se disponível)

Nota:
    Este módulo é usado internamente pelo Qwen3VLGenerator.
    Estes testes existem para validar comportamento interno.

Uso:
    python -m unittest discover -s src/inference_pio/models/qwen3_vl_2b/tests/integration/ -v
    python -m unittest tests.integration.test_continuous_batching -v
"""

from inference_pio.models.qwen3_vl_2b.generator import (
    BatchedGenerationRequest,
    ContinuousBatchGenerator,
    GenerationRequest,
    GenerationResult,
    TokenCacheManager,
)
import logging
import os
import sys
import unittest
from unittest.mock import Mock, patch

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))


# Importar Tensor do backend
try:
    from inference_pio.core.engine.backend import Tensor

    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False
    Tensor = None

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestGenerationRequest(unittest.TestCase):
    """
    Testes para dataclass GenerationRequest.

    Comportamento Capturado:
        - Campos obrigatórios: request_id, input_ids
        - Campos opcionais com defaults
        - Suporte a KV cache, token cache, speculative decoding
    """

    def test_creation_minimal(self):
        """
        Testar criação com campos mínimos.

        Comportamento Esperado:
            - request_id e input_ids são obrigatórios
            - Outros campos têm defaults
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])

        request = GenerationRequest(request_id="test_req_1", input_ids=input_ids)

        self.assertEqual(request.request_id, "test_req_1")
        self.assertEqual(request.input_ids, input_ids)
        self.assertEqual(request.output_ids, [])
        self.assertIsNone(request.kv_cache)
        self.assertIsNone(request.token_cache_hash)
        self.assertFalse(request.is_done)
        self.assertEqual(request.max_new_tokens, 100)
        self.assertEqual(request.temperature, 1.0)
        self.assertEqual(request.top_k, 50)
        self.assertEqual(request.top_p, 0.9)

    def test_creation_full(self):
        """
        Testar criação com todos campos.

        Comportamento Esperado:
            - Todos campos são configuráveis
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])

        kv_cache_mock = Mock()
        pixel_values = Tensor([1, 3, 224, 224])
        pixel_values.load([0.5] * (3 * 224 * 224))

        request = GenerationRequest(
            request_id="test_req_2",
            input_ids=input_ids,
            output_ids=[104, 105],
            kv_cache=kv_cache_mock,
            token_cache_hash=12345,
            is_done=False,
            max_new_tokens=200,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            pixels_processed=False,
            pixel_values=pixel_values,
            image_grid_thw=(1, 256, 256),
            video_grid_thw=None,
            use_speculative=True,
            num_draft_tokens=4,
            draft_tokens=[106, 107, 108, 109],
        )

        self.assertEqual(request.request_id, "test_req_2")
        self.assertEqual(request.output_ids, [104, 105])
        self.assertEqual(request.kv_cache, kv_cache_mock)
        self.assertEqual(request.token_cache_hash, 12345)
        self.assertFalse(request.is_done)
        self.assertEqual(request.max_new_tokens, 200)
        self.assertEqual(request.temperature, 0.8)
        self.assertEqual(request.top_k, 40)
        self.assertEqual(request.top_p, 0.95)
        self.assertEqual(request.image_grid_thw, (1, 256, 256))
        self.assertTrue(request.use_speculative)
        self.assertEqual(request.num_draft_tokens, 4)
        self.assertEqual(request.draft_tokens, [106, 107, 108, 109])


class TestGenerationResult(unittest.TestCase):
    """
    Testes para dataclass GenerationResult.

    Comportamento Capturado:
        - Campos obrigatórios: request_id, output_ids, output_tensor, num_tokens
        - Campos opcionais para speculative decoding
    """

    def test_creation_minimal(self):
        """
        Testar criação com campos mínimos.

        Comportamento Esperado:
            - Campos obrigatórios são configurados
            - Campos de speculative têm defaults
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        output_tensor = Tensor([1, 5])
        output_tensor.load([101.0, 102.0, 103.0, 104.0, 105.0])

        result = GenerationResult(
            request_id="test_req_1",
            output_ids=[101, 102, 103, 104, 105],
            output_tensor=output_tensor,
            num_tokens=5,
        )

        self.assertEqual(result.request_id, "test_req_1")
        self.assertEqual(result.output_ids, [101, 102, 103, 104, 105])
        self.assertEqual(result.output_tensor, output_tensor)
        self.assertEqual(result.num_tokens, 5)
        self.assertEqual(result.tokens_accepted, 0)
        self.assertEqual(result.speedup_factor, 1.0)

    def test_creation_with_speculative(self):
        """
        Testar criação com dados de speculative decoding.

        Comportamento Esperado:
            - tokens_accepted e speedup_factor são configuráveis
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        output_tensor = Tensor([1, 5])
        output_tensor.load([101.0, 102.0, 103.0, 104.0, 105.0])

        result = GenerationResult(
            request_id="test_req_2",
            output_ids=[101, 102, 103, 104, 105],
            output_tensor=output_tensor,
            num_tokens=5,
            tokens_accepted=4,
            speedup_factor=1.5,
        )

        self.assertEqual(result.tokens_accepted, 4)
        self.assertEqual(result.speedup_factor, 1.5)


class TestTokenCacheManager(unittest.TestCase):
    """
    Testes para classe TokenCacheManager.

    Comportamento Capturado:
        - compute_hash calcula hash de sequência de tokens
        - find_match encontra prefixo em cache
        - add_entry adiciona sequência ao cache
        - clear limpa cache
        - FIFO eviction quando cache cheio
    """

    def setUp(self):
        """Configurar TokenCacheManager para testes."""
        self.cache_manager = TokenCacheManager(max_entries=100, max_prefix_len=64)

    def test_compute_hash(self):
        """
        Testar cálculo de hash.

        Comportamento Esperado:
            - Retorna inteiro para sequência de tokens
            - Mesmos tokens produzem mesmo hash
        """
        tokens = [101, 102, 103, 104, 105]

        hash1 = self.cache_manager.compute_hash(tokens)
        hash2 = self.cache_manager.compute_hash(tokens)

        self.assertIsInstance(hash1, int)
        self.assertEqual(hash1, hash2)

    def test_find_match_no_entries(self):
        """
        Testar busca em cache vazio.

        Comportamento Esperado:
            - Retorna -1 quando cache vazio
        """
        tokens = [101, 102, 103]

        result = self.cache_manager.find_match(tokens)

        self.assertEqual(result, -1)

    def test_add_entry(self):
        """
        Testar adicionar entrada ao cache.

        Comportamento Esperado:
            - num_entries incrementa
            - tokens, lengths, hashes são armazenados
        """
        tokens = [101, 102, 103, 104, 105]
        hash_val = self.cache_manager.compute_hash(tokens)

        self.cache_manager.add_entry(tokens, hash_val)

        self.assertEqual(self.cache_manager.num_entries, 1)
        self.assertGreater(len(self.cache_manager.cache_tokens), 0)
        self.assertEqual(len(self.cache_manager.cache_lengths), 1)
        self.assertEqual(len(self.cache_manager.cache_hashes), 1)

    def test_add_entry_max_entries(self):
        """
        Testar adição quando cache cheio.

        Comportamento Esperado:
            - FIFO eviction remove entrada mais antiga
            - num_entries não excede max_entries
        """
        # Preencher cache
        for i in range(100):
            tokens = list(range(i, i + 10))
            hash_val = self.cache_manager.compute_hash(tokens)
            self.cache_manager.add_entry(tokens, hash_val)

        # Adicionar mais uma entrada
        tokens = list(range(200, 210))
        hash_val = self.cache_manager.compute_hash(tokens)
        self.cache_manager.add_entry(tokens, hash_val)

        # Verificar que num_entries não excede limite
        self.assertLessEqual(self.cache_manager.num_entries, 100)

    def test_clear(self):
        """
        Testar limpeza do cache.

        Comportamento Esperado:
            - Todos campos são resetados
            - num_entries = 0
        """
        # Adicionar algumas entradas
        for i in range(5):
            tokens = list(range(i, i + 10))
            hash_val = self.cache_manager.compute_hash(tokens)
            self.cache_manager.add_entry(tokens, hash_val)

        self.cache_manager.clear()

        self.assertEqual(self.cache_manager.num_entries, 0)
        self.assertEqual(len(self.cache_manager.cache_tokens), 0)
        self.assertEqual(len(self.cache_manager.cache_lengths), 0)
        self.assertEqual(len(self.cache_manager.cache_hashes), 0)


class TestContinuousBatchGeneratorInitialization(unittest.TestCase):
    """
    Testes de inicialização do ContinuousBatchGenerator.

    Comportamento Capturado:
        - Configuração de max_batch_size, max_seq_len
        - KV Cache Manager integration
        - Token Cache integration
        - Speculative Decoding configuration
    """

    def setUp(self):
        """Configurar mocks para inicialização."""
        # Mock para modelo
        self.mock_model = Mock()
        self.mock_model.num_hidden_layers = 28
        self.mock_model.config.num_key_value_heads = 8
        self.mock_model.config.head_dim = 128

        # Mock para KVCache
        self.mock_kv_cache_patcher = patch("inference_pio.models.qwen3_vl_2b.generator.KVCache")
        self.mock_kv_cache = self.mock_kv_cache_patcher.start()

        # Mock para token cache functions
        self.mock_rolling_hash_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.generator.rolling_hash"
        )
        self.mock_rolling_hash = self.mock_rolling_hash_patcher.start()

        self.mock_find_prefix_match_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.generator.find_prefix_match"
        )
        self.mock_find_prefix_match = self.mock_find_prefix_match_patcher.start()

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_kv_cache_patcher.stop()
        self.mock_rolling_hash_patcher.stop()
        self.mock_find_prefix_match_patcher.stop()

    def test_initialization_basic(self):
        """
        Testar inicialização básica.

        Comportamento Esperado:
            - max_batch_size e max_seq_len são configurados
            - active_sequences e completed_sequences são inicializados
        """
        generator = ContinuousBatchGenerator(self.mock_model, max_batch_size=16, max_seq_len=512)

        self.assertEqual(generator.max_batch_size, 16)
        self.assertEqual(generator.max_seq_len, 512)
        self.assertEqual(generator.active_sequences, [])
        self.assertEqual(generator.completed_sequences, {})
        self.assertEqual(generator.num_hidden_layers, 28)

    def test_initialization_with_kv_cache_manager(self):
        """
        Testar inicialização com KV Cache Manager.

        Comportamento Esperado:
            - kv_cache_pool é inicializado
            - use_kv_cache_manager = True
        """
        generator = ContinuousBatchGenerator(
            self.mock_model, max_batch_size=16, use_kv_cache_manager=True
        )

        self.assertTrue(generator.use_kv_cache_manager)
        self.assertEqual(generator.kv_cache_pool, {})

    def test_initialization_with_token_cache(self):
        """
        Testar inicialização com Token Cache.

        Comportamento Esperado:
            - token_cache é inicializado
            - use_token_cache = True
        """
        generator = ContinuousBatchGenerator(
            self.mock_model, max_batch_size=16, use_token_cache=True
        )

        self.assertTrue(generator.use_token_cache)
        self.assertIsNotNone(generator.token_cache)
        self.assertIsInstance(generator.token_cache, TokenCacheManager)

    def test_initialization_with_speculative_decoding(self):
        """
        Testar inicialização com Speculative Decoding.

        Comportamento Esperado:
            - use_speculative_decoding = True
            - speculative_stats é inicializado
        """
        generator = ContinuousBatchGenerator(
            self.mock_model, max_batch_size=16, use_speculative_decoding=True
        )

        self.assertTrue(generator.use_speculative_decoding)
        self.assertIn("total_draft_tokens", generator.speculative_stats)
        self.assertIn("accepted_tokens", generator.speculative_stats)
        self.assertIn("speedup_estimate", generator.speculative_stats)

    def test_initialization_stats(self):
        """
        Testar que estatísticas são inicializadas.

        Comportamento Esperado:
            - stats contém total_requests, completed_requests, etc.
        """
        generator = ContinuousBatchGenerator(self.mock_model, max_batch_size=16)

        self.assertIn("total_requests", generator.stats)
        self.assertIn("completed_requests", generator.stats)
        self.assertIn("total_tokens_generated", generator.stats)
        self.assertIn("kv_cache_hits", generator.stats)
        self.assertIn("token_cache_hits", generator.stats)


class TestContinuousBatchGeneratorAddRequest(unittest.TestCase):
    """
    Testes para método add_request do ContinuousBatchGenerator.

    Comportamento Capturado:
        - Adiciona request a active_sequences
        - Verifica token cache para prefix match
        - Inicializa KV Cache Manager para sequência
        - Retorna True se adicionado, False se batch cheio
    """

    def setUp(self):
        """Configurar mocks para testes de add_request."""
        # Mock para modelo
        self.mock_model = Mock()
        self.mock_model.num_hidden_layers = 28
        self.mock_model.config.num_key_value_heads = 8
        self.mock_model.config.head_dim = 128

        # Mock para KVCache
        self.mock_kv_cache_patcher = patch("inference_pio.models.qwen3_vl_2b.generator.KVCache")
        self.mock_kv_cache = self.mock_kv_cache_patcher.start()
        self.mock_kv_cache_instance = Mock()
        self.mock_kv_cache.return_value = self.mock_kv_cache_instance

        # Mock para token cache
        self.mock_token_cache_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.generator.TokenCacheManager"
        )
        self.mock_token_cache = self.mock_token_cache_patcher.start()
        self.mock_token_cache_instance = Mock()
        self.mock_token_cache_instance.find_match.return_value = -1
        self.mock_token_cache_instance.compute_hash.return_value = 12345
        self.mock_token_cache.return_value = self.mock_token_cache_instance

        # Criar generator
        self.generator = ContinuousBatchGenerator(
            self.mock_model,
            max_batch_size=16,
            max_seq_len=512,
            use_kv_cache_manager=True,
            use_token_cache=True,
        )

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_kv_cache_patcher.stop()
        self.mock_token_cache_patcher.stop()

    def test_add_request_basic(self):
        """
        Testar adição de request básico.

        Comportamento Esperado:
            - Request é adicionado a active_sequences
            - Retorna True
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])

        result = self.generator.add_request(input_ids=input_ids, request_id="req_1")

        self.assertTrue(result)
        self.assertEqual(len(self.generator.active_sequences), 1)
        self.assertEqual(self.generator.active_sequences[0].request_id, "req_1")
        self.assertEqual(self.generator.stats["total_requests"], 1)

    def test_add_request_batch_full(self):
        """
        Testar adição quando batch está cheio.

        Comportamento Esperado:
            - Retorna False
            - Request não é adicionado
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Preencher batch
        for i in range(16):
            input_ids = Tensor([1, 3])
            input_ids.load([float(100 + i)] * 3)
            self.generator.add_request(input_ids, request_id=f"req_{i}")

        # Tentar adicionar mais
        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])
        result = self.generator.add_request(input_ids, request_id="req_16")

        self.assertFalse(result)
        self.assertEqual(len(self.generator.active_sequences), 16)

    def test_add_request_with_token_cache_hit(self):
        """
        Testar adição com token cache hit.

        Comportamento Esperado:
            - find_match retorna índice >= 0
            - token_cache_hits incrementa
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Configurar cache hit
        self.mock_token_cache_instance.find_match.return_value = 0
        self.mock_token_cache_instance.cache_lengths = [10]

        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])

        _result = self.generator.add_request(input_ids, request_id="req_1")  # noqa: F841

        # Verificar que find_match foi chamado
        self.mock_token_cache_instance.find_match.assert_called_once()

        # Verificar que cache hit foi registrado
        self.assertGreater(self.generator.stats["token_cache_hits"], 0)

    def test_add_request_with_kv_cache_manager(self):
        """
        Testar adição com KV Cache Manager.

        Comportamento Esperado:
            - KVCache é criado para sequência
            - kv_cache_pool armazena cache
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])

        _result = self.generator.add_request(input_ids, request_id="req_1")  # noqa: F841

        # Verificar que KVCache foi criado
        self.mock_kv_cache.assert_called_once()

        # Verificar que kv_cache_pool armazena cache
        self.assertIn("req_1", self.generator.kv_cache_pool)

    def test_add_request_with_parameters(self):
        """
        Testar adição com parâmetros customizados.

        Comportamento Esperado:
            - Parâmetros são armazenados no GenerationRequest
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])

        _result = self.generator.add_request(  # noqa: F841
            input_ids=input_ids,
            request_id="req_1",
            max_new_tokens=200,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            use_speculative=True,
        )

        # Verificar que parâmetros foram armazenados
        request = self.generator.active_sequences[0]
        self.assertEqual(request.max_new_tokens, 200)
        self.assertEqual(request.temperature, 0.8)
        self.assertEqual(request.top_k, 40)
        self.assertEqual(request.top_p, 0.95)
        self.assertTrue(request.use_speculative)


class TestContinuousBatchGeneratorGenerateStep(unittest.TestCase):
    """
    Testes para método generate_step do ContinuousBatchGenerator.

    Comportamento Capturado:
        - Gera um token para todas sequências ativas
        - Usa KV Cache Manager para eficiência
        - Detecta sequências completas (EOS ou max_tokens)
        - Remove sequências completas de active_sequences
        - Retorna lista de GenerationResult completas
    """

    def setUp(self):
        """Configurar mocks para testes de generate_step."""
        # Mock para modelo
        self.mock_model = Mock()
        self.mock_model.num_hidden_layers = 28
        self.mock_model.config.num_key_value_heads = 8
        self.mock_model.config.head_dim = 128
        self.mock_model.config.text_config.eos_token_id = 2

        # Mock para forward pass
        self.mock_logits_tensor = Mock()
        self.mock_logits_tensor.shape = [1, 1, 1000]
        self.mock_logits_tensor.slice.return_value = self.mock_logits_tensor
        self.mock_logits_tensor.to_list.return_value = [0.1] * 1000

        self.mock_model.forward.return_value = (self.mock_logits_tensor, None)

        # Mock para KVCache
        self.mock_kv_cache_patcher = patch("inference_pio.models.qwen3_vl_2b.generator.KVCache")
        self.mock_kv_cache = self.mock_kv_cache_patcher.start()

        # Mock para sample_logits
        self.mock_sample_logits_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.generator.sample_logits_gpu"
        )
        self.mock_sample_logits = self.mock_sample_logits_patcher.start()
        self.mock_sample_logits.return_value = 105

        # Criar generator
        self.generator = ContinuousBatchGenerator(
            self.mock_model,
            max_batch_size=16,
            max_seq_len=512,
            use_kv_cache_manager=True,
            use_token_cache=True,
        )

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_kv_cache_patcher.stop()
        self.mock_sample_logits_patcher.stop()

    def test_generate_step_no_active_sequences(self):
        """
        Testar generate_step sem sequências ativas.

        Comportamento Esperado:
            - Retorna lista vazia
        """
        result = self.generator.generate_step()

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)

    def test_generate_step_produces_tokens(self):
        """
        Testar que generate_step produz tokens.

        Comportamento Esperado:
            - output_ids de cada sequência incrementa
            - total_tokens_generated incrementa
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Adicionar request
        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])
        self.generator.add_request(input_ids, request_id="req_1")

        # Executar generate_step
        self.generator.generate_step()

        # Verificar que token foi gerado
        self.assertEqual(self.generator.stats["total_tokens_generated"], 1)

        # Verificar que sequência tem output
        self.assertGreater(len(self.generator.active_sequences[0].output_ids), 0)

    def test_generate_step_completes_at_eos(self):
        """
        Testar que generate_step completa ao encontrar EOS.

        Comportamento Esperado:
            - Sequência é marcada como is_done
            - GenerationResult é retornado
            - Sequência é removida de active_sequences
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Configurar para retornar EOS token
        self.mock_sample_logits.return_value = 2  # EOS token

        # Adicionar request
        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])
        self.generator.add_request(input_ids, request_id="req_1")

        # Executar generate_step
        result = self.generator.generate_step()

        # Verificar que sequência completou
        self.assertEqual(self.generator.stats["completed_requests"], 1)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], GenerationResult)
        self.assertEqual(len(self.generator.active_sequences), 0)

    def test_generate_step_completes_at_max_tokens(self):
        """
        Testar que generate_step completa ao atingir max_tokens.

        Comportamento Esperado:
            - Sequência é marcada como is_done quando atinge limite
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Configurar para nunca retornar EOS
        self.mock_sample_logits.return_value = 105

        # Adicionar request com max_new_tokens=3
        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])
        self.generator.add_request(input_ids, request_id="req_1", max_new_tokens=3)

        # Executar generate_step 3 vezes
        for i in range(3):
            self.generator.generate_step()

        # Verificar que sequência completou após 3 tokens
        self.assertEqual(self.generator.stats["completed_requests"], 1)
        self.assertEqual(len(self.generator.active_sequences), 0)

    def test_generate_step_multiple_sequences(self):
        """
        Testar generate_step com múltiplas sequências.

        Comportamento Esperado:
            - Todas sequências ativas geram token
            - Sequências completas são removidas
            - Sequências incompletas permanecem
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Configurar para retornar tokens diferentes de EOS
        self.mock_sample_logits.return_value = 105

        # Adicionar 2 requests
        for i in range(2):
            input_ids = Tensor([1, 3])
            input_ids.load([101.0, 102.0, 103.0])
            self.generator.add_request(input_ids, request_id=f"req_{i}")

        # Executar generate_step
        self.generator.generate_step()

        # Verificar que ambas sequências geraram token
        self.assertEqual(self.generator.stats["total_tokens_generated"], 2)
        self.assertEqual(len(self.generator.active_sequences), 2)


class TestContinuousBatchGeneratorGenerateAll(unittest.TestCase):
    """
    Testes para método generate_all do ContinuousBatchGenerator.

    Comportamento Capturado:
        - Adiciona todos requests
        - Executa generate_step até todos completarem
        - Retorna lista de GenerationResult
        - Suporta CUDA Lazy Sync quando disponível
    """

    def setUp(self):
        """Configurar mocks para testes de generate_all."""
        # Mock para modelo
        self.mock_model = Mock()
        self.mock_model.num_hidden_layers = 28
        self.mock_model.config.num_key_value_heads = 8
        self.mock_model.config.head_dim = 128
        self.mock_model.config.text_config.eos_token_id = 2

        # Mock para forward pass
        self.mock_logits_tensor = Mock()
        self.mock_logits_tensor.shape = [1, 1, 1000]
        self.mock_logits_tensor.slice.return_value = self.mock_logits_tensor
        self.mock_logits_tensor.to_list.return_value = [0.1] * 1000

        self.mock_model.forward.return_value = (self.mock_logits_tensor, None)

        # Mock para sample_logits
        self.mock_sample_logits_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.generator.sample_logits_gpu"
        )
        self.mock_sample_logits = self.mock_sample_logits_patcher.start()
        self.mock_sample_logits.return_value = 105

        # Mock para KVCache
        self.mock_kv_cache_patcher = patch("inference_pio.models.qwen3_vl_2b.generator.KVCache")
        self.mock_kv_cache = self.mock_kv_cache_patcher.start()

        # Criar generator
        self.generator = ContinuousBatchGenerator(
            self.mock_model, max_batch_size=16, max_seq_len=512
        )

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_sample_logits_patcher.stop()
        self.mock_kv_cache_patcher.stop()

    def test_generate_all_basic(self):
        """
        Testar generate_all básico.

        Comportamento Esperado:
            - Adiciona todos requests
            - Executa até todos completarem
            - Retorna lista de resultados
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Configurar para retornar EOS após alguns tokens
        call_count = [0]

        def mock_sample(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 10:
                return 2  # EOS
            return 105

        self.mock_sample_logits.side_effect = mock_sample

        # Criar requests
        requests = []
        for i in range(3):
            input_ids = Tensor([1, 3])
            input_ids.load([float(100 + i)] * 3)
            requests.append((f"req_{i}", input_ids))

        # Executar generate_all
        results = self.generator.generate_all(requests=requests, max_new_tokens=100)

        # Verificar que todos requests completaram
        self.assertEqual(len(results), 3)
        self.assertTrue(all(isinstance(r, GenerationResult) for r in results))

    def test_generate_all_respects_max_tokens(self):
        """
        Testar que generate_all respeita max_tokens.

        Comportamento Esperado:
            - Geração para ao atingir max_new_tokens
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Configurar para nunca retornar EOS
        self.mock_sample_logits.return_value = 105

        # Criar request com max_new_tokens=5
        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])
        requests = [("req_1", input_ids)]

        # Executar generate_all
        results = self.generator.generate_all(requests=requests, max_new_tokens=5)

        # Verificar que geração parou em 5 tokens
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].num_tokens, 5)

    def test_generate_all_empty_requests(self):
        """
        Testar generate_all com lista vazia.

        Comportamento Esperado:
            - Retorna lista vazia
        """
        results = self.generator.generate_all(requests=[])

        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 0)


class TestContinuousBatchGeneratorStats(unittest.TestCase):
    """
    Testes para métodos de estatísticas do ContinuousBatchGenerator.

    Comportamento Capturado:
        - get_stats retorna dicionário com estatísticas
        - get_active_count retorna número de sequências ativas
        - get_completed_count retorna número de sequências completas
    """

    def setUp(self):
        """Configurar generator para testes de stats."""
        # Mock para modelo
        self.mock_model = Mock()
        self.mock_model.num_hidden_layers = 28
        self.mock_model.config.num_key_value_heads = 8
        self.mock_model.config.head_dim = 128

        # Criar generator
        self.generator = ContinuousBatchGenerator(self.mock_model, max_batch_size=16)

    def test_get_stats(self):
        """
        Testar obtenção de estatísticas.

        Comportamento Esperado:
            - Retorna dicionário com chaves esperadas
        """
        stats = self.generator.get_stats()

        self.assertIsInstance(stats, dict)
        self.assertIn("total_requests", stats)
        self.assertIn("completed_requests", stats)
        self.assertIn("total_tokens_generated", stats)

    def test_get_active_count(self):
        """
        Testar contagem de sequências ativas.

        Comportamento Esperado:
            - Retorna número de sequências em active_sequences
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        # Adicionar requests
        for i in range(5):
            input_ids = Tensor([1, 3])
            input_ids.load([float(100 + i)] * 3)
            self.generator.add_request(input_ids, request_id=f"req_{i}")

        count = self.generator.get_active_count()

        self.assertEqual(count, 5)

    def test_get_completed_count(self):
        """
        Testar contagem de sequências completas.

        Comportamento Esperado:
            - Retorna número de sequências em completed_sequences
        """
        # Simular sequências completas
        self.generator.completed_sequences["req_1"] = Mock()
        self.generator.completed_sequences["req_2"] = Mock()

        count = self.generator.get_completed_count()

        self.assertEqual(count, 2)


class TestContinuousBatchGeneratorClear(unittest.TestCase):
    """
    Testes para método clear do ContinuousBatchGenerator.

    Comportamento Capturado:
        - Limpa kv_cache_pool
        - Limpa token_cache
        - Limpa active_sequences
        - Limpa completed_sequences
    """

    def setUp(self):
        """Configurar generator para testes de clear."""
        # Mock para modelo
        self.mock_model = Mock()
        self.mock_model.num_hidden_layers = 28
        self.mock_model.config.num_key_value_heads = 8
        self.mock_model.config.head_dim = 128

        # Mock para KVCache
        self.mock_kv_cache_patcher = patch("inference_pio.models.qwen3_vl_2b.generator.KVCache")
        self.mock_kv_cache = self.mock_kv_cache_patcher.start()
        self.mock_kv_cache_instance = Mock()
        self.mock_kv_cache.return_value = self.mock_kv_cache_instance

        # Criar generator
        self.generator = ContinuousBatchGenerator(
            self.mock_model, max_batch_size=16, use_kv_cache_manager=True, use_token_cache=True
        )

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_kv_cache_patcher.stop()

    def test_clear_all_resources(self):
        """
        Testar limpeza de todos recursos.

        Comportamento Esperado:
            - kv_cache_pool.free é chamado
            - token_cache.clear é chamado
            - active_sequences é esvaziado
            - completed_sequences é esvaziado
        """
        # Adicionar dados
        self.generator.kv_cache_pool["req_1"] = self.mock_kv_cache_instance
        self.generator.active_sequences.append(Mock())
        self.generator.completed_sequences["req_1"] = Mock()

        # Executar clear
        self.generator.clear()

        # Verificar que recursos foram limpos
        self.assertEqual(len(self.generator.kv_cache_pool), 0)
        self.assertEqual(len(self.generator.active_sequences), 0)
        self.assertEqual(len(self.generator.completed_sequences), 0)

        # Verificar que free foi chamado nos KV caches
        self.mock_kv_cache_instance.free.assert_called()


class TestBatchedGenerationRequest(unittest.TestCase):
    """
    Testes para classe BatchedGenerationRequest.

    Comportamento Capturado:
        - Adiciona requests a lista
        - Retorna self para chaining
        - clear limpa lista
    """

    def test_add_request(self):
        """
        Testar adição de request.

        Comportamento Esperado:
            - Request é adicionado a lista
            - Retorna self para chaining
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        batch = BatchedGenerationRequest()
        input_ids = Tensor([1, 3])
        input_ids.load([101.0, 102.0, 103.0])

        result = batch.add("req_1", input_ids)

        self.assertEqual(len(batch.requests), 1)
        self.assertEqual(batch.requests[0][0], "req_1")
        self.assertIs(result, batch)  # Verificar chaining

    def test_add_multiple_requests(self):
        """
        Testar adição de múltiplos requests.

        Comportamento Esperado:
            - Todos requests são adicionados
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        batch = BatchedGenerationRequest()

        for i in range(5):
            input_ids = Tensor([1, 3])
            input_ids.load([float(100 + i)] * 3)
            batch.add(f"req_{i}", input_ids)

        self.assertEqual(len(batch.requests), 5)

    def test_clear(self):
        """
        Testar limpeza de requests.

        Comportamento Esperado:
            - requests é esvaziado
        """
        batch = BatchedGenerationRequest()
        batch.requests = [("req_1", Mock()), ("req_2", Mock())]

        batch.clear()

        self.assertEqual(len(batch.requests), 0)

    def test_chaining(self):
        """
        Testar chaining de adições.

        Comportamento Esperado:
            - Múltiplos adds podem ser encadeados
        """
        if not BACKEND_AVAILABLE:
            self.skipTest("Backend não disponível")

        batch = BatchedGenerationRequest()
        input_ids_1 = Tensor([1, 3])
        input_ids_1.load([101.0, 102.0, 103.0])
        input_ids_2 = Tensor([1, 3])
        input_ids_2.load([104.0, 105.0, 106.0])

        batch.add("req_1", input_ids_1).add("req_2", input_ids_2)

        self.assertEqual(len(batch.requests), 2)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Executar testes
    unittest.main(verbosity=2)
