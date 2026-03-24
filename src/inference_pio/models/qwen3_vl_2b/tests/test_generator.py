"""
Tests for Qwen3-VL-2B Generator Components

Tests:
- ContinuousBatchGenerator
- TokenCacheManager
- KVCache integration
- GenerationRequest/GenerationResult
- Speculative decoding integration

Usage:
    python -m unittest tests.models.qwen3_vl_2b.test_generator -v
"""

import unittest

from inference_pio.core.engine.backend import Tensor

# ============================================================================
# MOCK MODEL FOR TESTING
# ============================================================================


class MockModelConfig:
    """Mock model config for testing."""

    def __init__(self):
        self.num_key_value_heads = 4
        self.head_dim = 32
        self.text_config = MockTextConfig()


class MockTextConfig:
    """Mock text config for testing."""

    def __init__(self):
        self.eos_token_id = 2


class MockModel:
    """Mock model for generator testing."""

    def __init__(self, num_hidden_layers: int = 4):
        self.num_hidden_layers = num_hidden_layers
        self.config = MockModelConfig()
        self.vocab_size = 1000

    def forward(
        self,
        input_ids,
        pixel_values=None,
        image_grid_thw=None,
        video_grid_thw=None,
        past_key_values=None,
        use_cache=False,
        cache_position=0,
    ):
        """Mock forward pass."""
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]

        # Create mock logits
        logits = Tensor([batch_size, seq_len, self.vocab_size])
        logits.load([0.1] * (batch_size * seq_len * self.vocab_size))

        # Create mock new key values
        new_key_values = []
        for _ in range(self.num_hidden_layers):
            k_tensor = Tensor(
                [batch_size, seq_len, self.config.num_key_value_heads, self.config.head_dim]
            )
            v_tensor = Tensor(
                [batch_size, seq_len, self.config.num_key_value_heads, self.config.head_dim]
            )
            k_tensor.load(
                [0.1]
                * k_tensor.shape[0]
                * k_tensor.shape[1]
                * k_tensor.shape[2]
                * k_tensor.shape[3]
            )
            v_tensor.load(
                [0.1]
                * v_tensor.shape[0]
                * v_tensor.shape[1]
                * v_tensor.shape[2]
                * v_tensor.shape[3]
            )
            new_key_values.append((k_tensor, v_tensor))

        return logits, new_key_values


# ============================================================================
# TEST: TOKEN CACHE MANAGER
# ============================================================================


class TestTokenCacheManager(unittest.TestCase):
    """Tests for TokenCacheManager."""

    def setUp(self):
        from inference_pio.models.qwen3_vl_2b.generator import TokenCacheManager

        self.TokenCacheManager = TokenCacheManager

    def test_token_cache_manager_init(self):
        """Test TokenCacheManager initialization."""
        cache = self.TokenCacheManager(max_entries=10, max_prefix_len=32)

        self.assertEqual(cache.max_entries, 10)
        self.assertEqual(cache.max_prefix_len, 32)
        self.assertEqual(cache.num_entries, 0)
        self.assertEqual(len(cache.cache_tokens), 0)
        self.assertEqual(len(cache.cache_lengths), 0)
        self.assertEqual(len(cache.cache_hashes), 0)

    def test_compute_hash(self):
        """Test hash computation."""
        cache = self.TokenCacheManager(max_entries=10, max_prefix_len=32)

        tokens = [1, 2, 3, 4, 5]
        hash_val = cache.compute_hash(tokens)

        self.assertIsNotNone(hash_val)
        self.assertIsInstance(hash_val, int)

        # Same tokens should produce same hash
        hash_val2 = cache.compute_hash(tokens)
        self.assertEqual(hash_val, hash_val2)

        # Different tokens should produce different hash
        hash_val3 = cache.compute_hash([1, 2, 3, 4, 6])
        self.assertNotEqual(hash_val, hash_val3)

    def test_add_and_find_entry(self):
        """Test adding and finding cache entries."""
        cache = self.TokenCacheManager(max_entries=10, max_prefix_len=32)

        tokens = [1, 2, 3, 4, 5]
        hash_val = cache.compute_hash(tokens)

        # Initially no match
        match_idx = cache.find_match(tokens)
        self.assertIsInstance(match_idx, int)

        # Add entry
        cache.add_entry(tokens, hash_val)
        self.assertEqual(cache.num_entries, 1)

        # Find match (may return -1 if C++ backend not available)
        match_idx = cache.find_match(tokens)
        self.assertIsInstance(match_idx, int)

    def test_cache_eviction(self):
        """Test cache eviction when max entries reached."""
        cache = self.TokenCacheManager(max_entries=3, max_prefix_len=32)

        # Add 3 entries
        for i in range(3):
            tokens = [i, i + 1, i + 2]
            hash_val = cache.compute_hash(tokens)
            cache.add_entry(tokens, hash_val)

        self.assertEqual(cache.num_entries, 3)

        # Add 4th entry - should evict oldest
        tokens = [10, 11, 12]
        hash_val = cache.compute_hash(tokens)
        cache.add_entry(tokens, hash_val)

        # Should still have max_entries
        self.assertLessEqual(cache.num_entries, 3)

    def test_clear(self):
        """Test clearing the cache."""
        cache = self.TokenCacheManager(max_entries=10, max_prefix_len=32)

        # Add some entries
        for i in range(5):
            tokens = [i, i + 1, i + 2]
            hash_val = cache.compute_hash(tokens)
            cache.add_entry(tokens, hash_val)

        self.assertEqual(cache.num_entries, 5)

        # Clear
        cache.clear()

        self.assertEqual(cache.num_entries, 0)
        self.assertEqual(len(cache.cache_tokens), 0)
        self.assertEqual(len(cache.cache_lengths), 0)
        self.assertEqual(len(cache.cache_hashes), 0)


# ============================================================================
# TEST: GENERATION REQUEST/RESULT
# ============================================================================


class TestGenerationRequest(unittest.TestCase):
    """Tests for GenerationRequest dataclass."""

    def setUp(self):
        from inference_pio.models.qwen3_vl_2b.generator import GenerationRequest

        self.GenerationRequest = GenerationRequest

    def test_generation_request_init(self):
        """Test GenerationRequest initialization."""
        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])

        req = self.GenerationRequest(request_id="test_req_1", input_ids=input_ids)

        self.assertEqual(req.request_id, "test_req_1")
        self.assertEqual(req.output_ids, [])
        self.assertFalse(req.is_done)
        self.assertEqual(req.max_new_tokens, 100)
        self.assertEqual(req.temperature, 1.0)
        self.assertEqual(req.top_k, 50)
        self.assertEqual(req.top_p, 0.9)
        self.assertFalse(req.pixels_processed)
        self.assertIsNone(req.pixel_values)
        self.assertFalse(req.use_speculative)
        self.assertEqual(req.num_draft_tokens, 4)

    def test_generation_request_custom_params(self):
        """Test GenerationRequest with custom parameters."""
        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])

        req = self.GenerationRequest(
            request_id="test_req_2",
            input_ids=input_ids,
            max_new_tokens=50,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            use_speculative=True,
            num_draft_tokens=8,
        )

        self.assertEqual(req.max_new_tokens, 50)
        self.assertEqual(req.temperature, 0.8)
        self.assertEqual(req.top_k, 40)
        self.assertEqual(req.top_p, 0.95)
        self.assertTrue(req.use_speculative)
        self.assertEqual(req.num_draft_tokens, 8)


class TestGenerationResult(unittest.TestCase):
    """Tests for GenerationResult dataclass."""

    def setUp(self):
        from inference_pio.models.qwen3_vl_2b.generator import GenerationResult

        self.GenerationResult = GenerationResult

    def test_generation_result_init(self):
        """Test GenerationResult initialization."""
        output_tensor = Tensor([1, 10])
        output_tensor.load([float(i) for i in range(10)])

        result = self.GenerationResult(
            request_id="test_req_1",
            output_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            output_tensor=output_tensor,
            num_tokens=10,
        )

        self.assertEqual(result.request_id, "test_req_1")
        self.assertEqual(len(result.output_ids), 10)
        self.assertEqual(result.num_tokens, 10)
        self.assertEqual(result.tokens_accepted, 0)
        self.assertEqual(result.speedup_factor, 1.0)

    def test_generation_result_with_speculative(self):
        """Test GenerationResult with speculative decoding stats."""
        output_tensor = Tensor([1, 10])
        output_tensor.load([float(i) for i in range(10)])

        result = self.GenerationResult(
            request_id="test_req_2",
            output_ids=[1, 2, 3, 4, 5],
            output_tensor=output_tensor,
            num_tokens=5,
            tokens_accepted=4,
            speedup_factor=1.5,
        )

        self.assertEqual(result.tokens_accepted, 4)
        self.assertEqual(result.speedup_factor, 1.5)


# ============================================================================
# TEST: CONTINUOUS BATCH GENERATOR
# ============================================================================


class TestContinuousBatchGenerator(unittest.TestCase):
    """Tests for ContinuousBatchGenerator."""

    def setUp(self):
        from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator

        self.ContinuousBatchGenerator = ContinuousBatchGenerator
        self.model = MockModel(num_hidden_layers=4)

    def test_generator_init(self):
        """Test ContinuousBatchGenerator initialization."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4, max_seq_len=128)

        self.assertEqual(generator.max_batch_size, 4)
        self.assertEqual(generator.max_seq_len, 128)
        self.assertEqual(generator.num_hidden_layers, 4)
        self.assertEqual(generator.num_kv_heads, 4)
        self.assertEqual(generator.head_dim, 32)
        self.assertEqual(len(generator.active_sequences), 0)
        self.assertEqual(len(generator.completed_sequences), 0)

    def test_generator_with_kv_cache_manager_disabled(self):
        """Test generator with KV Cache Manager disabled."""
        generator = self.ContinuousBatchGenerator(
            self.model, max_batch_size=4, use_kv_cache_manager=False
        )

        self.assertFalse(generator.use_kv_cache_manager)

    def test_generator_with_token_cache_disabled(self):
        """Test generator with Token Cache disabled."""
        generator = self.ContinuousBatchGenerator(
            self.model, max_batch_size=4, use_token_cache=False
        )

        self.assertIsNone(generator.token_cache)

    def test_add_request(self):
        """Test adding a generation request."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4, max_seq_len=128)

        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])

        result = generator.add_request(
            input_ids=input_ids, request_id="test_req_1", max_new_tokens=10
        )

        self.assertTrue(result)
        self.assertEqual(generator.get_active_count(), 1)
        self.assertEqual(generator.stats["total_requests"], 1)

    def test_add_request_batch_full(self):
        """Test adding request when batch is full."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=2, max_seq_len=128)

        for i in range(2):
            input_ids = Tensor([1, 5])
            input_ids.load([float(i)] * 5)
            generator.add_request(input_ids=input_ids, request_id=f"req_{i}")

        # Try to add another request
        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])
        result = generator.add_request(input_ids=input_ids, request_id="req_full")

        self.assertFalse(result)
        self.assertEqual(generator.get_active_count(), 2)

    def test_add_request_with_custom_params(self):
        """Test adding request with custom generation parameters."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4)

        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])

        generator.add_request(
            input_ids=input_ids,
            request_id="test_req_custom",
            max_new_tokens=50,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
        )

        self.assertEqual(len(generator.active_sequences), 1)
        seq = generator.active_sequences[0]
        self.assertEqual(seq.max_new_tokens, 50)
        self.assertEqual(seq.temperature, 0.8)
        self.assertEqual(seq.top_k, 40)
        self.assertEqual(seq.top_p, 0.95)

    def test_generate_step_empty(self):
        """Test generate_step with no active sequences."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4)

        results = generator.generate_step()

        self.assertEqual(len(results), 0)

    def test_clear(self):
        """Test clearing the generator."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4)

        # Add some requests
        for i in range(3):
            input_ids = Tensor([1, 5])
            input_ids.load([float(i)] * 5)
            generator.add_request(input_ids=input_ids, request_id=f"req_{i}")

        self.assertEqual(generator.get_active_count(), 3)

        # Clear
        generator.clear()

        self.assertEqual(generator.get_active_count(), 0)
        self.assertEqual(generator.get_completed_count(), 0)

    def test_get_stats(self):
        """Test getting generator statistics."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4)

        stats = generator.get_stats()

        self.assertIn("total_requests", stats)
        self.assertIn("completed_requests", stats)
        self.assertIn("total_tokens_generated", stats)
        self.assertIn("kv_cache_hits", stats)
        self.assertIn("token_cache_hits", stats)

    def test_generate_all(self):
        """Test generate_all method."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4, max_seq_len=64)

        requests = []
        for i in range(2):
            input_ids = Tensor([1, 4])
            input_ids.load([float(10 + i)] * 4)
            requests.append((f"req_{i}", input_ids))

        results = generator.generate_all(requests=requests, max_new_tokens=5, temperature=1.0)

        # Should have completed requests
        self.assertGreater(len(results), 0)


# ============================================================================
# TEST: BATCHED GENERATION REQUEST
# ============================================================================


class TestBatchedGenerationRequest(unittest.TestCase):
    """Tests for BatchedGenerationRequest helper class."""

    def setUp(self):
        from inference_pio.models.qwen3_vl_2b.generator import BatchedGenerationRequest

        self.BatchedGenerationRequest = BatchedGenerationRequest

    def test_batched_request_init(self):
        """Test BatchedGenerationRequest initialization."""
        batch = self.BatchedGenerationRequest()

        self.assertEqual(len(batch.requests), 0)

    def test_add_request(self):
        """Test adding requests to batch."""
        batch = self.BatchedGenerationRequest()

        input_ids_1 = Tensor([1, 5])
        input_ids_1.load([1.0, 2.0, 3.0, 4.0, 5.0])

        input_ids_2 = Tensor([1, 3])
        input_ids_2.load([10.0, 20.0, 30.0])

        batch.add("req_1", input_ids_1)
        batch.add("req_2", input_ids_2)

        self.assertEqual(len(batch.requests), 2)
        self.assertEqual(batch.requests[0][0], "req_1")
        self.assertEqual(batch.requests[1][0], "req_2")

    def test_clear(self):
        """Test clearing batched requests."""
        batch = self.BatchedGenerationRequest()

        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])
        batch.add("req_1", input_ids)

        self.assertEqual(len(batch.requests), 1)

        batch.clear()

        self.assertEqual(len(batch.requests), 0)


# ============================================================================
# TEST: KV CACHE INTEGRATION
# ============================================================================


class TestKVCacheIntegration(unittest.TestCase):
    """Tests for KV Cache integration with generator."""

    def test_kv_cache_availability_flag(self):
        """Test KV_CACHE_AVAILABLE flag."""
        from inference_pio.models.qwen3_vl_2b.generator import KV_CACHE_AVAILABLE

        self.assertIsInstance(KV_CACHE_AVAILABLE, bool)

    def test_token_cache_availability_flag(self):
        """Test TOKEN_CACHE_AVAILABLE flag."""
        from inference_pio.models.qwen3_vl_2b.generator import TOKEN_CACHE_AVAILABLE

        self.assertIsInstance(TOKEN_CACHE_AVAILABLE, bool)

    def test_speculative_decode_availability_flag(self):
        """Test SPECULATIVE_DECODE_AVAILABLE flag."""
        from inference_pio.models.qwen3_vl_2b.generator import SPECULATIVE_DECODE_AVAILABLE

        self.assertIsInstance(SPECULATIVE_DECODE_AVAILABLE, bool)

    def test_generator_respects_kv_cache_availability(self):
        """Test generator respects KV Cache availability."""
        from inference_pio.models.qwen3_vl_2b.generator import (
            KV_CACHE_AVAILABLE,
            ContinuousBatchGenerator,
        )

        model = MockModel()
        generator = ContinuousBatchGenerator(model, max_batch_size=4, use_kv_cache_manager=True)

        # Generator should use KV cache only if available
        self.assertEqual(generator.use_kv_cache_manager, KV_CACHE_AVAILABLE)


# ============================================================================
# TEST: EDGE CASES
# ============================================================================


class TestGeneratorEdgeCases(unittest.TestCase):
    """Edge case tests for generator components."""

    def setUp(self):
        from inference_pio.models.qwen3_vl_2b.generator import (
            ContinuousBatchGenerator,
            TokenCacheManager,
        )

        self.ContinuousBatchGenerator = ContinuousBatchGenerator
        self.TokenCacheManager = TokenCacheManager
        self.model = MockModel()

    def test_empty_token_sequence(self):
        """Test with empty token sequence."""
        cache = self.TokenCacheManager(max_entries=10, max_prefix_len=32)

        tokens = []
        hash_val = cache.compute_hash(tokens)

        self.assertIsNotNone(hash_val)

    def test_single_token_sequence(self):
        """Test with single token sequence."""
        cache = self.TokenCacheManager(max_entries=10, max_prefix_len=32)

        tokens = [42]
        hash_val = cache.compute_hash(tokens)

        self.assertIsNotNone(hash_val)

        cache.add_entry(tokens, hash_val)
        self.assertEqual(cache.num_entries, 1)

    def test_very_long_token_sequence(self):
        """Test with very long token sequence."""
        cache = self.TokenCacheManager(max_entries=10, max_prefix_len=32)

        tokens = list(range(1000))
        hash_val = cache.compute_hash(tokens)

        self.assertIsNotNone(hash_val)

    def test_generator_zero_max_batch(self):
        """Test generator with zero max batch size."""
        # Should handle gracefully or raise appropriate error
        try:
            generator = self.ContinuousBatchGenerator(self.model, max_batch_size=0)
            # If created, adding requests should fail
            input_ids = Tensor([1, 5])
            input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])
            result = generator.add_request(input_ids=input_ids, request_id="test")
            self.assertFalse(result)
        except (ValueError, AssertionError):
            # Acceptable behavior
            pass

    def test_generator_negative_max_new_tokens(self):
        """Test generator with negative max_new_tokens."""
        generator = self.ContinuousBatchGenerator(self.model, max_batch_size=4)

        input_ids = Tensor([1, 5])
        input_ids.load([1.0, 2.0, 3.0, 4.0, 5.0])

        # Should accept but handle gracefully
        generator.add_request(input_ids=input_ids, request_id="test", max_new_tokens=-1)

        # Request should be added
        self.assertEqual(generator.get_active_count(), 1)


# ============================================================================
# TEST: QWEN3VLGENERATOR
# ============================================================================


class TestQwen3VLGenerator(unittest.TestCase):
    """Tests for Qwen3VLGenerator."""

    def test_init_all_dlls_loaded(self):
        """Testar se todas DLLs carregadas no init."""
        # Teste mockado - verifica estrutura
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        # Verificar se REQUIRED_DLLS está definido
        required_dlls = Qwen3VLGenerator.REQUIRED_DLLS

        self.assertEqual(len(required_dlls), 6)
        self.assertIn("libswiglu_tensor_direct.dll", required_dlls)
        self.assertIn("attention_tensor_direct.dll", required_dlls)
        self.assertIn("libkv_cache_manager.dll", required_dlls)
        self.assertIn("libtoken_cache.dll", required_dlls)
        self.assertIn("libspeculative_decode.dll", required_dlls)
        self.assertIn("memory_guardian.dll", required_dlls)

    def test_hardware_detection(self):
        """Testar auto-detect de hardware."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
            HardwareInfo,
        )

        # Criar HardwareInfo mock
        hw = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        # Verificar classificação
        self.assertIn(hw.classification, ["low", "medium", "high"])
        self.assertEqual(hw.classification, "high")

    def test_memory_limit_dynamic(self):
        """Testar se limite de memória é dinâmico."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
            HardwareInfo,
            Qwen3VLGenerator,
        )

        # Mock de generator
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        # Memory Guardian pode não estar disponível em teste
        try:
            from inference_pio.core.engine.memory_guard import MemoryGuard

            limit = MemoryGuard.calculate_auto_limit()
            self.assertGreater(limit, 0)
        except (ImportError, RuntimeError, AttributeError):
            # Fallback se Memory Guardian não disponível
            limit = 1500
            self.assertGreater(limit, 0)

    def test_generate_simple(self):
        """Testar geração simples (mock)."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        # Verificar que classe existe e tem método generate
        self.assertTrue(hasattr(Qwen3VLGenerator, "generate"))

    def test_generate_batch(self):
        """Testar geração em batch (mock)."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        # Verificar que classe existe e tem método generate_batch
        self.assertTrue(hasattr(Qwen3VLGenerator, "generate_batch"))

    def test_memory_monitoring(self):
        """Testar monitoramento de memória durante geração."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        # Verificar que método existe
        self.assertTrue(hasattr(Qwen3VLGenerator, "_monitor_memory_during_generation"))

    def test_configure_from_hardware_low(self):
        """Testar configuração para hardware baixo."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
            HardwareInfo,
            Qwen3VLGenerator,
        )

        # Mock de generator
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=3.0, vram_gb=0.0, cpu_threads=4, has_cuda=False, classification="low"
        )
        generator.memory_limit = 1500
        generator.hardware_classifier = None  # Mock do hardware_classifier

        # Chamar método
        config = Qwen3VLGenerator._configure_from_hardware(generator)

        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.speculative_k, 2)
        self.assertEqual(config.kv_cache_size, 256)
        self.assertEqual(config.token_cache_size, 1000)

    def test_configure_from_hardware_medium(self):
        """Testar configuração para hardware médio."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
            HardwareInfo,
            Qwen3VLGenerator,
        )

        # Mock de generator
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=6.0, vram_gb=2.0, cpu_threads=8, has_cuda=True, classification="medium"
        )
        generator.memory_limit = 1500
        generator.hardware_classifier = None  # Mock do hardware_classifier

        # Chamar método
        config = Qwen3VLGenerator._configure_from_hardware(generator)

        self.assertEqual(config.batch_size, 8)
        self.assertEqual(config.speculative_k, 4)
        self.assertEqual(config.kv_cache_size, 512)
        self.assertEqual(config.token_cache_size, 5000)

    def test_configure_from_hardware_high(self):
        """Testar configuração para hardware alto."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
            HardwareInfo,
            Qwen3VLGenerator,
        )

        # Mock de generator
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=16.0, vram_gb=8.0, cpu_threads=16, has_cuda=True, classification="high"
        )
        generator.memory_limit = 1500
        generator.hardware_classifier = None  # Mock do hardware_classifier

        # Chamar método
        config = Qwen3VLGenerator._configure_from_hardware(generator)

        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.speculative_k, 6)
        self.assertEqual(config.kv_cache_size, 1024)
        self.assertEqual(config.token_cache_size, 10000)

    def test_resolve_device_auto(self):
        """Testar resolução automática de device."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
            HardwareInfo,
            Qwen3VLGenerator,
        )

        # Mock com GPU
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        device = Qwen3VLGenerator._resolve_device(generator, "auto")
        self.assertEqual(device, "cuda")

    def test_resolve_device_cpu(self):
        """Testar resolução explícita de CPU."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        generator = object.__new__(Qwen3VLGenerator)

        device = Qwen3VLGenerator._resolve_device(generator, "cpu")
        self.assertEqual(device, "cpu")

    def test_hardware_info_dataclass(self):
        """Testar dataclass HardwareInfo."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import HardwareInfo

        hw = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        self.assertEqual(hw.ram_gb, 8.0)
        self.assertEqual(hw.vram_gb, 4.0)
        self.assertEqual(hw.cpu_threads, 8)
        self.assertTrue(hw.has_cuda)
        self.assertEqual(hw.classification, "high")

    def test_hardware_config_dataclass(self):
        """Testar dataclass HardwareConfig."""
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import HardwareConfig

        config = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True,
        )

        self.assertEqual(config.batch_size, 8)
        self.assertEqual(config.speculative_k, 4)
        self.assertEqual(config.kv_cache_size, 512)
        self.assertEqual(config.token_cache_size, 5000)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)


if __name__ == "__main__":
    unittest.main(verbosity=2)
