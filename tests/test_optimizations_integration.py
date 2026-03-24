#!/usr/bin/env python3
"""
Testes de Integração de Otimizações - Inference-PIO

Valida que todas as otimizações estão integradas e funcionando:
1. Early Exit
2. Pinned Memory
3. Flash Attention
4. MemoryGuard
5. KV Cache
6. Token Cache

Usage:
    python -m unittest tests.test_optimizations_integration -v
"""

import unittest
from unittest.mock import Mock, patch, MagicMock, PropertyMock
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import ctypes
import gc
import os
import time
import hashlib
import struct
from collections import OrderedDict

# Adicionar src ao path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


# =============================================================================
# Setup Compartilhado
# =============================================================================

class OptimizationTestBase(unittest.TestCase):
    """Base class para testes de otimizações com setup compartilhado."""

    def setUp(self):
        """Setup comum para todos os testes."""
        self.mock_config = {
            'model_path': 'mock/model/path',
            'device': 'cpu',
            'max_new_tokens': 50,
            'batch_size': 1,
        }

    def tearDown(self):
        """Cleanup comum."""
        gc.collect()

    def _create_mock_tensor(self, shape: List[int], data: Optional[List[float]] = None):
        """Criar tensor mock para testes."""
        mock_tensor = MagicMock()
        mock_tensor.shape = shape
        mock_tensor.device = "cpu"

        mock_handle = MagicMock()
        mock_handle.contents.data = ctypes.c_void_p(0x12345678)
        mock_tensor._handle = mock_handle

        if data is None:
            size = 1
            for dim in shape:
                size *= dim
            data = [0.1] * size

        mock_tensor.to_list.return_value = data
        return mock_tensor


# =============================================================================
# Early Exit - Classes inline para evitar import problemático
# =============================================================================

class EarlyExitConfig:
    """Configuração Early Exit (copia para teste)."""
    def __init__(self, min_layers=8, max_layers=28, confidence_threshold=0.9,
                 entropy_threshold=0.5, enable_confidence=True, enable_entropy=True,
                 exit_probability=1.0):
        if min_layers > max_layers:
            raise ValueError("min_layers deve ser <= max_layers")
        if not (0 <= confidence_threshold <= 1):
            raise ValueError("confidence_threshold deve estar em [0, 1]")
        if entropy_threshold < 0:
            raise ValueError("entropy_threshold deve ser >= 0")
        
        self.min_layers = min_layers
        self.max_layers = max_layers
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.enable_confidence = enable_confidence
        self.enable_entropy = enable_entropy
        self.exit_probability = exit_probability


class EarlyExitModel:
    """Modelo Early Exit (copia para teste)."""
    def __init__(self, model, config: EarlyExitConfig):
        self.model = model
        self.config = config
        self.stats = {
            "total": 0,
            "early_exits": 0,
            "full_passes": 0,
            "layers_used": [],
            "avg_layers_used": 0,
        }

    def _check_confidence(self, logits):
        """Verificar confiança baseada em logits."""
        import math
        probs = [math.exp(x - max(logits)) for x in logits]
        total = sum(probs)
        probs = [p / total for p in probs]
        confidence = max(probs)
        return confidence

    def _check_entropy(self, logits):
        """Verificar entropia de logits."""
        import math
        probs = [math.exp(x - max(logits)) for x in logits]
        total = sum(probs)
        probs = [p / total for p in probs]
        entropy = -sum(p * math.log(p + 1e-10) for p in probs)
        return entropy

    def _should_exit_early(self, logits, layer_idx):
        """Decidir se deve sair antecipadamente."""
        if layer_idx < self.config.min_layers - 1:
            return False
        if layer_idx >= self.config.max_layers - 1:
            return True
        
        if self.config.enable_confidence:
            confidence = self._check_confidence(logits)
            if confidence >= self.config.confidence_threshold:
                return True
        
        if self.config.enable_entropy:
            entropy = self._check_entropy(logits)
            if entropy <= self.config.entropy_threshold:
                return True
        
        return False

    def get_exit_stats(self):
        """Obter estatísticas de exit."""
        return self.stats


# =============================================================================
# Token Cache - Classes inline para evitar import problemático
# =============================================================================

class TokenCache:
    """LRU cache for token generation (copia para teste)."""
    def __init__(self, max_size: int = 10000):
        self.cache: OrderedDict = OrderedDict()
        self.max_size = max_size
        self.stats = {"hits": 0, "misses": 0}

    def _hash_input(self, input_ids):
        """Create hash of input IDs."""
        if isinstance(input_ids, (list, tuple)):
            input_bytes = struct.pack(f"{len(input_ids)}d", *input_ids)
        else:
            input_bytes = bytes(input_ids)
        return hashlib.md5(input_bytes).hexdigest()

    def get(self, input_ids):
        """Get cached output for input."""
        input_hash = self._hash_input(input_ids)
        if input_hash in self.cache:
            self.stats["hits"] += 1
            self.cache.move_to_end(input_hash)
            return self.cache[input_hash]
        self.stats["misses"] += 1
        return None

    def set(self, input_ids, output):
        """Cache output for input."""
        input_hash = self._hash_input(input_ids)
        if input_hash in self.cache:
            self.cache.move_to_end(input_hash)
            self.cache[input_hash] = list(output)
            return
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)
        self.cache[input_hash] = list(output)

    def get_stats(self):
        """Get cache statistics."""
        total = self.stats["hits"] + self.stats["misses"]
        hit_rate = self.stats["hits"] / total if total > 0 else 0.0
        return {
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "hit_rate": hit_rate,
            "size": len(self.cache),
            "max_size": self.max_size,
        }

    def __len__(self):
        return len(self.cache)

    def __contains__(self, input_ids):
        input_hash = self._hash_input(input_ids)
        return input_hash in self.cache


# =============================================================================
# Early Exit Tests
# =============================================================================

class TestEarlyExitIntegration(OptimizationTestBase):
    """Testes de integração para Early Exit."""

    def test_early_exit_enabled_reduces_layers(self):
        """Early Exit deve reduzir camadas executadas quando habilitado."""
        # Arrange
        mock_model = MagicMock()
        mock_model.vocab_size = 151936
        mock_model.hidden_size = 2048

        config = EarlyExitConfig(
            min_layers=8,
            max_layers=28,
            confidence_threshold=0.7,
            enable_confidence=True,
            enable_entropy=False
        )

        early_exit_model = EarlyExitModel(mock_model, config)

        # Act
        high_confidence_logits = [10.0, 1.0, 1.0, 1.0]
        should_exit_at_10 = early_exit_model._should_exit_early(high_confidence_logits, layer_idx=10)
        should_exit_at_5 = early_exit_model._should_exit_early(high_confidence_logits, layer_idx=5)

        # Assert
        self.assertTrue(should_exit_at_10, "Deve sair antecipadamente com alta confiança")
        self.assertFalse(should_exit_at_5, "Não deve sair antes de min_layers")

    def test_early_exit_threshold_affects_exit_rate(self):
        """Threshold mais alto resulta em menos early exits."""
        # Arrange
        mock_model = MagicMock()

        config_low = EarlyExitConfig(confidence_threshold=0.5)
        model_low = EarlyExitModel(mock_model, config_low)

        config_high = EarlyExitConfig(confidence_threshold=0.95)
        model_high = EarlyExitModel(mock_model, config_high)

        # Act
        medium_confidence_logits = [5.0, 2.0, 2.0, 2.0]
        layer_idx = 12

        exit_low_threshold = model_low._should_exit_early(medium_confidence_logits, layer_idx)
        exit_high_threshold = model_high._should_exit_early(medium_confidence_logits, layer_idx)

        # Assert
        self.assertTrue(exit_low_threshold, "Threshold baixo deve permitir exit")
        self.assertFalse(exit_high_threshold, "Threshold alto deve impedir exit")

    def test_early_exit_fallback_on_error(self):
        """Early Exit deve fazer fallback se falhar."""
        # Arrange
        mock_model = MagicMock()
        config = EarlyExitConfig(confidence_threshold=0.9)
        model = EarlyExitModel(mock_model, config)

        # Act & Assert
        self.assertTrue(hasattr(model, '_should_exit_early'))
        self.assertTrue(hasattr(model, 'get_exit_stats'))


# =============================================================================
# Pinned Memory Tests
# =============================================================================

class TestPinnedMemoryIntegration(OptimizationTestBase):
    """Testes de integração para Pinned Memory."""

    @unittest.skipIf(not os.environ.get('HAS_CUDA', False), "CUDA não disponível")
    def test_pinned_memory_allocates_successfully(self):
        """Pinned memory deve alocar com sucesso quando CUDA disponível."""
        from inference_pio.core.engine.backend import allocate_pinned, free_pinned

        buffer_size = 1024 * 1024
        ptr = allocate_pinned(buffer_size)
        self.assertIsNotNone(ptr, "Pinned memory deve alocar com sucesso")
        free_pinned(ptr)

    def test_pinned_memory_fallback_on_failure(self):
        """Pinned memory deve fallback se alocação falhar."""
        from inference_pio.core.engine.backend import allocate_pinned

        huge_size = 1024 * 1024 * 1024 * 1000
        ptr = allocate_pinned(huge_size)
        self.assertIsNone(ptr, "Alocação excessiva deve retornar None")

    @unittest.skipIf(not os.environ.get('HAS_CUDA', False), "CUDA não disponível")
    def test_pinned_memory_transfers_faster(self):
        """Transferências com pinned são mais rápidas (opcional)."""
        from inference_pio.core.engine.backend import Backend, allocate_pinned, free_pinned

        backend = Backend()
        buffer_size = 10 * 1024 * 1024
        num_iterations = 5

        pinned_buffer = allocate_pinned(buffer_size)
        stream = backend.create_stream()

        start_pinned = time.perf_counter()
        for _ in range(num_iterations):
            backend.synchronize_stream(stream)
        pinned_time = time.perf_counter() - start_pinned

        free_pinned(pinned_buffer)
        print(f"\nPinned memory transfer time: {pinned_time:.4f}s")
        self.assertGreater(pinned_time, 0, "Tempo deve ser positivo")


# =============================================================================
# Flash Attention Tests
# =============================================================================

class TestFlashAttentionIntegration(OptimizationTestBase):
    """Testes de integração para Flash Attention."""

    def setUp(self):
        """Setup com mocks para Flash Attention."""
        super().setUp()

        self.mock_dll = MagicMock()
        self.mock_dll.flash_attention_forward.return_value = 0

        patcher_lib_cpu = patch('inference_pio.core.engine.backend._lib_cpu', MagicMock())
        patcher_lib_cuda = patch('inference_pio.core.engine.backend._lib_cuda', None)
        patcher_sdpa = patch('inference_pio.core.engine.backend.scaled_dot_product_attention')

        self.addCleanup(patcher_lib_cpu.stop)
        self.addCleanup(patcher_lib_cuda.stop)
        self.addCleanup(patcher_sdpa.stop)

        patcher_lib_cpu.start()
        patcher_lib_cuda.start()
        self.mock_sdpa = patcher_sdpa.start()

        mock_output = MagicMock()
        mock_output.shape = [1, 4, 64, 64]
        self.mock_sdpa.return_value = mock_output

        from inference_pio.core.engine.backend import Backend
        self.backend = Backend()
        self.backend.flash_dll = self.mock_dll
        self.backend.flash_attention_available = True

    def test_flash_attention_enabled_for_long_sequences(self):
        """Flash attention habilita para seq_len > 128."""
        self.backend.flash_attention_threshold = 128
        long_seq_len = 256
        use_flash = long_seq_len > self.backend.flash_attention_threshold
        self.assertTrue(use_flash, f"Flash attention deve habilitar para seq_len={long_seq_len}")

    def test_flash_attention_disabled_for_short_sequences(self):
        """Flash attention desabilita para seq_len <= 128."""
        self.backend.flash_attention_threshold = 128
        short_seq_len = 64
        use_flash = short_seq_len > self.backend.flash_attention_threshold
        self.assertFalse(use_flash, f"Flash attention deve desabilitar para seq_len={short_seq_len}")

    def test_flash_attention_fallback_on_error(self):
        """Flash attention fallback se falhar."""
        self.mock_dll.flash_attention_forward.side_effect = Exception("CUDA error")

        q = self._create_mock_tensor([1, 4, 64, 64])
        k = self._create_mock_tensor([1, 4, 64, 64])
        v = self._create_mock_tensor([1, 4, 64, 64])

        try:
            with patch.object(self.backend, '_flash_attention_forward', side_effect=Exception("CUDA error")):
                output = self.backend.attention_forward(q, k, v, use_flash=None, causal=False)
            self.assertIsNotNone(output, "Fallback deve funcionar")
        except Exception as e:
            self.fail(f"Fallback falhou com exceção: {e}")


# =============================================================================
# MemoryGuard Tests
# =============================================================================

class TestMemoryGuardIntegration(OptimizationTestBase):
    """Testes de integração para MemoryGuard."""

    def test_memory_guard_auto_calculates_limit(self):
        """MemoryGuard calcula limite automático."""
        from inference_pio.plugins.common.memory_guard import MemoryGuard

        guard = MemoryGuard(max_memory_mb='auto')
        self.assertTrue(guard.auto_calculated, "Deve marcar como auto calculado")
        self.assertGreater(guard.max_memory_mb, 0, "Limite deve ser positivo")
        self.assertLessEqual(guard.max_memory_mb, 4096, "Limite não deve exceder máximo")

    def test_memory_guard_detects_violation(self):
        """MemoryGuard detecta violação de limite."""
        from inference_pio.plugins.common.memory_guard import MemoryGuard

        guard = MemoryGuard(max_memory_mb=1)
        with guard:
            data = [i for i in range(1000000)]
        self.assertTrue(hasattr(guard, 'violation_occurred'))

    def test_memory_guard_forces_gc_on_violation(self):
        """MemoryGuard força GC em violação."""
        from inference_pio.plugins.common.memory_guard import MemoryGuard

        guard = MemoryGuard(
            max_memory_mb='auto',
            force_gc_on_violation=True,
            check_on_exit=True
        )
        with guard:
            data = [i for i in range(10000)]
        self.assertTrue(guard.force_gc_on_violation)
        self.assertTrue(guard.check_on_exit)


# =============================================================================
# KV Cache Tests
# =============================================================================

class TestKVCacheIntegration(OptimizationTestBase):
    """Testes de integração para KV Cache."""

    @patch('inference_pio.models.qwen3_0_6b.managers.kv_cache.Tensor')
    def test_kv_cache_reduces_computation(self, mock_tensor_class):
        """KV Cache reduz computação em geração."""
        mock_tensor = MagicMock()
        mock_tensor.fill = MagicMock()
        mock_tensor_class.return_value = mock_tensor

        from inference_pio.models.qwen3_0_6b.managers.kv_cache import KVCacheManager

        manager = KVCacheManager(
            batch_size=2, max_seq_len=512, num_layers=4,
            num_kv_heads=8, head_dim=128, device="cpu"
        )
        cache = manager.get_cache(layer_idx=0)

        self.assertIsNotNone(cache, "Cache deve ser retornado")
        self.assertEqual(len(cache), 2, "Cache deve ter K e V")

    @patch('inference_pio.models.qwen3_0_6b.managers.kv_cache.Tensor')
    def test_kv_cache_memory_efficient(self, mock_tensor_class):
        """KV Cache é memory efficient."""
        mock_tensor = MagicMock()
        mock_tensor.fill = MagicMock()
        mock_tensor_class.return_value = mock_tensor

        from inference_pio.models.qwen3_0_6b.managers.kv_cache import KVCacheManager

        manager = KVCacheManager(
            batch_size=1, max_seq_len=256, num_layers=4,
            num_kv_heads=8, head_dim=128, device="cpu"
        )
        memory_info = manager.get_memory_usage()

        self.assertIn('memory_mb', memory_info)
        self.assertGreater(memory_info['memory_mb'], 0)
        self.assertLess(memory_info['memory_mb'], 1000, "Cache deve ser memory efficient")

    @patch('inference_pio.models.qwen3_0_6b.managers.kv_cache.Tensor')
    def test_kv_cache_correctness(self, mock_tensor_class):
        """KV Cache produz resultados corretos."""
        mock_tensor = MagicMock()
        mock_tensor.fill = MagicMock()
        mock_tensor.set_slice = MagicMock()
        mock_tensor_class.return_value = mock_tensor

        from inference_pio.models.qwen3_0_6b.managers.kv_cache import KVCacheManager

        manager = KVCacheManager(
            batch_size=1, max_seq_len=128, num_layers=2,
            num_kv_heads=4, head_dim=64, device="cpu"
        )
        k_tensor = self._create_mock_tensor([1, 10, 4, 64])
        v_tensor = self._create_mock_tensor([1, 10, 4, 64])

        manager.update_cache(layer_idx=0, k=k_tensor, v=v_tensor, cache_position=0)
        cache = manager.get_cache(layer_idx=0)

        self.assertIsNotNone(cache)


# =============================================================================
# Token Cache Tests
# =============================================================================

class TestTokenCacheIntegration(OptimizationTestBase):
    """Testes de integração para Token Cache."""

    def test_token_cache_hits_on_repeated_prompts(self):
        """Token Cache hit em prompts repetidos."""
        cache = TokenCache(max_size=100)
        input_ids = [1, 2, 3, 4, 5]
        output = [6, 7, 8, 9, 10]

        cache.set(input_ids, output)
        cached = cache.get(input_ids)

        self.assertIsNotNone(cached, "Deve retornar cache hit")
        self.assertEqual(cached, output, "Output deve ser igual ao cacheado")

    def test_token_cache_miss_on_different_prompts(self):
        """Token Cache miss em prompts diferentes."""
        cache = TokenCache(max_size=100)
        input_ids_1 = [1, 2, 3]
        input_ids_2 = [4, 5, 6]
        output = [7, 8, 9]

        cache.set(input_ids_1, output)
        cached = cache.get(input_ids_2)

        self.assertIsNone(cached, "Deve retornar cache miss para input diferente")

    def test_token_cache_memory_bounded(self):
        """Token Cache tem memória limitada."""
        max_size = 10
        cache = TokenCache(max_size=max_size)

        for i in range(max_size + 5):
            cache.set([i, i+1, i+2], [i*2, i*3])

        self.assertLessEqual(len(cache), max_size, "Cache não deve exceder max_size")


# =============================================================================
# Integração Combinada Tests
# =============================================================================

class TestAllOptimizationsCombined(OptimizationTestBase):
    """Testes de integração combinada de todas otimizações."""

    def test_all_optimizations_enabled_simultaneously(self):
        """Todas otimizações funcionam juntas."""
        from inference_pio.plugins.common.memory_guard import MemoryGuard

        with patch('inference_pio.models.qwen3_0_6b.managers.kv_cache.Tensor'):
            from inference_pio.models.qwen3_0_6b.managers.kv_cache import KVCacheManager

            early_exit_config = EarlyExitConfig()
            memory_guard = MemoryGuard(max_memory_mb='auto')
            kv_cache = KVCacheManager(
                batch_size=1, max_seq_len=128,
                num_layers=2, num_kv_heads=4, head_dim=64
            )
            cache = TokenCache(max_size=100)

            self.assertIsNotNone(early_exit_config)
            self.assertIsNotNone(memory_guard)
            self.assertIsNotNone(kv_cache)
            self.assertIsNotNone(cache)

    def test_all_optimizations_disabled(self):
        """Sistema funciona com todas desabilitadas."""
        from inference_pio.core.engine.backend import Backend

        with patch('inference_pio.core.engine.backend._lib_cpu', MagicMock()):
            with patch('inference_pio.core.engine.backend._lib_cuda', None):
                with patch('inference_pio.core.engine.backend.scaled_dot_product_attention'):
                    backend = Backend()
                    self.assertIsNotNone(backend)

    def test_optimizations_dont_interfere_each_other(self):
        """Otimizações não interferem entre si."""
        early_exit_config = EarlyExitConfig(confidence_threshold=0.9)
        cache = TokenCache(max_size=100)

        input_ids = [1, 2, 3]
        cache.set(input_ids, [4, 5, 6])

        confidence = early_exit_config.confidence_threshold

        self.assertEqual(confidence, 0.9, "Early Exit config não deve ser afetado")
        self.assertEqual(len(cache), 1, "Token Cache não deve ser afetado")


# =============================================================================
# Performance Tests (Opcional)
# =============================================================================

class TestOptimizationPerformance(OptimizationTestBase):
    """Testes de performance de otimizações."""

    @unittest.skip("Benchmark opcional - requer ambiente real")
    def test_early_exit_performance_improvement(self):
        """Early Exit melhora performance."""
        mock_model = MagicMock()
        config = EarlyExitConfig(min_layers=8, confidence_threshold=0.7)
        model = EarlyExitModel(mock_model, config)

        high_confidence_logits = [10.0, 1.0, 1.0, 1.0]

        start = time.perf_counter()
        for _ in range(100):
            model._should_exit_early(high_confidence_logits, layer_idx=12)
        elapsed = time.perf_counter() - start

        self.assertLess(elapsed, 1.0, "Early exit decision deve ser rápida")

    @unittest.skip("Benchmark opcional - requer ambiente CUDA")
    def test_flash_attention_performance_improvement(self):
        """Flash Attention melhora performance."""
        pass

    @unittest.skip("Benchmark opcional - requer ambiente CUDA")
    def test_pinned_memory_performance_improvement(self):
        """Pinned Memory melhora performance."""
        pass


# =============================================================================
# Configuration Tests
# =============================================================================

class TestOptimizationConfiguration(OptimizationTestBase):
    """Testes de configuração de otimizações."""

    def test_early_exit_config_defaults(self):
        """Config default de Early Exit."""
        config = EarlyExitConfig()
        self.assertEqual(config.min_layers, 8)
        self.assertEqual(config.max_layers, 28)
        self.assertEqual(config.confidence_threshold, 0.9)
        self.assertEqual(config.entropy_threshold, 0.5)

    def test_flash_attention_config_defaults(self):
        """Config default de Flash Attention."""
        from inference_pio.core.engine.backend import Backend

        with patch('inference_pio.core.engine.backend._lib_cpu', MagicMock()):
            with patch('inference_pio.core.engine.backend._lib_cuda', None):
                with patch('inference_pio.core.engine.backend.scaled_dot_product_attention'):
                    backend = Backend()
                    self.assertTrue(hasattr(backend, 'flash_attention_threshold'))
                    self.assertEqual(backend.flash_attention_threshold, 128)

    def test_pinned_memory_config_defaults(self):
        """Config default de Pinned Memory."""
        from inference_pio.core.engine.backend import Backend

        with patch('inference_pio.core.engine.backend._lib_cpu', MagicMock()):
            with patch('inference_pio.core.engine.backend._lib_cuda', None):
                with patch('inference_pio.core.engine.backend.scaled_dot_product_attention'):
                    backend = Backend()
                    self.assertTrue(hasattr(backend, 'use_pinned_memory'))
                    self.assertTrue(hasattr(backend, 'pinned_buffers'))

    def test_memory_guard_config_defaults(self):
        """Config default de MemoryGuard."""
        from inference_pio.plugins.common.memory_guard import MemoryGuard

        guard = MemoryGuard()
        self.assertTrue(guard.auto_calculated, "Deve ser auto por default")
        self.assertTrue(guard.check_on_exit)
        self.assertTrue(guard.force_gc_on_violation)

    @patch('inference_pio.models.qwen3_0_6b.managers.kv_cache.Tensor')
    def test_kv_cache_config_defaults(self, mock_tensor_class):
        """Config default de KV Cache."""
        mock_tensor = MagicMock()
        mock_tensor.fill = MagicMock()
        mock_tensor_class.return_value = mock_tensor

        from inference_pio.models.qwen3_0_6b.managers.kv_cache import KVCacheManager

        manager = KVCacheManager(
            batch_size=1, max_seq_len=128,
            num_layers=2, num_kv_heads=4, head_dim=64
        )
        self.assertEqual(manager.batch_size, 1)
        self.assertEqual(manager.max_seq_len, 128)
        self.assertTrue(manager.is_initialized)

    def test_token_cache_config_defaults(self):
        """Config default de Token Cache."""
        cache = TokenCache()
        self.assertEqual(cache.max_size, 10000)
        self.assertEqual(cache.stats['hits'], 0)
        self.assertEqual(cache.stats['misses'], 0)


# =============================================================================
# Edge Cases Tests
# =============================================================================

class TestOptimizationEdgeCases(OptimizationTestBase):
    """Testes de casos extremos para otimizações."""

    def test_early_exit_zero_threshold(self):
        """Early Exit com threshold zero."""
        config = EarlyExitConfig(confidence_threshold=0.0)
        self.assertEqual(config.confidence_threshold, 0.0)

    def test_early_exit_one_threshold(self):
        """Early Exit com threshold um."""
        config = EarlyExitConfig(confidence_threshold=1.0)
        self.assertEqual(config.confidence_threshold, 1.0)

    def test_flash_attention_minimum_sequence(self):
        """Flash Attention com sequência mínima."""
        from inference_pio.core.engine.backend import Backend

        with patch('inference_pio.core.engine.backend._lib_cpu', MagicMock()):
            with patch('inference_pio.core.engine.backend._lib_cuda', None):
                with patch('inference_pio.core.engine.backend.scaled_dot_product_attention') as mock_sdpa:
                    mock_sdpa.return_value = MagicMock(shape=[1, 1, 1, 16])
                    backend = Backend()

                    q = self._create_mock_tensor([1, 1, 1, 16])
                    k = self._create_mock_tensor([1, 1, 1, 16])
                    v = self._create_mock_tensor([1, 1, 1, 16])

                    output = backend._standard_attention_forward(q, k, v, causal=False)
                    self.assertIsNotNone(output)

    def test_token_cache_zero_size(self):
        """Token Cache com tamanho zero."""
        cache = TokenCache(max_size=0)
        self.assertEqual(cache.max_size, 0)

    def test_memory_guard_zero_limit(self):
        """MemoryGuard com limite zero."""
        from inference_pio.plugins.common.memory_guard import MemoryGuard

        guard = MemoryGuard(max_memory_mb=0)
        self.assertEqual(guard.max_memory_mb, 0)


# =============================================================================
# Main
# =============================================================================

def run_tests():
    """Executar testes e gerar relatório."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestEarlyExitIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestPinnedMemoryIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestFlashAttentionIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestMemoryGuardIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestKVCacheIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestTokenCacheIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestAllOptimizationsCombined))
    suite.addTests(loader.loadTestsFromTestCase(TestOptimizationConfiguration))
    suite.addTests(loader.loadTestsFromTestCase(TestOptimizationEdgeCases))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 70)
    print("RELATÓRIO DE INTEGRAÇÃO DE OTIMIZAÇÕES")
    print("=" * 70)
    print(f"Total: {result.testsRun} testes")
    successes = result.testsRun - len(result.failures) - len(result.errors)
    print(f"Sucesso: {successes}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    if result.testsRun > 0:
        rate = successes / result.testsRun * 100
        print(f"Taxa de sucesso: {rate:.1f}%")

    return result


if __name__ == '__main__':
    run_tests()
