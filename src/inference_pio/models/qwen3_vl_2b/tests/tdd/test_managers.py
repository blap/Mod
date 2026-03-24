"""
TDD Tests for Qwen3-VL-2B Managers

Tests for internal managers:
- KVCacheManager - cache funciona corretamente
- TokenCache - cache de tokens
- MemoryManager - gerenciamento de memória
- Edge cases (memória cheia, cleanup)

Following TDD: tests first, implementation later.
"""

import unittest
from typing import List, Optional


class TestKVCacheManager(unittest.TestCase):
    """Tests for KVCacheManager class."""

    def test_should_create_kv_cache_manager(self):
        """Should create KV cache manager."""
        # Arrange & Act
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        cache_mgr = KVCacheManager(
            max_batch=1,
            max_seq=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
        )

        # Assert
        self.assertIsNotNone(cache_mgr)
        self.assertEqual(cache_mgr.max_seq, 512)

    def test_should_init_cache(self):
        """Should initialize cache."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        cache_mgr = KVCacheManager(max_batch=1, max_seq=128)

        # Act
        cache_mgr.init_cache()

        # Assert
        self.assertIsNotNone(cache_mgr.k_cache)
        self.assertIsNotNone(cache_mgr.v_cache)
        self.assertEqual(cache_mgr.seq_len, 0)

    def test_should_update_cache(self):
        """Should update cache with new K/V."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        cache_mgr = KVCacheManager(max_batch=1, max_seq=128, num_heads=8, head_dim=64)
        cache_mgr.init_cache()

        # Create K/V tensors
        k = Tensor([1, 10, 8, 64])
        k.load([0.01] * (1 * 10 * 8 * 64))
        v = Tensor([1, 10, 8, 64])
        v.load([0.01] * (1 * 10 * 8 * 64))

        # Act
        cache_mgr.update(k, v, start_pos=0)

        # Assert
        self.assertEqual(cache_mgr.seq_len, 10)

    def test_should_get_cache(self):
        """Should get cache."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        cache_mgr = KVCacheManager(max_batch=1, max_seq=128, num_heads=8, head_dim=64)
        cache_mgr.init_cache()

        # Create and update with K/V
        k = Tensor([1, 10, 8, 64])
        k.load([0.01] * (1 * 10 * 8 * 64))
        v = Tensor([1, 10, 8, 64])
        v.load([0.01] * (1 * 10 * 8 * 64))
        cache_mgr.update(k, v, start_pos=0)

        # Act
        k_cache, v_cache = cache_mgr.get(end_pos=10)

        # Assert
        self.assertIsNotNone(k_cache)
        self.assertIsNotNone(v_cache)

    def test_should_reset_cache(self):
        """Should reset cache for new generation."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        cache_mgr = KVCacheManager(max_batch=1, max_seq=128, num_heads=8, head_dim=64)
        cache_mgr.init_cache()

        # Update cache
        k = Tensor([1, 10, 8, 64])
        k.load([0.01] * (1 * 10 * 8 * 64))
        v = Tensor([1, 10, 8, 64])
        v.load([0.01] * (1 * 10 * 8 * 64))
        cache_mgr.update(k, v, start_pos=0)

        # Act
        cache_mgr.reset()

        # Assert
        self.assertEqual(cache_mgr.seq_len, 0)

    def test_should_handle_multiple_updates(self):
        """Should handle multiple cache updates."""
        # Arrange
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        cache_mgr = KVCacheManager(max_batch=1, max_seq=128, num_heads=8, head_dim=64)
        cache_mgr.init_cache()

        # Act - Multiple updates
        for i in range(5):
            k = Tensor([1, 10, 8, 64])
            k.load([0.01 * (i + 1)] * (1 * 10 * 8 * 64))
            v = Tensor([1, 10, 8, 64])
            v.load([0.01 * (i + 1)] * (1 * 10 * 8 * 64))
            cache_mgr.update(k, v, start_pos=i * 10)

        # Assert
        self.assertEqual(cache_mgr.seq_len, 50)

    def test_should_get_singleton(self):
        """Should get singleton KV cache manager."""
        # Arrange & Act
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import get_kv_cache_manager

        cache_mgr1 = get_kv_cache_manager()
        cache_mgr2 = get_kv_cache_manager()

        # Assert
        self.assertIsNotNone(cache_mgr1)
        self.assertIs(cache_mgr1, cache_mgr2)  # Same instance


class TestTokenCache(unittest.TestCase):
    """Tests for TokenCache class."""

    def test_should_create_token_cache(self):
        """Should create token cache."""
        # Arrange & Act
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        cache = TokenCache(max_size=1000)

        # Assert
        self.assertIsNotNone(cache)
        self.assertEqual(cache.max_size, 1000)

    def test_should_set_and_get_cache(self):
        """Should set and get from cache."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        cache = TokenCache(max_size=100)
        input_ids = [1, 2, 3, 4, 5]
        output = [6.0, 7.0, 8.0]

        # Act
        cache.set(input_ids, output)
        cached = cache.get(input_ids)

        # Assert
        self.assertIsNotNone(cached)
        self.assertEqual(cached, output)

    def test_should_cache_miss(self):
        """Should return None for cache miss."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        cache = TokenCache(max_size=100)
        input_ids = [1, 2, 3]

        # Act
        cached = cache.get(input_ids)

        # Assert
        self.assertIsNone(cached)

    def test_should_evict_oldest_when_full(self):
        """Should evict oldest entry when cache is full."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        cache = TokenCache(max_size=3)

        # Act - Fill cache
        cache.set([1], [1.0])
        cache.set([2], [2.0])
        cache.set([3], [3.0])

        # Add one more (should evict [1])
        cache.set([4], [4.0])

        # Assert
        cached1 = cache.get([1])  # Should be evicted
        cached4 = cache.get([4])  # Should exist
        self.assertIsNone(cached1)
        self.assertIsNotNone(cached4)

    def test_should_track_statistics(self):
        """Should track cache statistics."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        cache = TokenCache(max_size=100)

        # Act
        cache.set([1], [1.0])
        cache.get([1])  # Hit
        cache.get([2])  # Miss
        cache.get([1])  # Hit

        stats = cache.get_stats()

        # Assert
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 1)
        self.assertGreater(stats["hit_rate"], 0.5)
        self.assertEqual(stats["size"], 1)

    def test_should_handle_empty_input(self):
        """Should handle empty input."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        cache = TokenCache(max_size=100)
        input_ids = []
        output = []

        # Act
        cache.set(input_ids, output)
        cached = cache.get(input_ids)

        # Assert
        self.assertIsNotNone(cached)

    def test_should_clear_cache(self):
        """Should clear cache."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        cache = TokenCache(max_size=100)
        cache.set([1], [1.0])
        cache.set([2], [2.0])

        # Act
        cache.clear()

        # Assert
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.get_stats()["size"], 0)


class TestPrefixCache(unittest.TestCase):
    """Tests for PrefixCache class."""

    def test_should_create_prefix_cache(self):
        """Should create prefix cache."""
        # Arrange & Act
        from inference_pio.models.qwen3_vl_2b.token_cache import PrefixCache

        cache = PrefixCache(max_size=100)

        # Assert
        self.assertIsNotNone(cache)

    def test_should_add_and_get_prefix(self):
        """Should add and get prefix."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import PrefixCache

        cache = PrefixCache(max_size=100)
        prefix = [1, 2, 3]
        hidden_states = [0.1, 0.2, 0.3]

        # Act
        cache.add_prefix(prefix, hidden_states)
        cached = cache.get_prefix(prefix)

        # Assert
        self.assertIsNotNone(cached)
        self.assertEqual(cached, hidden_states)

    def test_should_find_longest_prefix(self):
        """Should find longest matching prefix."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import PrefixCache

        cache = PrefixCache(max_size=100)
        cache.add_prefix([1, 2, 3], [0.1, 0.2, 0.3])
        cache.add_prefix([1, 2, 3, 4, 5], [0.4, 0.5, 0.6])

        # Act
        length, hidden = cache.find_longest_prefix([1, 2, 3, 4, 5, 6])

        # Assert
        self.assertEqual(length, 5)
        self.assertIsNotNone(hidden)

    def test_should_prefix_cache_miss(self):
        """Should return None for prefix miss."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.token_cache import PrefixCache

        cache = PrefixCache(max_size=100)

        # Act
        cached = cache.get_prefix([1, 2, 3])

        # Assert
        self.assertIsNone(cached)


class TestMemoryManager(unittest.TestCase):
    """Tests for MemoryManager class."""

    def test_should_create_memory_manager(self):
        """Should create memory manager."""
        # Arrange & Act
        from inference_pio.models.qwen3_vl_2b.utils.memory_manager_minimal import MemoryManager

        mgr = MemoryManager(max_memory_mb=1024)

        # Assert
        self.assertIsNotNone(mgr)
        self.assertEqual(mgr.max_memory_mb, 1024)

    def test_should_track_memory_usage(self):
        """Should track memory usage."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.utils.memory_manager_minimal import MemoryManager

        mgr = MemoryManager(max_memory_mb=1024)

        # Act & Assert
        stats = mgr.get_stats()
        self.assertIsNotNone(stats)
        self.assertIn("current_mb", stats)
        self.assertIn("available_mb", stats)
        self.assertIn("limit_mb", stats)

    def test_should_cleanup_memory(self):
        """Should cleanup memory."""
        # Arrange
        from inference_pio.models.qwen3_vl_2b.utils.memory_manager_minimal import MemoryManager

        mgr = MemoryManager(max_memory_mb=1024)

        # Act
        mgr.cleanup()

        # Assert - Should not raise
        self.assertTrue(True)


class TestCachedGenerator(unittest.TestCase):
    """Tests for CachedGenerator class."""

    def test_should_create_cached_generator(self):
        """Should create cached generator."""
        # Arrange
        from inference_pio.core.engine.backend import Module, Tensor
        from inference_pio.models.qwen3_vl_2b.token_cache import CachedGenerator

        # Mock model
        class MockModel(Module):
            def generate_with_cache(self, input_ids, max_new_tokens=100, **kwargs):
                # Return mock output
                output = Tensor([1, max_new_tokens])
                output.load([float(i) for i in range(max_new_tokens)])
                return output

        model = MockModel()

        # Act
        cached_gen = CachedGenerator(model, cache_size=100)

        # Assert
        self.assertIsNotNone(cached_gen)

    def test_should_cache_generation(self):
        """Should cache generation results."""
        # Arrange
        from inference_pio.core.engine.backend import Module, Tensor
        from inference_pio.models.qwen3_vl_2b.token_cache import CachedGenerator

        class MockModel(Module):
            def __init__(self):
                super().__init__()
                self.call_count = 0

            def generate_with_cache(self, input_ids, max_new_tokens=10, **kwargs):
                self.call_count += 1
                output = Tensor([1, max_new_tokens])
                output.load([float(i) for i in range(max_new_tokens)])
                return output

        model = MockModel()
        cached_gen = CachedGenerator(model, cache_size=100)
        input_ids = [1, 2, 3, 4, 5]

        # Act - First call (cache miss)
        output1 = cached_gen.generate(input_ids, max_new_tokens=10)

        # Second call (cache hit)
        output2 = cached_gen.generate(input_ids, max_new_tokens=10)

        # Assert
        self.assertEqual(model.call_count, 1)  # Only called once
        self.assertEqual(output1, output2)  # Same output

    def test_should_track_generation_stats(self):
        """Should track generation statistics."""
        # Arrange
        from inference_pio.core.engine.backend import Module, Tensor
        from inference_pio.models.qwen3_vl_2b.token_cache import CachedGenerator

        class MockModel(Module):
            def generate_with_cache(self, input_ids, max_new_tokens=10, **kwargs):
                output = Tensor([1, max_new_tokens])
                output.load([float(i) for i in range(max_new_tokens)])
                return output

        model = MockModel()
        cached_gen = CachedGenerator(model, cache_size=100)

        # Act
        cached_gen.generate([1, 2], max_new_tokens=5)
        cached_gen.generate([1, 2], max_new_tokens=5)  # Cache hit
        cached_gen.generate([3, 4], max_new_tokens=5)  # Cache miss

        stats = cached_gen.get_cache_stats()

        # Assert
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 2)


if __name__ == "__main__":
    unittest.main()
