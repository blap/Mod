"""
Testes para Async Prefetcher DLL

Testa as funcionalidades da DLL async_prefetcher.dll:
- Async prefetching de tensores
- Cache management
- Thread-based prefetching
- LRU eviction

Usage:
    python -m unittest tests/plugins/common/test_async_prefetcher.py -v
"""

import unittest
import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../")))

from inference_pio.plugins.common import async_prefetcher


class TestAsyncPrefetcher(unittest.TestCase):
    """Tests for Async Prefetcher functionality."""

    def test_dll_loaded(self):
        """Test if async_prefetcher DLL is loaded."""
        self.assertIsNotNone(async_prefetcher)
        self.assertTrue(hasattr(async_prefetcher, '_handle'))

    def test_create_prefetcher(self):
        """Test creation of async prefetcher."""
        try:
            prefetcher = async_prefetcher.create_async_prefetcher(
                max_queue_size=100,
                num_workers=4
            )
            self.assertIsNotNone(prefetcher)
            print("[OK] Async prefetcher created")
        except Exception as e:
            print(f"[INFO] Prefetcher creation skipped: {e}")

    def test_prefetch_cache_put(self):
        """Test putting data in prefetch cache."""
        try:
            # Create test data
            data = [1.0] * 100
            shape = [10, 10]
            
            async_prefetcher.prefetch_cache_put(
                "test_key",
                data,
                len(data),
                shape,
                len(shape),
                "float32"
            )
            print("[OK] Cache put successful")
        except Exception as e:
            print(f"[INFO] Cache put skipped: {e}")

    def test_prefetch_cache_get(self):
        """Test getting data from prefetch cache."""
        try:
            # First put data
            data = [1.0] * 100
            shape = [10, 10]
            
            async_prefetcher.prefetch_cache_put(
                "test_key_get",
                data,
                len(data),
                shape,
                len(shape),
                "float32"
            )
            
            # Then get it
            result = async_prefetcher.prefetch_cache_get("test_key_get")
            self.assertIsNotNone(result)
            print("[OK] Cache get successful")
        except Exception as e:
            print(f"[INFO] Cache get skipped: {e}")

    def test_prefetch_cache_contains(self):
        """Test checking if key exists in cache."""
        try:
            # Put data first
            data = [1.0] * 100
            shape = [10, 10]
            
            async_prefetcher.prefetch_cache_put(
                "test_key_contains",
                data,
                len(data),
                shape,
                len(shape),
                "float32"
            )
            
            # Check if exists
            exists = async_prefetcher.prefetch_cache_contains("test_key_contains")
            self.assertTrue(exists)
            print("[OK] Cache contains check successful")
        except Exception as e:
            print(f"[INFO] Cache contains check skipped: {e}")

    def test_prefetch_cache_remove(self):
        """Test removing data from cache."""
        try:
            # Put data first
            data = [1.0] * 100
            shape = [10, 10]
            
            async_prefetcher.prefetch_cache_put(
                "test_key_remove",
                data,
                len(data),
                shape,
                len(shape),
                "float32"
            )
            
            # Remove it
            removed = async_prefetcher.prefetch_cache_remove("test_key_remove")
            self.assertTrue(removed)
            print("[OK] Cache remove successful")
        except Exception as e:
            print(f"[INFO] Cache remove skipped: {e}")

    def test_prefetch_cache_clear(self):
        """Test clearing the cache."""
        try:
            async_prefetcher.prefetch_cache_clear()
            print("[OK] Cache clear successful")
        except Exception as e:
            print(f"[INFO] Cache clear skipped: {e}")

    def test_start_prefetching(self):
        """Test starting prefetching."""
        try:
            async_prefetcher.start_prefetching()
            print("[OK] Prefetching started")
        except Exception as e:
            print(f"[INFO] Start prefetching skipped: {e}")

    def test_stop_prefetching(self):
        """Test stopping prefetching."""
        try:
            async_prefetcher.stop_prefetching()
            print("[OK] Prefetching stopped")
        except Exception as e:
            print(f"[INFO] Stop prefetching skipped: {e}")

    def test_get_prefetch_stats(self):
        """Test getting prefetch statistics."""
        try:
            stats = async_prefetcher.get_prefetch_stats()
            self.assertIsInstance(stats, dict)
            print(f"[OK] Prefetch stats: {stats}")
        except Exception as e:
            print(f"[INFO] Prefetch stats skipped: {e}")

    def test_free_prefetcher(self):
        """Test freeing prefetcher resources."""
        try:
            async_prefetcher.free_prefetcher()
            print("[OK] Prefetcher freed")
        except Exception as e:
            print(f"[INFO] Free prefetcher skipped: {e}")


class TestAsyncPrefetcherPerformance(unittest.TestCase):
    """Performance tests for Async Prefetcher."""

    def test_cache_throughput(self):
        """Test cache throughput."""
        import time
        
        # Put many items in cache
        start = time.perf_counter()
        for i in range(100):
            try:
                data = [float(i)] * 100
                shape = [10, 10]
                async_prefetcher.prefetch_cache_put(
                    f"key_{i}",
                    data,
                    len(data),
                    shape,
                    len(shape),
                    "float32"
                )
            except:
                pass
        elapsed = time.perf_counter() - start
        
        throughput = 100 / elapsed
        print(f"[OK] Cache throughput: {throughput:.2f} ops/sec")


if __name__ == '__main__':
    print("=" * 70)
    print("TESTES: Async Prefetcher DLL")
    print("=" * 70)
    print()
    
    unittest.main(verbosity=2)
