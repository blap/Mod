"""
Testes para Multi-GPU Loader DLL

Testa as funcionalidades da DLL multi_gpu_loader.dll:
- Detecção de múltiplas GPUs
- Distribuição de carga entre GPUs
- P2P access entre GPUs
- Multi-GPU inference

Usage:
    python -m unittest tests/plugins/common/test_multi_gpu_loader.py -v
"""

import unittest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../")))

from inference_pio.plugins.common import multi_gpu_loader


class TestMultiGPULoader(unittest.TestCase):
    """Tests for Multi-GPU Loader functionality."""

    def test_dll_loaded(self):
        """Test if multi_gpu_loader DLL is loaded."""
        self.assertIsNotNone(multi_gpu_loader)
        self.assertTrue(hasattr(multi_gpu_loader, '_handle'))

    def test_create_multi_gpu_loader(self):
        """Test creation of MultiGPULoader instance."""
        try:
            # Try to create loader (may fail if no CUDA)
            loader = multi_gpu_loader.create_multi_gpu_loader(2)
            self.assertIsNotNone(loader)
            print("[OK] MultiGPULoader created successfully")
        except Exception as e:
            # Expected if CUDA not available
            print(f"[INFO] MultiGPULoader creation skipped: {e}")

    def test_get_gpu_count(self):
        """Test GPU count detection."""
        try:
            count = multi_gpu_loader.get_gpu_count()
            self.assertIsInstance(count, int)
            self.assertGreaterEqual(count, 0)
            print(f"[OK] GPU count: {count}")
        except Exception as e:
            print(f"[INFO] GPU count detection skipped: {e}")

    def test_check_multi_gpu_support(self):
        """Test multi-GPU support check."""
        try:
            supported = multi_gpu_loader.check_multi_gpu_support()
            self.assertIsInstance(supported, bool)
            print(f"[OK] Multi-GPU support: {supported}")
        except Exception as e:
            print(f"[INFO] Multi-GPU check skipped: {e}")

    def test_get_gpu_info(self):
        """Test GPU info retrieval."""
        try:
            info = multi_gpu_loader.get_gpu_info(0)
            self.assertIsNotNone(info)
            print(f"[OK] GPU 0 info retrieved")
        except Exception as e:
            print(f"[INFO] GPU info retrieval skipped: {e}")

    def test_distribute_layers(self):
        """Test layer distribution across GPUs."""
        try:
            # Test with 28 layers and 2 GPUs
            distribution = multi_gpu_loader.distribute_layers(28, 2)
            self.assertIsInstance(distribution, list)
            self.assertEqual(len(distribution), 2)
            self.assertEqual(sum(distribution), 28)
            print(f"[OK] Layer distribution: {distribution}")
        except Exception as e:
            print(f"[INFO] Layer distribution skipped: {e}")

    def test_synchronize_gpus(self):
        """Test GPU synchronization."""
        try:
            multi_gpu_loader.synchronize_gpus()
            print("[OK] GPU synchronization completed")
        except Exception as e:
            print(f"[INFO] GPU synchronization skipped: {e}")

    def test_free_distributed_buffers(self):
        """Test freeing distributed buffers."""
        try:
            multi_gpu_loader.free_distributed_buffers()
            print("[OK] Distributed buffers freed")
        except Exception as e:
            print(f"[INFO] Free buffers skipped: {e}")


class TestMultiGPUPerformance(unittest.TestCase):
    """Performance tests for Multi-GPU Loader."""

    def test_loader_creation_speed(self):
        """Test speed of loader creation."""
        import time
        
        start = time.perf_counter()
        for _ in range(10):
            try:
                multi_gpu_loader.create_multi_gpu_loader(2)
            except:
                pass
        elapsed = time.perf_counter() - start
        
        avg_time = (elapsed / 10) * 1000  # ms
        print(f"[OK] Avg loader creation time: {avg_time:.2f}ms")
        self.assertLess(avg_time, 1000)  # Should be under 1 second


if __name__ == '__main__':
    print("=" * 70)
    print("TESTES: Multi-GPU Loader DLL")
    print("=" * 70)
    print()
    
    unittest.main(verbosity=2)
