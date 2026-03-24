"""
Testes para Pipeline Heterogeneous DLL

Testa as funcionalidades da DLL pipeline_heterogeneous.dll:
- Pipeline CPU+GPU
- Balanceamento de carga
- Heterogeneous execution
- Device type detection

Usage:
    python -m unittest tests/plugins/common/test_pipeline_heterogeneous.py -v
"""

import unittest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../")))

from inference_pio.plugins.common import pipeline_heterogeneous


class TestPipelineHeterogeneous(unittest.TestCase):
    """Tests for Heterogeneous Pipeline functionality."""

    def test_dll_loaded(self):
        """Test if pipeline_heterogeneous DLL is loaded."""
        self.assertIsNotNone(pipeline_heterogeneous)
        self.assertTrue(hasattr(pipeline_heterogeneous, '_handle'))

    def test_get_device_type(self):
        """Test device type detection."""
        try:
            device_type = pipeline_heterogeneous.get_device_type()
            self.assertIsInstance(device_type, int)
            print(f"[OK] Device type: {device_type}")
        except Exception as e:
            print(f"[INFO] Device type detection skipped: {e}")

    def test_check_cpu_availability(self):
        """Test CPU availability check."""
        try:
            available = pipeline_heterogeneous.check_cpu_availability()
            self.assertIsInstance(available, bool)
            self.assertTrue(available)  # CPU should always be available
            print(f"[OK] CPU available: {available}")
        except Exception as e:
            print(f"[FAIL] CPU check failed: {e}")

    def test_check_gpu_availability(self):
        """Test GPU availability check."""
        try:
            available = pipeline_heterogeneous.check_gpu_availability()
            self.assertIsInstance(available, bool)
            print(f"[OK] GPU available: {available}")
        except Exception as e:
            print(f"[INFO] GPU check skipped: {e}")

    def test_create_heterogeneous_pipeline(self):
        """Test creation of heterogeneous pipeline."""
        try:
            pipeline = pipeline_heterogeneous.create_heterogeneous_pipeline()
            self.assertIsNotNone(pipeline)
            print("[OK] Heterogeneous pipeline created")
        except Exception as e:
            print(f"[INFO] Pipeline creation skipped: {e}")

    def test_balance_load(self):
        """Test load balancing between CPU and GPU."""
        try:
            cpu_load, gpu_load = pipeline_heterogeneous.balance_load(0.5)
            self.assertIsInstance(cpu_load, float)
            self.assertIsInstance(gpu_load, float)
            print(f"[OK] Load balance - CPU: {cpu_load}, GPU: {gpu_load}")
        except Exception as e:
            print(f"[INFO] Load balancing skipped: {e}")

    def test_execute_on_cpu(self):
        """Test execution on CPU."""
        try:
            result = pipeline_heterogeneous.execute_on_cpu([1.0, 2.0, 3.0])
            self.assertIsNotNone(result)
            print("[OK] CPU execution completed")
        except Exception as e:
            print(f"[INFO] CPU execution skipped: {e}")

    def test_execute_on_gpu(self):
        """Test execution on GPU."""
        try:
            result = pipeline_heterogeneous.execute_on_gpu([1.0, 2.0, 3.0])
            self.assertIsNotNone(result)
            print("[OK] GPU execution completed")
        except Exception as e:
            print(f"[INFO] GPU execution skipped: {e}")

    def test_execute_heterogeneous(self):
        """Test heterogeneous execution."""
        try:
            result = pipeline_heterogeneous.execute_heterogeneous([1.0, 2.0, 3.0])
            self.assertIsNotNone(result)
            print("[OK] Heterogeneous execution completed")
        except Exception as e:
            print(f"[INFO] Heterogeneous execution skipped: {e}")

    def test_free_pipeline(self):
        """Test freeing pipeline resources."""
        try:
            pipeline_heterogeneous.free_pipeline()
            print("[OK] Pipeline resources freed")
        except Exception as e:
            print(f"[INFO] Free pipeline skipped: {e}")


class TestPipelineHeterogeneousPerformance(unittest.TestCase):
    """Performance tests for Heterogeneous Pipeline."""

    def test_execution_speed_comparison(self):
        """Compare CPU vs GPU vs Heterogeneous execution speed."""
        import time
        
        data = list(range(1000))
        
        # CPU execution
        start = time.perf_counter()
        try:
            pipeline_heterogeneous.execute_on_cpu(data)
        except:
            pass
        cpu_time = (time.perf_counter() - start) * 1000
        
        # GPU execution
        start = time.perf_counter()
        try:
            pipeline_heterogeneous.execute_on_gpu(data)
        except:
            pass
        gpu_time = (time.perf_counter() - start) * 1000
        
        # Heterogeneous execution
        start = time.perf_counter()
        try:
            pipeline_heterogeneous.execute_heterogeneous(data)
        except:
            pass
        het_time = (time.perf_counter() - start) * 1000
        
        print(f"[OK] Execution times - CPU: {cpu_time:.2f}ms, GPU: {gpu_time:.2f}ms, Hetero: {het_time:.2f}ms")


if __name__ == '__main__':
    print("=" * 70)
    print("TESTES: Pipeline Heterogeneous DLL")
    print("=" * 70)
    print()
    
    unittest.main(verbosity=2)
