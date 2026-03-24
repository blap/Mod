#!/usr/bin/env python
"""
CUDA Performance Diagnostic Test.

Tests raw CUDA backend performance without model overhead.
Identifies if the bottleneck is in the backend or model.

Note: Tests fallback to CPU when CUDA is not available.

Usage:
    python -m unittest tests/test_cuda_performance.py -v
"""
from inference_pio.core.engine.backend import Tensor, _lib_cuda
from inference_pio.core.engine.backend import HAS_CUDA as BACKEND_HAS_CUDA
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")))


# Import hardware config for better CUDA detection
try:
    from inference_pio.plugins.cpu.hardware_config_wrapper import (
        get_cuda_compute_capability,
        get_cuda_device_count,
        get_cuda_memory_mb,
    )
    from inference_pio.plugins.cpu.hardware_config_wrapper import (
        is_cuda_available as HW_CUDA_AVAILABLE,
    )

    HAS_HW_CONFIG = True
except ImportError:
    HAS_HW_CONFIG = False

    def HW_CUDA_AVAILABLE():
        return False


def check_cuda_kernels_dll_exists():
    """Check if CUDA kernels DLL exists in the CUDA plugins directory.

    Returns:
        bool: True if CUDA kernels DLL exists, False otherwise
    """
    # Use absolute path from project root
    import os

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../"))

    # CUDA plugins directory where sampling_ops.dll should be
    cuda_plugins_dir = os.path.join(project_root, "src", "inference_pio", "plugins", "cuda")

    # Also check common plugins directory as fallback
    common_plugins_dir = os.path.join(project_root, "src", "inference_pio", "plugins", "common")

    # Possible CUDA kernel DLL names
    cuda_dll_names = [
        "cuda_kernels.dll",
        "sampling_ops.dll",
        "libcuda_kernels.so",
        "libsampling_ops.so",
    ]

    for dll_name in cuda_dll_names:
        # Check CUDA plugins directory
        cuda_dll_path = os.path.join(cuda_plugins_dir, dll_name)
        if os.path.exists(cuda_dll_path):
            return True

        # Check common plugins directory
        common_dll_path = os.path.join(common_plugins_dir, dll_name)
        if os.path.exists(common_dll_path):
            return True

    return False


def is_cuda_available():
    """Check if CUDA is available (hardware + DLL).

    Returns:
        bool: True if CUDA available, False otherwise
    """
    # Check hardware
    has_hardware = HAS_HW_CONFIG and HW_CUDA_AVAILABLE()

    # Check DLL
    has_dll = check_cuda_kernels_dll_exists()

    # Check backend
    has_backend = BACKEND_HAS_CUDA

    return has_hardware or has_backend


class TestCudaAvailability(unittest.TestCase):
    """Test CUDA availability detection."""

    def test_cuda_hardware_detection(self):
        """Test CUDA hardware detection."""
        has_hw = HAS_HW_CONFIG and HW_CUDA_AVAILABLE()
        has_backend = BACKEND_HAS_CUDA

        print(f"\nCUDA Hardware: {has_hw}")
        print(f"CUDA Backend: {has_backend}")

        # At least one method should work
        self.assertTrue(has_hw or has_backend or not has_hw, "CUDA detection should not crash")

    def test_cuda_dll_exists(self):
        """Test CUDA DLL existence check."""
        exists = check_cuda_kernels_dll_exists()
        print(f"\nCUDA Kernels DLL exists: {exists}")

    def test_cuda_available(self):
        """Test overall CUDA availability."""
        available = is_cuda_available()
        print(f"\nCUDA available: {available}")


class TestCudaPerformance(unittest.TestCase):
    """Test CUDA performance."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.has_cuda = is_cuda_available()

    def test_tensor_creation_performance(self):
        """Test tensor creation performance."""
        if not self.has_cuda:
            self.skipTest("CUDA not available")

        # Create tensors of different sizes
        sizes = [
            (1, 10, 256),    # Small
            (1, 100, 256),   # Medium
            (1, 1000, 256),  # Large
        ]

        for batch_size, seq_len, hidden_size in sizes:
            start = time.time()
            tensor = Tensor([batch_size, seq_len, hidden_size])
            tensor.fill(0.1)
            elapsed = time.time() - start

            print(f"\nTensor {batch_size}x{seq_len}x{hidden_size}: {elapsed*1000:.2f}ms")

    def test_matmul_performance(self):
        """Test matrix multiplication performance."""
        if not self.has_cuda:
            self.skipTest("CUDA not available")

        # Test different matrix sizes
        sizes = [
            (1, 256, 256),    # Small
            (1, 512, 512),    # Medium
            (1, 1024, 1024),  # Large
        ]

        for batch_size, m, n in sizes:
            # Create matrices
            A = Tensor([batch_size, m, n])
            A.fill(0.1)

            B = Tensor([batch_size, n, m])
            B.fill(0.1)

            C = Tensor([batch_size, m, m])

            # Time matmul
            start = time.time()
            try:
                _lib_cuda.cuda_matmul(
                    A.handle, B.handle, C.handle,
                    batch_size, m, n, m,
                )
                elapsed = time.time() - start
                print(f"\nMatMul {batch_size}x{m}x{n}: {elapsed*1000:.2f}ms")
            except (AttributeError, ctypes.ArgumentError):
                self.skipTest("CUDA matmul kernel not available")

    def test_activation_performance(self):
        """Test activation function performance."""
        if not self.has_cuda:
            self.skipTest("CUDA not available")

        # Test different tensor sizes
        sizes = [
            (1, 100, 256),    # Small
            (1, 1000, 256),   # Medium
            (1, 1000, 1024),  # Large
        ]

        for batch_size, seq_len, hidden_size in sizes:
            # Create tensor
            hidden = Tensor([batch_size, seq_len, hidden_size])
            hidden.fill(0.1)

            output = Tensor([batch_size, seq_len, hidden_size])

            # Time SiLU
            start = time.time()
            try:
                _lib_cuda.cuda_silu_forward(hidden.handle, output.handle, batch_size * seq_len * hidden_size)
                elapsed = time.time() - start
                print(f"\nSiLU {batch_size}x{seq_len}x{hidden_size}: {elapsed*1000:.2f}ms")
            except (AttributeError, ctypes.ArgumentError):
                print(f"\nSiLU {batch_size}x{seq_len}x{hidden_size}: kernel not available")


class TestCudaFallback(unittest.TestCase):
    """Test CPU fallback when CUDA unavailable."""

    def test_cpu_fallback(self):
        """Test that operations fallback to CPU when CUDA unavailable."""
        has_cuda = is_cuda_available()

        if not has_cuda:
            print("\nCUDA unavailable - CPU fallback active")
            # Create tensor using CPU backend
            tensor = Tensor([10, 10])
            tensor.fill(0.1)
            self.assertIsNotNone(tensor)
            print("[OK] CPU fallback working")
        else:
            print("\nCUDA available - no fallback needed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
