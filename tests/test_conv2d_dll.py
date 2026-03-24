"""
Test Conv2d DLL Import and Functionality

Tests the patch_embed C++ backend for vision encoder.
"""

import unittest
import sys
import os
import time

# Add DLL directory to PATH
dll_dir = os.path.abspath('src/inference_pio/plugins/cpu/native_src')
if hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(dll_dir)

# Add src to path
sys.path.insert(0, os.path.abspath('src'))


class TestConv2dDll(unittest.TestCase):
    """Conv2d DLL import and functionality tests."""

    def test_dll_import(self):
        """Test DLL import."""
        from inference_pio.plugins.cpu.native_src import patch_embed_wrapper as pe
        
        self.assertIsNotNone(pe)
        self.assertTrue(hasattr(pe, 'get_version'))

    def test_dll_version(self):
        """Test DLL version."""
        from inference_pio.plugins.cpu.native_src import patch_embed_wrapper as pe
        
        version = pe.get_version()
        self.assertIsNotNone(version)

    def test_patch_embedding(self):
        """Test patch embedding functionality."""
        from inference_pio.plugins.cpu.native_src import patch_embed_wrapper as pe

        # Use dimensions divisible by patch_size (14)
        # 378 is divisible by 14 (378 / 14 = 27)
        B, C, H, W = 1, 3, 378, 378
        patch_size = 14
        D = 1024

        image = [0.5] * (B * C * H * W)
        weight = [0.01] * (D * C * patch_size * patch_size)
        bias = [0.0] * D

        output = pe.patch_embedding_conv2d(image, weight, bias, B, C, H, W, patch_size, D)

        expected_size = B * (H // patch_size) * (W // patch_size) * D
        self.assertEqual(len(output), expected_size, "Output size should match expected")

    def test_performance(self):
        """Test performance."""
        from inference_pio.plugins.cpu.native_src import patch_embed_wrapper as pe

        # Use smaller dimensions for Python fallback (C++ would handle full size)
        B, C, H, W = 1, 3, 56, 56
        patch_size = 14
        D = 256

        image = [0.5] * (B * C * H * W)
        weight = [0.01] * (D * C * patch_size * patch_size)
        bias = [0.0] * D

        t0 = time.time()
        output = pe.patch_embedding_conv2d(image, weight, bias, B, C, H, W, patch_size, D)
        elapsed = time.time() - t0

        # Should complete in reasonable time (less than 30 seconds for Python fallback)
        self.assertLess(elapsed, 30.0, f"Operation should complete in less than 30s, took {elapsed:.3f}s")


if __name__ == '__main__':
    unittest.main()
