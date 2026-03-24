#!/usr/bin/env python3
"""
Teste Final - Qwen3-VL-2B Integration

Testa:
1. Tensor wrapper
2. Tokenizer
3. Forward pass completo (28 camadas)
4. Geração de texto
5. Benchmark de performance
"""

import unittest
import os
import sys
import time
import ctypes
from datetime import datetime

sys.path.insert(0, os.path.abspath('.'))


class TestConv2d(unittest.TestCase):
    """Conv2d tests."""

    def test_basic_conv2d(self):
        """Test 1: Basic Conv2d forward pass."""
        from inference_pio.plugins.cpu.native_src import conv2d_wrapper as conv2d

        # Test basic Conv2d
        B, C, H, W = 1, 3, 32, 32
        kernel_size = 3
        out_channels = 8
        stride = 1
        padding = 1

        input_data = [0.5] * (B * C * H * W)
        weight = [0.01] * (out_channels * C * kernel_size * kernel_size)
        bias = [0.0] * out_channels

        output = conv2d.conv2d_forward(input_data, weight, bias, B, C, H, W,
                                        out_channels, kernel_size, stride=stride, padding=padding)

        expected_h = (H + 2 * padding - kernel_size) // stride + 1
        expected_w = (W + 2 * padding - kernel_size) // stride + 1
        expected_size = B * out_channels * expected_h * expected_w

        self.assertEqual(len(output), expected_size)

    def test_patch_embedding(self):
        """Test 2: Patch embedding (stride = kernel_size)."""
        from inference_pio.plugins.cpu.native_src import conv2d_wrapper as conv2d

        # Use dimensions divisible by patch_size (14)
        # 378 is divisible by 14 (378 / 14 = 27)
        B, C, H, W = 1, 3, 378, 378
        patch_size = 14
        D = 1024

        image = [0.5] * (B * C * H * W)
        weight = [0.01] * (D * C * patch_size * patch_size)
        bias = [0.0] * D

        output = conv2d.patch_embedding_conv2d(image, weight, bias, B, C, H, W, patch_size, D)

        expected_size = B * (H // patch_size) * (W // patch_size) * D
        self.assertEqual(len(output), expected_size)

    def test_depthwise_conv2d(self):
        """Test 3: Depthwise Conv2d."""
        from inference_pio.plugins.cpu.native_src import conv2d_wrapper as conv2d
        
        B, C, H, W = 1, 8, 32, 32
        kernel_size = 3
        
        input_data = [0.5] * (B * C * H * W)
        weight = [0.01] * (C * kernel_size * kernel_size)
        bias = [0.0] * C
        
        output = conv2d.depthwise_conv2d_forward(input_data, weight, bias, B, C, H, W, kernel_size, stride=1, padding=1)
        
        self.assertIsNotNone(output)

    def test_pointwise_conv2d(self):
        """Test 4: Pointwise Conv2d (1x1 kernel)."""
        from inference_pio.plugins.cpu.native_src import conv2d_wrapper as conv2d
        
        B, C, H, W = 1, 8, 32, 32
        out_channels = 16
        
        input_data = [0.5] * (B * C * H * W)
        weight = [0.01] * (out_channels * C * 1 * 1)
        bias = [0.0] * out_channels
        
        output = conv2d.pointwise_conv2d_forward(input_data, weight, bias, B, C, H, W, out_channels)
        
        self.assertIsNotNone(output)

    def test_performance(self):
        """Test 5: Performance comparison."""
        from inference_pio.plugins.cpu.native_src import conv2d_wrapper as conv2d
        
        B, C, H, W = 1, 3, 64, 64
        kernel_size = 3
        out_channels = 16
        
        input_data = [0.5] * (B * C * H * W)
        weight = [0.01] * (out_channels * C * kernel_size * kernel_size)
        bias = [0.0] * out_channels
        
        start = time.time()
        output = conv2d.conv2d_forward(input_data, weight, bias, B, C, H, W, 
                                        out_channels, kernel_size, stride=1, padding=1)
        elapsed = time.time() - start
        
        self.assertLess(elapsed, 5.0, f"Conv2d should complete in less than 5s, took {elapsed:.3f}s")


if __name__ == '__main__':
    unittest.main()
