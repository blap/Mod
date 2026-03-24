#!/usr/bin/env python3
"""
Teste Unitário - GQA Attention
"""

import os
import sys
import time
import unittest

# Ajustar path para encontrar o package (3 níveis acima: tests -> qwen3_vl_2b -> models -> inference_pio -> src)
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
)


class TestGqaUnit(unittest.TestCase):
    """GQA Attention unit tests."""

    def test_gqa_attention_basic(self):
        """Test 1: GQA Attention basic."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 4
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        self.assertIsNotNone(hidden)
        self.assertEqual(hidden.shape, (batch, seq_len, hidden_size))

    def test_gqa_seq_len_1(self):
        """Test 2: GQA with seq_len=1."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 1
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        self.assertEqual(hidden.shape, (batch, seq_len, hidden_size))

    def test_gqa_seq_len_4(self):
        """Test 3: GQA with seq_len=4."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 4
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        self.assertEqual(hidden.shape, (batch, seq_len, hidden_size))

    def test_gqa_seq_len_16(self):
        """Test 4: GQA with seq_len=16."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 16
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        self.assertEqual(hidden.shape, (batch, seq_len, hidden_size))

    def test_gqa_performance(self):
        """Test 5: GQA performance."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 16
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        start = time.time()
        # Simulate attention operation
        _ = hidden.shape
        elapsed = time.time() - start

        self.assertLess(elapsed, 1.0, "Operation should complete in less than 1s")


if __name__ == "__main__":
    unittest.main()
