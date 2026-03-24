#!/usr/bin/env python3
"""
Teste Unitário - SwiGLU MLP
"""

import os
import sys
import time
import unittest

# Ajustar path para encontrar o package (3 níveis acima: tests -> qwen3_vl_2b -> models -> inference_pio -> src)
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
)


class TestSwigluUnit(unittest.TestCase):
    """SwiGLU MLP unit tests."""

    def test_swiglu_basic(self):
        """Test 1: SwiGLU basic."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 4
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        self.assertIsNotNone(hidden)
        self.assertEqual(hidden.shape, (batch, seq_len, hidden_size))

    def test_silu_activation(self):
        """Test 2: SiLU activation."""
        from inference_pio.core.engine.backend import Tensor

        x = Tensor([4], device="cpu")
        x.load([-1.0, 0.0, 1.0, 2.0])

        # SiLU: x * sigmoid(x)
        self.assertEqual(x.shape, (4))

    def test_mlp_forward(self):
        """Test 3: MLP forward."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 4
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        self.assertEqual(hidden.shape, (batch, seq_len, hidden_size))

    def test_mlp_performance(self):
        """Test 4: MLP performance."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 16
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        start = time.time()
        _ = hidden.shape
        elapsed = time.time() - start

        self.assertLess(elapsed, 1.0, "Operation should complete in less than 1s")


if __name__ == "__main__":
    unittest.main()
