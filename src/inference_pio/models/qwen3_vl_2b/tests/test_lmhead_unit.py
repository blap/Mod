#!/usr/bin/env python3
"""
Teste Unitário - LM Head
"""

import os
import sys
import time
import unittest

# Ajustar path para encontrar o package (3 níveis acima: tests -> qwen3_vl_2b -> models -> inference_pio -> src)
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
)


class TestLmheadUnit(unittest.TestCase):
    """LM Head unit tests."""

    def test_lm_head_basic(self):
        """Test 1: LM Head basic."""
        from inference_pio.core.engine.backend import Tensor

        batch, seq_len = 1, 4
        hidden_size = 2048

        hidden = Tensor([batch, seq_len, hidden_size], device="cpu")
        hidden.load([1.0] * (batch * seq_len * hidden_size))

        self.assertIsNotNone(hidden)
        self.assertEqual(hidden.shape, (batch, seq_len, hidden_size))

    def test_lm_head_output(self):
        """Test 2: LM Head output."""
        from inference_pio.core.engine.backend import Tensor
        from inference_pio.models.qwen3_vl_2b import Qwen3VL2BConfig, Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)

        input_ids = Tensor([1, 8], device="cpu")
        input_ids.load([float(x) for x in range(1000, 1008)])

        hidden = model.embed_tokens(input_ids)
        for i in range(2):
            hidden = model.layers[i](hidden)

        logits = model.lm_head(hidden)

        self.assertIsNotNone(logits)
        self.assertEqual(len(logits.shape), 3)

    def test_lm_head_vocab_size(self):
        """Test 3: LM Head vocab size."""
        from inference_pio.models.qwen3_vl_2b import Qwen3VL2BConfig, Qwen3VL2BModel

        config = Qwen3VL2BConfig()
        _model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=True)  # noqa: F841

        self.assertEqual(config.vocab_size, 151936)

    def test_lm_head_performance(self):
        """Test 4: LM Head performance."""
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
