"""
Testes Unitários para Utils do Qwen3-VL-2B

Testa os utilitários:
- Sampling
- Speculative Decoding
"""

import unittest


class TestSampling(unittest.TestCase):
    """Testes para funções de sampling."""

    def test_sample_logits_list(self):
        """Testar sampling de logits."""
        from inference_pio.models.qwen3_vl_2b.utils import sample_logits_list

        # Create dummy logits (vocab size = 1000)
        logits = [0.1] * 1000
        logits[500] = 10.0  # Make one token very likely

        # Sample with greedy (top_k=1)
        token_id = sample_logits_list(logits, temperature=1.0, top_k=1, top_p=0.9)

        # Should select the most likely token
        self.assertEqual(token_id, 500)

    def test_sample_logits_temperature(self):
        """Testar sampling com temperatura."""
        from inference_pio.models.qwen3_vl_2b.utils import sample_logits_list

        logits = [1.0, 2.0, 3.0, 4.0, 5.0]

        # High temperature should make distribution more uniform
        token_high_temp = sample_logits_list(logits, temperature=2.0, top_k=0, top_p=1.0)

        # Low temperature should make distribution more peaked
        token_low_temp = sample_logits_list(logits, temperature=0.5, top_k=0, top_p=1.0)

        # Both should return valid token IDs
        self.assertTrue(0 <= token_high_temp < 5)
        self.assertTrue(0 <= token_low_temp < 5)

    def test_argmax(self):
        """Testar argmax."""
        from inference_pio.models.qwen3_vl_2b.utils import argmax

        logits = [0.1, 0.5, 0.9, 0.3, 0.2]
        token_id = argmax(logits)

        self.assertEqual(token_id, 2)  # Index of max value

    def test_greedy_decode(self):
        """Testar greedy decoding."""
        from inference_pio.models.qwen3_vl_2b.utils import greedy_decode

        logits = [0.1, 0.5, 0.9, 0.3, 0.2]
        token_id = greedy_decode(logits)

        self.assertEqual(token_id, 2)

    def test_apply_temperature(self):
        """Testar aplicação de temperatura."""
        from inference_pio.models.qwen3_vl_2b.utils import apply_temperature

        logits = [1.0, 2.0, 3.0, 4.0, 5.0]

        # Temperature = 1.0 should not change
        scaled = apply_temperature(logits, 1.0)
        self.assertEqual(scaled, logits)

        # Temperature = 2.0 should scale down
        scaled = apply_temperature(logits, 2.0)
        self.assertEqual(scaled, [0.5, 1.0, 1.5, 2.0, 2.5])

        # Temperature = 0.5 should scale up
        scaled = apply_temperature(logits, 0.5)
        self.assertEqual(scaled, [2.0, 4.0, 6.0, 8.0, 10.0])


class TestSpeculativeDecode(unittest.TestCase):
    """Testes para Speculative Decoding."""

    def test_generate_draft_tokens(self):
        """Testar geração de draft tokens."""
        from inference_pio.models.qwen3_vl_2b.utils.speculative_decode import (
            generate_draft_tokens,
        )

        # Create dummy logits [num_draft=5, vocab_size=100] (flattened)
        num_draft = 5
        vocab_size = 100
        logits = [0.1] * (num_draft * vocab_size)

        # Make first token of each position most likely
        for i in range(num_draft):
            logits[i * vocab_size + i] = 10.0

        try:
            draft_tokens = generate_draft_tokens(logits, num_draft, vocab_size)

            # Should generate num_draft tokens
            self.assertEqual(len(draft_tokens), num_draft)

            # Should select most likely tokens (diagonal)
            for i, token in enumerate(draft_tokens):
                self.assertEqual(token, i)
        except (ImportError, RuntimeError) as e:
            # DLL not available - skip test
            self.skipTest(f"Speculative decode DLL not available: {e}")

    def test_estimate_speedup(self):
        """Testar estimativa de speedup."""
        from inference_pio.models.qwen3_vl_2b.utils.speculative_decode import (
            estimate_speedup,
        )

        # Perfect acceptance (all draft tokens accepted)
        accepted_counts = [5, 5, 5, 5]
        speedup = estimate_speedup(accepted_counts, draft_cost=0.2)

        # Speedup should be > 1.0
        self.assertGreater(speedup, 1.0)

        # Poor acceptance (no draft tokens accepted)
        accepted_counts = [0, 0, 0, 0]
        speedup = estimate_speedup(accepted_counts, draft_cost=0.2)

        # Speedup should be < 1.0 (slower due to draft overhead)
        self.assertLess(speedup, 1.0)


if __name__ == "__main__":
    unittest.main()
