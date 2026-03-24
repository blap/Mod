"""
Test Suite for C++ Optimization Libraries

Tests all 3 phases of optimizations:
- Phase 1: High Priority (Vision Encoder & Attention) - 5 libraries
- Phase 2: Medium Priority (Activations & Normalization) - 3 libraries
- Phase 3: Low Priority (Config & Tokenization) - 2 libraries

Run:
    python test_cpp_optimizations.py
"""

import unittest
import math
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================================
# Phase 1 Tests
# ============================================================================

class TestTensorPermute(unittest.TestCase):
    """Tests for tensor_permute library."""

    def test_permute_nchw_to_nhwc_small(self):
        """Test NCHW to NHWC permutation with small tensor."""
        from inference_pio.models.qwen3_vl_2b.ops import tensor_permute

        # 1x2x2x2 tensor: N=1, C=2, H=2, W=2
        # NCHW: [0, 1, 2, 3, 4, 5, 6, 7]
        # Layout: [n0c0h0w0, n0c0h0w1, n0c0h1w0, n0c0h1w1, n0c1h0w0, n0c1h0w1, n0c1h1w0, n0c1h1w1]
        input_data = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        output = tensor_permute.permute_nchw_to_nhwc(input_data, N=1, C=2, H=2, W=2)

        # Expected NHWC: [0, 4, 1, 5, 2, 6, 3, 7]
        expected = [0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]

        self.assertEqual(len(output), len(expected))
        for i, (o, e) in enumerate(zip(output, expected)):
            self.assertAlmostEqual(o, e, places=5, msg=f"Mismatch at index {i}")

    def test_reshape_tensor(self):
        """Test tensor reshape."""
        from inference_pio.models.qwen3_vl_2b.ops import tensor_permute

        input_data = [1.0, 2.0, 3.0, 4.0]
        output = tensor_permute.reshape_tensor(input_data, 4)

        self.assertEqual(output, input_data)


class TestMRoPE(unittest.TestCase):
    """Tests for mrope library."""

    def test_precompute_sin_cos(self):
        """Test sin/cos precomputation."""
        from inference_pio.models.qwen3_vl_2b.ops import mrope

        max_pos = 4
        dim = 4
        theta = 10000.0

        sin_out, cos_out = mrope.precompute_rope_sin_cos(max_pos, dim, theta)

        self.assertEqual(len(sin_out), max_pos * dim)
        self.assertEqual(len(cos_out), max_pos * dim)

        # Check that values are in valid range
        for v in sin_out + cos_out:
            self.assertGreaterEqual(v, -1.0)
            self.assertLessEqual(v, 1.0)

    def test_apply_mrope(self):
        """Test MRoPE application."""
        from inference_pio.models.qwen3_vl_2b.ops import mrope

        B, S, H, D = 1, 2, 2, 4
        q = [1.0] * (B * S * H * D)
        k = [1.0] * (B * S * H * D)

        sin_out, cos_out = mrope.precompute_rope_sin_cos(S, D // 2)

        q_out, k_out = mrope.apply_mrope(q, k, cos_out, sin_out, B, S, H, D)

        self.assertEqual(len(q_out), len(q))
        self.assertEqual(len(k_out), len(k))


class TestGQA(unittest.TestCase):
    """Tests for gqa library."""

    def test_repeat_kv_heads(self):
        """Test KV head repetition."""
        from inference_pio.models.qwen3_vl_2b.ops import gqa

        B, S, KV_H, D, n_rep = 1, 2, 2, 4, 2
        kv = [float(i) for i in range(B * S * KV_H * D)]

        output = gqa.repeat_kv_heads(kv, B, S, KV_H, D, n_rep)

        expected_size = B * S * KV_H * n_rep * D
        self.assertEqual(len(output), expected_size)


class TestDeepStack(unittest.TestCase):
    """Tests for deepstack library."""

    def test_repeat_sequence(self):
        """Test sequence repetition."""
        from inference_pio.models.qwen3_vl_2b.ops import deepstack

        B, S, H, D, repeat_times = 1, 2, 2, 2, 2
        input_data = [float(i) for i in range(B * S * H * D)]

        output = deepstack.repeat_sequence(input_data, B, S, H, D, repeat_times)

        expected_size = B * S * repeat_times * H * D
        self.assertEqual(len(output), expected_size)


class TestPositionEmbed(unittest.TestCase):
    """Tests for position_embed library."""

    def test_precompute_sin_cos(self):
        """Test sin/cos precomputation."""
        from inference_pio.models.qwen3_vl_2b.ops import position_embed

        max_pos = 10
        dim = 8
        theta = 10000.0

        sin_out, cos_out = position_embed.precompute_sin_cos(max_pos, dim, theta)

        self.assertEqual(len(sin_out), max_pos * dim)
        self.assertEqual(len(cos_out), max_pos * dim)

        # Verify first values
        self.assertAlmostEqual(sin_out[0], 0.0, places=5)
        self.assertAlmostEqual(cos_out[0], 1.0, places=5)


# ============================================================================
# Phase 2 Tests
# ============================================================================

class TestActivations(unittest.TestCase):
    """Tests for activations library."""

    def test_silu_activation(self):
        """Test SiLU activation."""
        from inference_pio.models.qwen3_vl_2b.ops import activations

        input_data = [-2.0, -1.0, 0.0, 1.0, 2.0]
        output = activations.silu_activation(input_data)

        # SiLU(x) = x * sigmoid(x)
        expected = []
        for x in input_data:
            sigmoid = 1.0 / (1.0 + math.exp(-x))
            expected.append(x * sigmoid)

        self.assertEqual(len(output), len(expected))
        for o, e in zip(output, expected):
            self.assertAlmostEqual(o, e, places=5)

    def test_gelu_activation(self):
        """Test GELU activation."""
        from inference_pio.models.qwen3_vl_2b.ops import activations

        input_data = [-2.0, -1.0, 0.0, 1.0, 2.0]
        output = activations.gelu_activation(input_data)

        # GELU should preserve sign and scale
        self.assertEqual(len(output), len(input_data))
        self.assertLess(output[0], 0)  # Negative input -> negative output
        self.assertGreater(output[3], 0)  # Positive input -> positive output
        self.assertEqual(output[2], 0.0)  # Zero input -> zero output

    def test_relu_activation(self):
        """Test ReLU activation."""
        from inference_pio.models.qwen3_vl_2b.ops import activations

        input_data = [-2.0, -1.0, 0.0, 1.0, 2.0]
        output = activations.relu_activation(input_data)

        expected = [0.0, 0.0, 0.0, 1.0, 2.0]

        for o, e in zip(output, expected):
            self.assertAlmostEqual(o, e, places=5)


class TestRMSNorm(unittest.TestCase):
    """Tests for rms_norm library."""

    def test_rms_norm(self):
        """Test RMSNorm."""
        from inference_pio.models.qwen3_vl_2b.ops import rms_norm

        rows, cols = 2, 4
        input_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        weight = [1.0] * cols

        output = rms_norm.rms_norm(input_data, weight, rows, cols, eps=1e-6)

        self.assertEqual(len(output), len(input_data))

        # Check that output is normalized (RMS should be close to 1)
        for r in range(rows):
            row_data = output[r * cols:(r + 1) * cols]
            rms = math.sqrt(sum(x * x for x in row_data) / cols)
            # After normalization and scaling by 1, RMS should be close to 1
            self.assertGreater(rms, 0.9)
            self.assertLess(rms, 1.1)


class TestSmallMatMul(unittest.TestCase):
    """Tests for small_matmul library."""

    def test_small_matmul(self):
        """Test matrix multiplication."""
        from inference_pio.models.qwen3_vl_2b.ops import small_matmul

        # A: 2x3, B: 3x2, C: 2x2
        M, N, K = 2, 2, 3
        A = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        B = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]

        C = small_matmul.small_matmul(A, B, M, N, K)

        # Expected: [[1*7+2*9+3*11, 1*8+2*10+3*12], [4*7+5*9+6*11, 4*8+5*10+6*12]]
        #         = [[58, 64], [139, 154]]
        expected = [58.0, 64.0, 139.0, 154.0]

        for c, e in zip(C, expected):
            self.assertAlmostEqual(c, e, places=5)

    def test_batched_small_matmul(self):
        """Test batched matrix multiplication."""
        from inference_pio.models.qwen3_vl_2b.ops import small_matmul

        batch, M, N, K = 2, 2, 2, 2
        A = [float(i) for i in range(batch * M * K)]
        B = [float(i) for i in range(batch * K * N)]

        C = small_matmul.batched_small_matmul(A, B, batch, M, N, K)

        self.assertEqual(len(C), batch * M * N)


# ============================================================================
# Phase 3 Tests
# ============================================================================

class TestConfigLoader(unittest.TestCase):
    """Tests for config_loader library."""

    def test_parse_config_int(self):
        """Test integer parsing from JSON."""
        from inference_pio.models.qwen3_vl_2b.ops import config_loader

        json_str = '{"hidden_size": 768, "num_layers": 12}'

        result = config_loader.parse_config_int(json_str, "hidden_size")
        self.assertEqual(result, 768)

        result = config_loader.parse_config_int(json_str, "num_layers")
        self.assertEqual(result, 12)

    def test_parse_config_float(self):
        """Test float parsing from JSON."""
        from inference_pio.models.qwen3_vl_2b.ops import config_loader

        json_str = '{"learning_rate": 0.0001, "dropout": 0.1}'

        result = config_loader.parse_config_float(json_str, "learning_rate")
        self.assertAlmostEqual(result, 0.0001, places=5)

    def test_parse_config_string(self):
        """Test string parsing from JSON."""
        from inference_pio.models.qwen3_vl_2b.ops import config_loader

        json_str = '{"model_type": "llama", "vocab_type": "bpe"}'

        result = config_loader.parse_config_string(json_str, "model_type")
        self.assertEqual(result, "llama")

    def test_config_has_key(self):
        """Test key existence check."""
        from inference_pio.models.qwen3_vl_2b.ops import config_loader

        json_str = '{"hidden_size": 768}'

        self.assertTrue(config_loader.config_has_key(json_str, "hidden_size"))
        self.assertFalse(config_loader.config_has_key(json_str, "nonexistent"))


class TestTokenizerHelpers(unittest.TestCase):
    """Tests for tokenizer_helpers library."""

    def test_lookup_token(self):
        """Test vocabulary lookup."""
        from inference_pio.models.qwen3_vl_2b import tokenizer_helpers

        vocab = ["hello", "world", "test", "token"]

        result = tokenizer_helpers.lookup_token(vocab, "hello")
        self.assertEqual(result, 0)

        result = tokenizer_helpers.lookup_token(vocab, "world")
        self.assertEqual(result, 1)

        result = tokenizer_helpers.lookup_token(vocab, "unknown")
        self.assertEqual(result, -1)

    def test_lookup_tokens(self):
        """Test multiple token lookup."""
        from inference_pio.models.qwen3_vl_2b import tokenizer_helpers

        vocab = ["hello", "world", "test", "token"]
        tokens = ["hello", "world", "unknown"]

        results = tokenizer_helpers.lookup_tokens(vocab, tokens)

        self.assertEqual(results[0], 0)
        self.assertEqual(results[1], 1)
        self.assertEqual(results[2], -1)


# ============================================================================
# Main Test Runner
# ============================================================================

def run_all_tests():
    """Run all tests and return results."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Phase 1
    suite.addTests(loader.loadTestsFromTestCase(TestTensorPermute))
    suite.addTests(loader.loadTestsFromTestCase(TestMRoPE))
    suite.addTests(loader.loadTestsFromTestCase(TestGQA))
    suite.addTests(loader.loadTestsFromTestCase(TestDeepStack))
    suite.addTests(loader.loadTestsFromTestCase(TestPositionEmbed))

    # Phase 2
    suite.addTests(loader.loadTestsFromTestCase(TestActivations))
    suite.addTests(loader.loadTestsFromTestCase(TestRMSNorm))
    suite.addTests(loader.loadTestsFromTestCase(TestSmallMatMul))

    # Phase 3
    suite.addTests(loader.loadTestsFromTestCase(TestConfigLoader))
    suite.addTests(loader.loadTestsFromTestCase(TestTokenizerHelpers))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result


if __name__ == '__main__':
    print("=" * 70)
    print("C++ OPTIMIZATION LIBRARIES TEST SUITE")
    print("=" * 70)
    print("\nTesting all 3 phases of optimizations:")
    print("  Phase 1: High Priority (5 libraries)")
    print("  Phase 2: Medium Priority (3 libraries)")
    print("  Phase 3: Low Priority (2 libraries)")
    print("=" * 70)

    result = run_all_tests()

    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")

    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback.split(chr(10))[-2]}")

    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.split(chr(10))[-2]}")

    success = result.wasSuccessful()
    print("\n" + "=" * 70)
    if success:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")
    print("=" * 70)

#     sys.exit(0 if success else 1)  # Comentado para pytest
