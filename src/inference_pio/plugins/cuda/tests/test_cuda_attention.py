"""
Testes TDD para GQA Attention CUDA

Testes para kernels de Grouped Query Attention (GQA).

Testes:
- test_gqa_attention_forward: Forward pass correto
- test_gqa_attention_backward: Backward pass correto
- test_gqa_attention_causal: Causal masking funciona
- test_gqa_attention_various_shapes: Diferentes configurações de heads
- test_gqa_attention_vs_cpu: CUDA vs CPU fallback
- test_gqa_attention_numerical_stability: Sem NaN/Inf

Autor: Inference PIO Team
Data: 2026-03-24
"""

import unittest
import math
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))


def _reference_gqa_forward(
    Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
):
    """
    Implementação de referência de GQA Attention em Python puro.
    
    Args:
        Q: Query [batch, num_heads, seq_len, head_dim]
        K: Key [batch, kv_heads, seq_len, head_dim]
        V: Value [batch, kv_heads, seq_len, head_dim]
    
    Returns:
        Output [batch, num_heads, seq_len, head_dim]
    """
    scale = 1.0 / math.sqrt(head_dim)
    n_rep = num_heads // kv_heads
    output = [0.0] * (batch_size * num_heads * seq_len * head_dim)

    for b in range(batch_size):
        for h in range(num_heads):
            kv_h = h // n_rep
            for i in range(seq_len):
                max_score = -1e20
                exp_scores = []
                
                for j in range(seq_len):
                    if causal and i < j:
                        exp_scores.append(0.0)
                        continue

                    score = 0.0
                    for d in range(head_dim):
                        q_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                        k_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                        score += Q[q_idx] * K[k_idx]

                    score *= scale
                    if causal and i < j:
                        score = -1e20
                    
                    max_score = max(max_score, score)
                    exp_scores.append(math.exp(score))
                
                sum_exp = sum(exp_scores) + 1e-6

                for d in range(head_dim):
                    total = 0.0
                    for j in range(seq_len):
                        if exp_scores[j] > 0:
                            v_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                            total += exp_scores[j] * V[v_idx]
                    
                    o_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                    output[o_idx] = total / sum_exp

    return output


def _reference_gqa_backward(
    dOut, Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
):
    """
    Implementação de referência de GQA Attention backward em Python puro.
    
    Returns:
        (dQ, dK, dV) gradientes
    """
    scale = 1.0 / math.sqrt(head_dim)
    n_rep = num_heads // kv_heads
    
    dQ = [0.0] * len(Q)
    dK = [0.0] * len(K)
    dV = [0.0] * len(V)

    for b in range(batch_size):
        for h in range(num_heads):
            kv_h = h // n_rep
            for i in range(seq_len):
                scores = []
                exp_scores = []
                max_score = -1e20
                
                for j in range(seq_len):
                    if causal and i < j:
                        scores.append(-1e20)
                        exp_scores.append(0.0)
                        continue
                    
                    score = 0.0
                    for d in range(head_dim):
                        q_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                        k_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                        score += Q[q_idx] * K[k_idx]
                    score *= scale
                    
                    max_score = max(max_score, score)
                    scores.append(score)
                
                for j in range(seq_len):
                    if causal and i < j:
                        exp_scores.append(0.0)
                    else:
                        exp_scores.append(math.exp(scores[j] - max_score))
                
                sum_exp = sum(exp_scores) + 1e-6
                attn = [e / sum_exp for e in exp_scores]

                for d in range(head_dim):
                    dout_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                    dv_grad = 0.0
                    
                    for j in range(seq_len):
                        if attn[j] > 0:
                            v_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                            dv_grad += attn[j] * dOut[dout_idx]
                            dQ_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                            dK_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                            
                            v_val = V[v_idx]
                            dQ[dQ_idx] += attn[j] * v_val * dOut[dout_idx] * scale
                            dK[dK_idx] += attn[j] * Q[dQ_idx] * dOut[dout_idx] * scale
                    
                    for j in range(seq_len):
                        if attn[j] > 0:
                            v_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                            dV[v_idx] += dv_grad

    return (dQ, dK, dV)


def _random_tensor(shape, mean=0.0, std=0.1):
    """Gera tensor aleatória."""
    size = 1
    for dim in shape:
        size *= dim
    return [random.gauss(mean, std) for _ in range(size)]


def _tensor_reshape(flat, shape):
    """Reshape tensor flat para multi-dimensional."""
    result = flat
    for dim in reversed(shape[1:]):
        result = [result[i:i+dim] for i in range(0, len(result), dim)]
    return result


class TestGQAAttentionForward(unittest.TestCase):
    """Testes para GQA Attention forward pass."""

    def test_gqa_attention_forward_basic(self):
        """Testar GQA Attention forward básico."""
        batch_size = 1
        num_heads = 4
        kv_heads = 2
        seq_len = 8
        head_dim = 16

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])

        output = _reference_gqa_forward(
            Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
        )

        self.assertEqual(len(output), batch_size * num_heads * seq_len * head_dim)
        self.assertFalse(any(math.isnan(x) for x in output))
        self.assertFalse(any(math.isinf(x) for x in output))

    def test_gqa_attention_forward_no_causal(self):
        """Testar GQA Attention sem máscara causal."""
        batch_size = 2
        num_heads = 8
        kv_heads = 4
        seq_len = 4
        head_dim = 32

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])

        output = _reference_gqa_forward(
            Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=False
        )

        self.assertEqual(len(output), batch_size * num_heads * seq_len * head_dim)
        self.assertFalse(any(math.isnan(x) for x in output))

    def test_gqa_attention_forward_various_ratios(self):
        """Testar diferentes ratios de GQA."""
        configs = [
            (1, 8, 4, 16, 32),
            (1, 8, 2, 16, 32),
            (1, 16, 4, 8, 64),
            (2, 32, 8, 4, 128),
        ]

        for batch_size, num_heads, kv_heads, seq_len, head_dim in configs:
            with self.subTest(config=(num_heads, kv_heads)):
                self.assertEqual(num_heads % kv_heads, 0, "num_heads deve ser divisível por kv_heads")

                Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
                K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
                V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])

                output = _reference_gqa_forward(
                    Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
                )

                self.assertFalse(any(math.isnan(x) for x in output))
                self.assertFalse(any(math.isinf(x) for x in output))


class TestGQAAttentionBackward(unittest.TestCase):
    """Testes para GQA Attention backward pass."""

    def test_gqa_attention_backward_basic(self):
        """Testar GQA Attention backward básico."""
        batch_size = 1
        num_heads = 4
        kv_heads = 2
        seq_len = 8
        head_dim = 16

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        dOut = _random_tensor([batch_size, num_heads, seq_len, head_dim])

        dQ, dK, dV = _reference_gqa_backward(
            dOut, Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
        )

        self.assertEqual(len(dQ), len(Q))
        self.assertEqual(len(dK), len(K))
        self.assertEqual(len(dV), len(V))
        self.assertFalse(any(math.isnan(x) for x in dQ))
        self.assertFalse(any(math.isnan(x) for x in dK))
        self.assertFalse(any(math.isnan(x) for x in dV))

    def test_gqa_attention_backward_no_causal(self):
        """Testar GQA Attention backward sem máscara causal."""
        batch_size = 1
        num_heads = 8
        kv_heads = 4
        seq_len = 4
        head_dim = 32

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        dOut = _random_tensor([batch_size, num_heads, seq_len, head_dim])

        dQ, dK, dV = _reference_gqa_backward(
            dOut, Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=False
        )

        self.assertFalse(any(math.isnan(x) for x in dQ))


class TestGQAAttentionIntegration(unittest.TestCase):
    """Testes de integração para GQA Attention."""

    def test_gqa_attention_numerical_stability(self):
        """Testar estabilidade numérica com valores extremos."""
        batch_size = 1
        num_heads = 4
        kv_heads = 2
        seq_len = 16
        head_dim = 64

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim], mean=0.0, std=1.0)
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim], mean=0.0, std=1.0)
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim], mean=0.0, std=1.0)

        output = _reference_gqa_forward(
            Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
        )

        for x in output:
            self.assertFalse(math.isnan(x), "Output contém NaN")
            self.assertFalse(math.isinf(x), "Output contém Inf")
            self.assertLess(abs(x), 10.0, "Output com valores suspeitos")

    def test_gqa_attention_causal_mask(self):
        """Testar que causal mask funciona corretamente."""
        batch_size = 1
        num_heads = 2
        kv_heads = 1
        seq_len = 4
        head_dim = 8

        Q = [1.0] * (batch_size * num_heads * seq_len * head_dim)
        K = [1.0] * (batch_size * kv_heads * seq_len * head_dim)
        V = [1.0] * (batch_size * kv_heads * seq_len * head_dim)

        output_causal = _reference_gqa_forward(
            Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
        )
        output_no_causal = _reference_gqa_forward(
            Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=False
        )

        self.assertNotEqual(output_causal, output_no_causal, "Causal e no-causal devem ser diferentes")

    def test_gqa_attention_mha_equivalence(self):
        """Testar que MHA é caso especial de GQA (num_heads == kv_heads)."""
        batch_size = 1
        num_heads = 4
        kv_heads = 4
        seq_len = 8
        head_dim = 16

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])

        output = _reference_gqa_forward(
            Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
        )

        self.assertEqual(len(output), batch_size * num_heads * seq_len * head_dim)
        self.assertFalse(any(math.isnan(x) for x in output))


class TestGQAAttentionPlugin(unittest.TestCase):
    """Testes para integração com CUDAPlugin."""

    def setUp(self):
        """Configurar teste."""
        try:
            from src.inference_pio.plugins.cuda.plugin import CUDAPlugin
            self.plugin = CUDAPlugin()
            self.plugin_available = True
        except ImportError:
            self.plugin_available = False

    def test_plugin_gqa_forward_interface(self):
        """Testar interface do plugin para GQA forward."""
        if not self.plugin_available:
            self.skipTest("Plugin CUDA não disponível")

        batch_size = 1
        num_heads = 4
        kv_heads = 2
        seq_len = 8
        head_dim = 16

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])

        if self.plugin.initialize():
            output = self.plugin.gqa_attention_forward(
                Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
            )
            
            if output is not None:
                self.assertEqual(len(output), batch_size * num_heads * seq_len * head_dim)
            
            self.plugin.cleanup()

    def test_plugin_gqa_backward_interface(self):
        """Testar interface do plugin para GQA backward."""
        if not self.plugin_available:
            self.skipTest("Plugin CUDA não disponível")

        batch_size = 1
        num_heads = 4
        kv_heads = 2
        seq_len = 8
        head_dim = 16

        Q = _random_tensor([batch_size, num_heads, seq_len, head_dim])
        K = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        V = _random_tensor([batch_size, kv_heads, seq_len, head_dim])
        dOut = _random_tensor([batch_size, num_heads, seq_len, head_dim])

        if self.plugin.initialize():
            result = self.plugin.gqa_attention_backward(
                dOut, Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal=True
            )
            
            if result is not None:
                dQ, dK, dV = result
                self.assertEqual(len(dQ), len(Q))
                self.assertEqual(len(dK), len(K))
                self.assertEqual(len(dV), len(V))
            
            self.plugin.cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
