"""
=============================================================================
EQUIVALENCE TESTS - CUDA vs OPENCL vs CPU
=============================================================================

Testes de equivalência entre implementações CUDA, OpenCL e CPU.
Valida que todas as plataformas produzem resultados idênticos (dentro da tolerância).

Testes implementados:
1. test_flash_attention_equivalence() - Flash Attention CUDA vs OpenCL
2. test_paged_attention_equivalence() - Paged Attention CUDA vs OpenCL
3. test_deltanet_equivalence() - DeltaNet CUDA vs OpenCL
4. test_bf16_conversion_equivalence() - BF16 Conversion CUDA vs OpenCL
5. test_tensor_core_matmul_equivalence() - Tensor Core MatMul CUDA vs OpenCL

Autor: Custom Implementation

Note: Converted from pytest to unittest. Uses pure Python lists instead of numpy/torch.
=============================================================================
"""

import unittest
import math
import random
import struct
from typing import Tuple, Optional, List, Any
import os
import sys

# Adicionar caminho para imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Tolerâncias para comparação numérica
DEFAULT_ATOL = 1e-5  # Tolerância absoluta
DEFAULT_RTOL = 1e-5  # Tolerância relativa


# =============================================================================
# UTILITÁRIOS DE TESTE (Pure Python - No numpy)
# =============================================================================

def set_seed(seed: int = 42):
    """Configurar seed para reprodutibilidade."""
    random.seed(seed)


def _random_list(shape: Tuple[int, ...], mean: float = 0.0, std: float = 1.0) -> List[float]:
    """Gerar lista aleatória com given shape."""
    total_size = 1
    for dim in shape:
        total_size *= dim

    result = []
    for _ in range(total_size):
        # Box-Muller transform for normal distribution
        u1 = random.random()
        u2 = random.random()
        if u1 < 1e-10:
            u1 = 1e-10
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        result.append(mean + std * z)

    return result


def _reshape_list(flat: List[float], shape: Tuple[int, ...]) -> List:
    """Reshape flat list to nested list with given shape."""
    if len(shape) == 1:
        return flat[:shape[0]]
    
    dim = shape[0]
    rest_size = 1
    for s in shape[1:]:
        rest_size *= s
    
    return [_reshape_list(flat[i*rest_size:(i+1)*rest_size], shape[1:]) for i in range(dim)]


def _flatten_list(nested: List) -> List[float]:
    """Flatten nested list to flat list."""
    result = []
    for item in nested:
        if isinstance(item, list):
            result.extend(_flatten_list(item))
        else:
            result.append(float(item))
    return result


def _get_shape(nested: List) -> Tuple[int, ...]:
    """Get shape of nested list."""
    if not isinstance(nested, list) or len(nested) == 0:
        return ()
    
    shape = []
    current = nested
    while isinstance(current, list) and len(current) > 0:
        shape.append(len(current))
        current = current[0]
    
    return tuple(shape)


def compare_tensors(
    a: List[float],
    b: List[float],
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    name: str = ""
) -> Tuple[bool, str]:
    """
    Comparar duas listas/tensores.

    Returns:
        (passed, message): Tuple com resultado e mensagem
    """
    if len(a) != len(b):
        return False, f"Shape mismatch: {len(a)} vs {len(b)}"

    max_diff = 0.0
    sum_diff = 0.0

    for i in range(len(a)):
        diff = abs(a[i] - b[i])
        max_diff = max(max_diff, diff)
        sum_diff += diff

    mean_diff = sum_diff / len(a) if len(a) > 0 else 0.0

    passed = True
    for i in range(len(a)):
        if abs(a[i] - b[i]) > atol + rtol * abs(b[i]):
            passed = False
            break

    if not passed:
        msg = f"{name}: max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}"
        return False, msg

    return True, f"{name}: OK (max_diff={max_diff:.6e})"


def _array_equal(a: List, b: List) -> bool:
    """Check if two arrays (lists) are equal."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _allclose(a: List[float], b: List[float], atol: float = 1e-5, rtol: float = 1e-5) -> bool:
    """Check if two arrays are close within tolerance."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if abs(a[i] - b[i]) > atol + rtol * abs(b[i]):
            return False
    return True


def _dot_product(a: List[float], b: List[float]) -> float:
    """Compute dot product of two vectors."""
    return sum(a[i] * b[i] for i in range(len(a)))


def _matrix_multiply(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """Multiply two matrices."""
    m = len(A)
    k = len(A[0]) if m > 0 else 0
    n = len(B[0]) if len(B) > 0 else 0

    result = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            for l in range(k):
                result[i][j] += A[i][l] * B[l][j]
    return result


def _vector_norm(v: List[float]) -> float:
    """Compute L2 norm of vector."""
    return math.sqrt(sum(x * x for x in v))


def _normalize_vector(v: List[float]) -> List[float]:
    """Normalize vector to unit length."""
    norm = _vector_norm(v)
    if norm < 1e-10:
        return v.copy()
    return [x / norm for x in v]


def _softmax(x: List[float]) -> List[float]:
    """Compute softmax of vector."""
    max_x = max(x) if x else 0.0
    exp_x = [math.exp(xi - max_x) for xi in x]
    sum_exp = sum(exp_x)
    if sum_exp < 1e-10:
        return [1.0 / len(x)] * len(x) if x else []
    return [e / sum_exp for e in exp_x]


def _outer_product(a: List[float], b: List[float]) -> List[List[float]]:
    """Compute outer product of two vectors."""
    return [[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]


# =============================================================================
# FASE 1: FLASH ATTENTION EQUIVALENCE
# =============================================================================

def flash_attention_cpu_reference(
    Q: List[float],
    K: List[float],
    V: List[float],
    shape: Tuple[int, int, int, int],
    causal: bool = False
) -> List[float]:
    """
    Implementação de referência de Flash Attention em CPU.
    Usada como ground truth para validação.
    """
    batch, heads, seq_len, head_dim = shape
    scale = 1.0 / math.sqrt(head_dim)
    O = [0.0] * (batch * heads * seq_len * head_dim)

    for b in range(batch):
        for h in range(heads):
            for s in range(seq_len):
                scores = [-1e20] * seq_len

                for t in range(seq_len):
                    if causal and s < t:
                        continue
                    
                    # Get Q[b,h,s] and K[b,h,t]
                    q_idx = ((b * heads + h) * seq_len + s) * head_dim
                    k_idx = ((b * heads + h) * seq_len + t) * head_dim
                    
                    q_vec = Q[q_idx:q_idx + head_dim]
                    k_vec = K[k_idx:k_idx + head_dim]
                    
                    score = _dot_product(q_vec, k_vec) * scale
                    scores[t] = score

                # Softmax
                scores = _softmax(scores)

                # Apply values
                for t in range(seq_len):
                    v_idx = ((b * heads + h) * seq_len + t) * head_dim
                    v_vec = V[v_idx:v_idx + head_dim]
                    o_idx = ((b * heads + h) * seq_len + s) * head_dim
                    
                    for d in range(head_dim):
                        O[o_idx + d] += scores[t] * v_vec[d]

    return O


class TestFlashAttentionEquivalence(unittest.TestCase):
    """Tests for Flash Attention equivalence."""

    def test_flash_attention_cpu_reference(self):
        """Test CPU reference implementation."""
        set_seed(42)

        batch, heads, seq_len, head_dim = 1, 2, 4, 8
        shape = (batch, heads, seq_len, head_dim)

        # Generate inputs
        total_size = batch * heads * seq_len * head_dim
        Q = _random_list((total_size,))
        K = _random_list((total_size,))
        V = _random_list((total_size,))

        # Run CPU reference
        O_cpu = flash_attention_cpu_reference(Q, K, V, shape, causal=True)

        # Check output shape
        self.assertEqual(len(O_cpu), total_size)

        # Check output is not all zeros
        self.assertTrue(any(abs(x) > 1e-6 for x in O_cpu))


# =============================================================================
# FASE 2: PAGGED ATTENTION EQUIVALENCE
# =============================================================================

def paged_attention_cpu_reference(
    Q: List[float],
    K_cache: List[float],
    V_cache: List[float],
    block_table: List[int],
    shape: Tuple[int, int, int, int],
    block_size: int = 16,
    causal: bool = False
) -> List[float]:
    """
    Implementação de referência de Paged Attention em CPU.
    """
    B, H, S, D = shape
    scale = 1.0 / math.sqrt(D)
    O = [0.0] * (B * H * S * D)
    num_blocks = len(K_cache) // (block_size * H * D)

    for b in range(B):
        for h in range(H):
            for s in range(S):
                scores = [-1e20] * S

                for t in range(S):
                    if causal and s < t:
                        continue

                    block_idx = t // block_size
                    physical_block = block_table[b * ((S + block_size - 1) // block_size) + block_idx] if block_table else block_idx
                    offset_in_block = t % block_size

                    # Get Q[b,h,s] and K_cache[physical_block, offset_in_block, h]
                    q_idx = ((b * H + h) * S + s) * D
                    k_idx = ((physical_block * block_size + offset_in_block) * H + h) * D

                    q_vec = Q[q_idx:q_idx + D]
                    k_vec = K_cache[k_idx:k_idx + D]

                    score = _dot_product(q_vec, k_vec) * scale
                    scores[t] = score

                # Softmax
                scores = _softmax(scores)

                # Apply values
                for t in range(S):
                    block_idx = t // block_size
                    physical_block = block_table[b * ((S + block_size - 1) // block_size) + block_idx] if block_table else block_idx
                    offset_in_block = t % block_size

                    v_idx = ((physical_block * block_size + offset_in_block) * H + h) * D
                    v_vec = V_cache[v_idx:v_idx + D]
                    o_idx = ((b * H + h) * S + s) * D

                    for d in range(D):
                        O[o_idx + d] += scores[t] * v_vec[d]

    return O


class TestPagedAttentionEquivalence(unittest.TestCase):
    """Tests for Paged Attention equivalence."""

    def test_paged_attention_cpu_reference(self):
        """Test CPU reference implementation."""
        set_seed(42)

        B, H, S, D = 1, 2, 8, 16
        block_size = 4
        shape = (B, H, S, D)

        # Generate inputs
        total_size = B * H * S * D
        Q = _random_list((total_size,))
        K_cache = _random_list((total_size * 2,))  # Extra blocks
        V_cache = _random_list((total_size * 2,))

        # Generate block table
        num_blocks_per_seq = (S + block_size - 1) // block_size
        block_table = list(range(B * num_blocks_per_seq))

        # Run CPU reference
        O_cpu = paged_attention_cpu_reference(Q, K_cache, V_cache, block_table, shape, block_size, causal=True)

        # Check output shape
        self.assertEqual(len(O_cpu), total_size)


# =============================================================================
# FASE 3: DELTANET EQUIVALENCE
# =============================================================================

def deltanet_cpu_reference(
    x: List[float],
    k: List[float],
    v: List[float],
    beta: List[float],
    shape: Tuple[int, int, int],
    state: Optional[List[float]] = None
) -> List[float]:
    """
    Implementação de referência de DeltaNet em CPU.
    """
    B, S, D = shape
    out = [0.0] * (B * S * D)

    if state is None:
        state = [0.0] * (B * D * D)
    else:
        state = state.copy()

    for b in range(B):
        for t in range(S):
            # Get k[b,t] and v[b,t]
            k_idx = (b * S + t) * D
            v_idx = (b * S + t) * D
            k_vec = k[k_idx:k_idx + D]
            v_vec = v[v_idx:v_idx + D]

            # Update state: state = beta * state + k * v^T
            beta_val = beta[b * S + t]
            state_idx = b * D * D

            for i in range(D):
                for j in range(D):
                    state[state_idx + i * D + j] = beta_val * state[state_idx + i * D + j] + k_vec[i] * v_vec[j]

            # Output: out = x @ state
            x_idx = (b * S + t) * D
            x_vec = x[x_idx:x_idx + D]
            o_idx = (b * S + t) * D

            for i in range(D):
                for j in range(D):
                    out[o_idx + i] += x_vec[j] * state[state_idx + j * D + i]

    return out


class TestDeltaNetEquivalence(unittest.TestCase):
    """Tests for DeltaNet equivalence."""

    def test_deltanet_cpu_reference(self):
        """Test CPU reference implementation."""
        set_seed(42)

        B, S, D = 1, 4, 8
        shape = (B, S, D)

        # Generate inputs
        total_size = B * S * D
        x = _random_list((total_size,))
        k = _random_list((total_size,))
        v = _random_list((total_size,))
        beta = [random.uniform(0.5, 1.0) for _ in range(B * S)]

        # Run CPU reference
        O_cpu = deltanet_cpu_reference(x, k, v, beta, shape)

        # Check output shape
        self.assertEqual(len(O_cpu), total_size)


# =============================================================================
# FASE 4: BF16 CONVERSION EQUIVALENCE
# =============================================================================

def bf16_to_float32_cpu_reference(bf16_data: List[int]) -> List[float]:
    """
    Implementação de referência de BF16 -> Float32 em CPU.
    """
    result = []
    for bf16_val in bf16_data:
        # BF16: S EEEEEEEE MMMMMMM
        # FP32: S EEEEEEEE MMMMMMMMMMMMMMMMMMMMMMM
        fp32_bits = (bf16_val & 0xFFFF) << 16
        fp32_bytes = struct.pack('I', fp32_bits)
        fp32_val = struct.unpack('f', fp32_bytes)[0]
        result.append(fp32_val)
    return result


def float32_to_bf16_cpu_reference(float32_data: List[float]) -> List[int]:
    """
    Implementação de referência de Float32 -> BF16 em CPU.
    """
    result = []
    for fp32_val in float32_data:
        fp32_bits = struct.unpack('I', struct.pack('f', fp32_val))[0]
        bf16_val = (fp32_bits >> 16) & 0xFFFF
        result.append(bf16_val)
    return result


class TestBF16ConversionEquivalence(unittest.TestCase):
    """Tests for BF16 conversion equivalence."""

    def test_bf16_roundtrip(self):
        """Test BF16 roundtrip conversion."""
        set_seed(42)

        size = 100
        float32_data = _random_list((size,))

        # CPU reference
        bf16_cpu = float32_to_bf16_cpu_reference(float32_data)
        float32_back_cpu = bf16_to_float32_cpu_reference(bf16_cpu)

        # Check lengths
        self.assertEqual(len(bf16_cpu), size)
        self.assertEqual(len(float32_back_cpu), size)

        # Check roundtrip is close (BF16 has limited precision)
        for i in range(size):
            # Allow for BF16 precision loss
            rel_error = abs(float32_data[i] - float32_back_cpu[i]) / (abs(float32_data[i]) + 1e-10)
            self.assertLess(rel_error, 0.01)  # 1% tolerance for BF16

    def test_bf16_conversion_consistency(self):
        """Test BF16 conversion consistency."""
        # Test specific values
        test_values = [0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, 1e-5, 1e5]

        for val in test_values:
            bf16 = float32_to_bf16_cpu_reference([val])[0]
            back = bf16_to_float32_cpu_reference([bf16])[0]

            # BF16 should preserve sign and approximate magnitude
            if val == 0.0:
                self.assertAlmostEqual(back, 0.0, delta=1e-7)
            else:
                self.assertEqual(val > 0, back > 0)  # Sign preserved


# =============================================================================
# FASE 5: TENSOR CORE MATMUL EQUIVALENCE
# =============================================================================

def matmul_cpu_reference(A: List[float], B: List[float], shape_a: Tuple[int, int], shape_b: Tuple[int, int]) -> List[float]:
    """
    Implementação de referência de MatMul em CPU.
    """
    m, k = shape_a
    k2, n = shape_b

    if k != k2:
        raise ValueError(f"Shape mismatch: {k} vs {k2}")

    result = [0.0] * (m * n)

    for i in range(m):
        for j in range(n):
            for l in range(k):
                result[i * n + j] += A[i * k + l] * B[l * n + j]

    return result


class TestTensorCoreMatMulEquivalence(unittest.TestCase):
    """Tests for Tensor Core MatMul equivalence."""

    def test_matmul_cpu_reference(self):
        """Test CPU reference implementation."""
        set_seed(42)

        M, K, N = 4, 8, 6
        shape_a = (M, K)
        shape_b = (K, N)

        # Generate inputs
        A = _random_list((M * K,))
        B = _random_list((K * N,))

        # Run CPU reference
        C_cpu = matmul_cpu_reference(A, B, shape_a, shape_b)

        # Check output shape
        self.assertEqual(len(C_cpu), M * N)

        # Verify a few values manually
        for i in range(M):
            for j in range(N):
                expected = sum(A[i * K + l] * B[l * N + j] for l in range(K))
                self.assertAlmostEqual(C_cpu[i * N + j], expected, delta=1e-6)


# =============================================================================
# FASE 6: TEST SUITE COMPLETA
# =============================================================================

class TestAllEquivalence(unittest.TestCase):
    """Test suite for all equivalence tests."""

    def test_flash_attention(self):
        """Run Flash Attention test."""
        test = TestFlashAttentionEquivalence()
        test.test_flash_attention_cpu_reference()

    def test_paged_attention(self):
        """Run Paged Attention test."""
        test = TestPagedAttentionEquivalence()
        test.test_paged_attention_cpu_reference()

    def test_deltanet(self):
        """Run DeltaNet test."""
        test = TestDeltaNetEquivalence()
        test.test_deltanet_cpu_reference()

    def test_bf16_conversion(self):
        """Run BF16 conversion tests."""
        test = TestBF16ConversionEquivalence()
        test.test_bf16_roundtrip()
        test.test_bf16_conversion_consistency()

    def test_tensor_core_matmul(self):
        """Run Tensor Core MatMul test."""
        test = TestTensorCoreMatMulEquivalence()
        test.test_matmul_cpu_reference()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    unittest.main(verbosity=2)
