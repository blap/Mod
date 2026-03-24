"""
Tensor Core Fallback - Python Wrapper

Provides CPU fallback for Flash Attention and Paged Attention when GPU is unavailable.

Usage:
    from inference_pio.plugins.cpu.native_src import tensor_core_fallback_wrapper

    # Flash Attention CPU fallback
    output = tensor_core_fallback_wrapper.flash_attention_cpu_fallback(
        Q, K, V, batch, heads, seq_len, head_dim, causal=True
    )

    # Paged Attention CPU fallback
    output = tensor_core_fallback_wrapper.paged_attention_cpu_fallback(
        Q, K_cache, V_cache, block_table, batch, heads, seq_len, head_dim, block_size
    )
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ tensor_core_fallback library."""
    global _lib
    if _lib is not None:
        return _lib

    # Determine library name based on platform
    if os.name == "nt":
        lib_name = "libtensor_core_fallback.dll"
    else:
        lib_name = "libtensor_core_fallback.so"

    # Search paths
    search_paths = [
        Path(__file__).parent,
        Path(__file__).parent.parent / "common",
        Path(__file__).parent.parent.parent / "common",
    ]

    for base_path in search_paths:
        lib_path = base_path / lib_name
        if lib_path.exists():
            try:
                _lib = ctypes.CDLL(str(lib_path))
                _setup_function_signatures(_lib)
                return _lib
            except OSError as e:  # noqa: F841
                continue

    # Try loading from system path
    try:
        _lib = ctypes.CDLL(lib_name)
        _setup_function_signatures(_lib)
        return _lib
    except OSError:
        pass

    return None


def _get_library() -> Optional[ctypes.CDLL]:
    """Get the loaded library."""
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # ========================================================================
    # FLASH ATTENTION CPU FALLBACK
    # ========================================================================
    lib.flash_attention_cpu_fallback.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O (output)
        ctypes.c_int,  # batch
        ctypes.c_int,  # heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_int,  # causal
    ]
    lib.flash_attention_cpu_fallback.restype = None

    # ========================================================================
    # PAGGED ATTENTION CPU FALLBACK
    # ========================================================================
    lib.paged_attention_cpu_fallback.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K_cache
        ctypes.POINTER(ctypes.c_float),  # V_cache
        ctypes.POINTER(ctypes.c_int),  # block_table
        ctypes.POINTER(ctypes.c_float),  # O (output)
        ctypes.c_int,  # batch
        ctypes.c_int,  # heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_int,  # block_size
        ctypes.c_int,  # causal
    ]
    lib.paged_attention_cpu_fallback.restype = None

    # ========================================================================
    # TILED MATRIX MULTIPLICATION (AVX2)
    # ========================================================================
    lib.tiled_matmul_avx2.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # A
        ctypes.POINTER(ctypes.c_float),  # B
        ctypes.POINTER(ctypes.c_float),  # C (output)
        ctypes.c_int,  # M
        ctypes.c_int,  # K
        ctypes.c_int,  # N
    ]
    lib.tiled_matmul_avx2.restype = None

    # ========================================================================
    # TILED MATRIX MULTIPLICATION (AVX512)
    # ========================================================================
    lib.tiled_matmul_avx512.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # A
        ctypes.POINTER(ctypes.c_float),  # B
        ctypes.POINTER(ctypes.c_float),  # C (output)
        ctypes.c_int,  # M
        ctypes.c_int,  # K
        ctypes.c_int,  # N
    ]
    lib.tiled_matmul_avx512.restype = None

    # ========================================================================
    # TENSOR CORE MATMUL FALLBACK
    # ========================================================================
    lib.tensor_core_matmul_fallback.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # A
        ctypes.POINTER(ctypes.c_float),  # B
        ctypes.POINTER(ctypes.c_float),  # C (output)
        ctypes.c_int,  # M
        ctypes.c_int,  # K
        ctypes.c_int,  # N
    ]
    lib.tensor_core_matmul_fallback.restype = None

    # ========================================================================
    # BATCHED TENSOR CORE MATMUL
    # ========================================================================
    lib.batched_tensor_core_matmul.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # A_batch
        ctypes.POINTER(ctypes.c_float),  # B_batch
        ctypes.POINTER(ctypes.c_float),  # C_batch
        ctypes.c_int,  # batch
        ctypes.c_int,  # M
        ctypes.c_int,  # K
        ctypes.c_int,  # N
    ]
    lib.batched_tensor_core_matmul.restype = None

    # ========================================================================
    # TENSOR CORE MATMUL TRANSPOSED
    # ========================================================================
    lib.tensor_core_matmul_transposed.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # A
        ctypes.POINTER(ctypes.c_float),  # B
        ctypes.POINTER(ctypes.c_float),  # C (output)
        ctypes.c_int,  # M
        ctypes.c_int,  # K
        ctypes.c_int,  # N
    ]
    lib.tensor_core_matmul_transposed.restype = None

    # ========================================================================
    # VERSION
    # ========================================================================
    lib.get_tensor_core_fallback_version.argtypes = []
    lib.get_tensor_core_fallback_version.restype = ctypes.c_char_p


# ============================================================================
# FLASH ATTENTION CPU FALLBACK
# ============================================================================


def flash_attention_cpu_fallback(
    Q: List[float],
    K: List[float],
    V: List[float],
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = True,
) -> List[float]:
    """
    Flash Attention CPU fallback.

    Implements O(S²) reference attention for CPU when GPU is unavailable.
    WARNING: Slow for long sequences - use GPU Flash Attention when possible.

    Args:
        Q: Query matrix [batch, heads, seq_len, head_dim] (flattened)
        K: Key matrix [batch, heads, seq_len, head_dim] (flattened)
        V: Value matrix [batch, heads, seq_len, head_dim] (flattened)
        batch: Batch size
        heads: Number of attention heads
        seq_len: Sequence length
        head_dim: Dimension per head
        causal: If True, apply causal masking

    Returns:
        Output matrix [batch, heads, seq_len, head_dim] (flattened)
    """
    lib = _get_library()

    # Calculateste total size
    total_size = batch * heads * seq_len * head_dim

    # Allocate output
    output = [0.0] * total_size

    if lib is not None:
        # Convert to ctypes arrays
        Q_array = (ctypes.c_float * total_size)(*Q)
        K_array = (ctypes.c_float * total_size)(*K)
        V_array = (ctypes.c_float * total_size)(*V)
        O_array = (ctypes.c_float * total_size)(*output)

        # Call C++ function
        lib.flash_attention_cpu_fallback(
            Q_array, K_array, V_array, O_array, batch, heads, seq_len, head_dim, 1 if causal else 0
        )

        # Convert back to Python list
        output = list(O_array)
    else:
        # Python fallback
        output = _flash_attention_python(Q, K, V, batch, heads, seq_len, head_dim, causal)

    return output


# ============================================================================
# PAGGED ATTENTION CPU FALLBACK
# ============================================================================


def paged_attention_cpu_fallback(
    Q: List[float],
    K_cache: List[float],
    V_cache: List[float],
    block_table: List[int],
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    block_size: int,
    causal: bool = True,
) -> List[float]:
    """
    Paged Attention CPU fallback.

    Implements paged attention for CPU when GPU is unavailable.

    Args:
        Q: Query matrix [batch, heads, seq_len, head_dim] (flattened)
        K_cache: KV cache for keys [max_blocks, block_size, heads, head_dim] (flattened)
        V_cache: KV cache for values [max_blocks, block_size, heads, head_dim] (flattened)
        block_table: Block table [batch, max_blocks_per_seq]
        batch: Batch size
        heads: Number of attention heads
        seq_len: Sequence length
        head_dim: Dimension per head
        block_size: Block size
        causal: If True, apply causal masking

    Returns:
        Output matrix [batch, heads, seq_len, head_dim] (flattened)
    """
    lib = _get_library()

    # Calculateste total size
    total_size = batch * heads * seq_len * head_dim

    # Allocate output
    output = [0.0] * total_size

    if lib is not None:
        # Convert to ctypes arrays
        Q_array = (ctypes.c_float * total_size)(*Q)
        K_cache_array = (ctypes.c_float * len(K_cache))(*K_cache)
        V_cache_array = (ctypes.c_float * len(V_cache))(*V_cache)
        block_table_array = (ctypes.c_int * len(block_table))(*block_table)
        O_array = (ctypes.c_float * total_size)(*output)

        # Call C++ function
        lib.paged_attention_cpu_fallback(
            Q_array,
            K_cache_array,
            V_cache_array,
            block_table_array,
            O_array,
            batch,
            heads,
            seq_len,
            head_dim,
            block_size,
            1 if causal else 0,
        )

        # Convert back to Python list
        output = list(O_array)
    else:
        # Python fallback - not implemented, return zeros
        raise RuntimeError("Paged Attention CPU fallback requires C++ library")

    return output


# ============================================================================
# MATRIX MULTIPLICATION FALLBACKS
# ============================================================================


def tiled_matmul_avx2(A: List[float], B: List[float], M: int, K: int, N: int) -> List[float]:
    """
    Tiled matrix multiplication with AVX2 optimization.

    Args:
        A: Matrix A [M, K] (flattened)
        B: Matrix B [K, N] (flattened)
        M: Rows of A
        K: Columns of A / Rows of B
        N: Columns of B

    Returns:
        Matrix C = A @ B [M, N] (flattened)
    """
    lib = _get_library()

    total_size = M * N
    output = [0.0] * total_size

    if lib is not None:
        A_array = (ctypes.c_float * (M * K))(*A)
        B_array = (ctypes.c_float * (K * N))(*B)
        O_array = (ctypes.c_float * total_size)(*output)

        lib.tiled_matmul_avx2(A_array, B_array, O_array, M, K, N)
        output = list(O_array)
    else:
        # Python fallback
        output = _matmul_python(A, B, M, K, N)

    return output


def tensor_core_matmul_fallback(
    A: List[float], B: List[float], M: int, K: int, N: int
) -> List[float]:
    """
    Tensor Core matmul fallback for CPUs without Tensor Cores.

    Args:
        A: Matrix A [M, K] (flattened)
        B: Matrix B [K, N] (flattened)
        M: Rows of A
        K: Columns of A / Rows of B
        N: Columns of B

    Returns:
        Matrix C = A @ B [M, N] (flattened)
    """
    lib = _get_library()

    total_size = M * N
    output = [0.0] * total_size

    if lib is not None:
        A_array = (ctypes.c_float * (M * K))(*A)
        B_array = (ctypes.c_float * (K * N))(*B)
        O_array = (ctypes.c_float * total_size)(*output)

        lib.tensor_core_matmul_fallback(A_array, B_array, O_array, M, K, N)
        output = list(O_array)
    else:
        # Python fallback
        output = _matmul_python(A, B, M, K, N)

    return output


# ============================================================================
# PYTHON FALLBACKS
# ============================================================================


def _flash_attention_python(
    Q: List[float],
    K: List[float],
    V: List[float],
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool,
) -> List[float]:
    """Pure Python Flash Attention fallback."""
    import math

    scale = 1.0 / math.sqrt(float(head_dim))
    output = [0.0] * (batch * heads * seq_len * head_dim)

    for b in range(batch):
        for h in range(heads):
            base_offset = (b * heads + h) * seq_len * head_dim

            for s in range(seq_len):
                # Calculateste attention scores
                scores = []
                max_score = -1e20

                for t in range(seq_len):
                    if causal and s < t:
                        scores.append(-1e20)
                    else:
                        score = 0.0
                        for d in range(head_dim):
                            score += (
                                Q[base_offset + s * head_dim + d]
                                * K[base_offset + t * head_dim + d]
                            )
                        score *= scale
                        scores.append(score)

                    if scores[t] > max_score:
                        max_score = scores[t]

                # Softmax
                exp_scores = [
                    math.exp(score - max_score) if score > -1e19 else 0.0 for score in scores
                ]
                sum_exp = sum(exp_scores)
                inv_sum = 1.0 / (sum_exp + 1e-6)

                # Apply attention to values
                for d in range(head_dim):
                    result = 0.0
                    for t in range(seq_len):
                        weight = exp_scores[t] * inv_sum
                        result += weight * V[base_offset + t * head_dim + d]
                    output[base_offset + s * head_dim + d] = result

    return output


def _matmul_python(A: List[float], B: List[float], M: int, K: int, N: int) -> List[float]:
    """Pure Python matrix multiplication fallback."""
    output = [0.0] * (M * N)

    for m in range(M):
        for n in range(N):
            total = 0.0
            for k in range(K):
                total += A[m * K + k] * B[k * N + n]
            output[m * N + n] = total

    return output


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def get_version() -> str:
    """Get tensor_core_fallback library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallbacks)"
    version = lib.get_tensor_core_fallback_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    # Flash Attention
    "flash_attention_cpu_fallback",
    # Paged Attention
    "paged_attention_cpu_fallback",
    # Matrix Multiplication
    "tiled_matmul_avx2",
    "tensor_core_matmul_fallback",
    # Utility
    "get_version",
]
