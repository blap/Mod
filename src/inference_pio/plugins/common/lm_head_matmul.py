"""
LM Head MatMul - Tied Embedding Matrix Multiplication - Python Wrapper

Provides efficient matrix multiplication for the tied LM head layer,
where logits = hidden @ embed_tokens.T

Usage:
    from inference_pio.plugins.common import lm_head_matmul

    # Compute logits
    logits = lm_head_matmul.lm_head_matmul(hidden, embed_weights, batch, seq, hidden_size, vocab_size)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ lm_head_matmul library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "liblm_head_matmul.dll",
        "liblm_head_matmul.so",
        "lm_head_matmul.dll",
        "lm_head_matmul.so",
    ]
    search_paths = [Path(__file__).parent]

    for base_path in search_paths:
        for name in possible_names:
            lib_path = base_path / name
            if lib_path.exists():
                try:
                    _lib = ctypes.CDLL(str(lib_path))
                    _setup_function_signatures(_lib)
                    return _lib
                except OSError:
                    pass
    return None


def _get_library() -> Optional[ctypes.CDLL]:
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""
    # lm_head_matmul
    lib.lm_head_matmul.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.lm_head_matmul.restype = None

    # lm_head_matmul_small_batch
    lib.lm_head_matmul_small_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.lm_head_matmul_small_batch.restype = None

    # lm_head_matmul_with_bias
    lib.lm_head_matmul_with_bias.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.lm_head_matmul_with_bias.restype = None

    # lm_head_matmul_scaled
    lib.lm_head_matmul_scaled.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.lm_head_matmul_scaled.restype = None

    # Version
    lib.get_lm_head_matmul_version.argtypes = []
    lib.get_lm_head_matmul_version.restype = ctypes.c_char_p


def lm_head_matmul(
    hidden: List[float],
    embed_weights: List[float],
    batch: int,
    seq: int,
    hidden_size: int,
    vocab_size: int,
) -> Optional[List[float]]:
    """
    Compute logits = hidden @ embed_tokens.T

    Args:
        hidden: Input hidden states [batch, seq, hidden_size]
        embed_weights: Embedding matrix [vocab_size, hidden_size]
        batch: Batch size
        seq: Sequence length
        hidden_size: Hidden dimension
        vocab_size: Vocabulary size

    Returns:
        Output logits [batch, seq, vocab_size]
    """
    lib = _get_library()

    output_size = batch * seq * vocab_size
    output = [0.0] * output_size

    if lib is not None:
        hidden_array = (ctypes.c_float * len(hidden))(*hidden)
        weights_array = (ctypes.c_float * len(embed_weights))(*embed_weights)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.lm_head_matmul(
            hidden_array, weights_array, output_array, batch, seq, hidden_size, vocab_size
        )
        output = list(output_array)
    else:
        output = _lm_head_matmul_python(hidden, embed_weights, batch, seq, hidden_size, vocab_size)

    return output


def lm_head_matmul_small_batch(
    hidden: List[float], embed_weights: List[float], seq: int, hidden_size: int, vocab_size: int
) -> Optional[List[float]]:
    """
    Optimized version for small batch (typical inference scenario).

    Assumes batch=1 for optimization.

    Args:
        hidden: Input hidden states [seq, hidden_size]
        embed_weights: Embedding matrix [vocab_size, hidden_size]
        seq: Sequence length
        hidden_size: Hidden dimension
        vocab_size: Vocabulary size

    Returns:
        Output logits [seq, vocab_size]
    """
    lib = _get_library()

    output_size = seq * vocab_size
    output = [0.0] * output_size

    if lib is not None:
        hidden_array = (ctypes.c_float * len(hidden))(*hidden)
        weights_array = (ctypes.c_float * len(embed_weights))(*embed_weights)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.lm_head_matmul_small_batch(
            hidden_array, weights_array, output_array, seq, hidden_size, vocab_size
        )
        output = list(output_array)
    else:
        # Fallback to standard version with batch=1
        output = _lm_head_matmul_python(hidden, embed_weights, 1, seq, hidden_size, vocab_size)

    return output


def lm_head_matmul_with_bias(
    hidden: List[float],
    embed_weights: List[float],
    bias: List[float],
    batch: int,
    seq: int,
    hidden_size: int,
    vocab_size: int,
) -> Optional[List[float]]:
    """
    Compute logits = hidden @ embed_tokens.T + bias

    Args:
        hidden: Input hidden states [batch, seq, hidden_size]
        embed_weights: Embedding matrix [vocab_size, hidden_size]
        bias: Bias vector [vocab_size]
        batch: Batch size
        seq: Sequence length
        hidden_size: Hidden dimension
        vocab_size: Vocabulary size

    Returns:
        Output logits [batch, seq, vocab_size]
    """
    lib = _get_library()

    output_size = batch * seq * vocab_size
    output = [0.0] * output_size

    if lib is not None:
        hidden_array = (ctypes.c_float * len(hidden))(*hidden)
        weights_array = (ctypes.c_float * len(embed_weights))(*embed_weights)
        bias_array = (ctypes.c_float * len(bias))(*bias)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.lm_head_matmul_with_bias(
            hidden_array,
            weights_array,
            bias_array,
            output_array,
            batch,
            seq,
            hidden_size,
            vocab_size,
        )
        output = list(output_array)
    else:
        output = _lm_head_matmul_with_bias_python(
            hidden, embed_weights, bias, batch, seq, hidden_size, vocab_size
        )

    return output


def lm_head_matmul_scaled(
    hidden: List[float],
    embed_weights: List[float],
    batch: int,
    seq: int,
    hidden_size: int,
    vocab_size: int,
    scale: float = 1.0,
) -> Optional[List[float]]:
    """
    Compute logits = (hidden @ embed_tokens.T) * scale

    Args:
        hidden: Input hidden states [batch, seq, hidden_size]
        embed_weights: Embedding matrix [vocab_size, hidden_size]
        batch: Batch size
        seq: Sequence length
        hidden_size: Hidden dimension
        vocab_size: Vocabulary size
        scale: Output scaling factor

    Returns:
        Output logits [batch, seq, vocab_size]
    """
    lib = _get_library()

    output_size = batch * seq * vocab_size
    output = [0.0] * output_size

    if lib is not None:
        hidden_array = (ctypes.c_float * len(hidden))(*hidden)
        weights_array = (ctypes.c_float * len(embed_weights))(*embed_weights)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.lm_head_matmul_scaled(
            hidden_array, weights_array, output_array, batch, seq, hidden_size, vocab_size, scale
        )
        output = list(output_array)
    else:
        output = _lm_head_matmul_scaled_python(
            hidden, embed_weights, batch, seq, hidden_size, vocab_size, scale
        )

    return output


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _lm_head_matmul_python(
    hidden: List[float],
    embed_weights: List[float],
    batch: int,
    seq: int,
    hidden_size: int,
    vocab_size: int,
) -> List[float]:
    """Pure Python LM head matmul."""
    output_size = batch * seq * vocab_size
    output = [0.0] * output_size

    for b in range(batch):
        for s in range(seq):
            for v in range(vocab_size):
                sum_val = 0.0
                hidden_base = (b * seq + s) * hidden_size
                weight_base = v * hidden_size

                for h in range(hidden_size):
                    sum_val += hidden[hidden_base + h] * embed_weights[weight_base + h]

                output[(b * seq + s) * vocab_size + v] = sum_val

    return output


def _lm_head_matmul_with_bias_python(
    hidden: List[float],
    embed_weights: List[float],
    bias: List[float],
    batch: int,
    seq: int,
    hidden_size: int,
    vocab_size: int,
) -> List[float]:
    """Pure Python LM head matmul with bias."""
    output_size = batch * seq * vocab_size
    output = [0.0] * output_size

    for b in range(batch):
        for s in range(seq):
            for v in range(vocab_size):
                sum_val = 0.0
                hidden_base = (b * seq + s) * hidden_size
                weight_base = v * hidden_size

                for h in range(hidden_size):
                    sum_val += hidden[hidden_base + h] * embed_weights[weight_base + h]

                output[(b * seq + s) * vocab_size + v] = sum_val + bias[v]

    return output


def _lm_head_matmul_scaled_python(
    hidden: List[float],
    embed_weights: List[float],
    batch: int,
    seq: int,
    hidden_size: int,
    vocab_size: int,
    scale: float,
) -> List[float]:
    """Pure Python LM head matmul with scale."""
    output_size = batch * seq * vocab_size
    output = [0.0] * output_size

    for b in range(batch):
        for s in range(seq):
            for v in range(vocab_size):
                sum_val = 0.0
                hidden_base = (b * seq + s) * hidden_size
                weight_base = v * hidden_size

                for h in range(hidden_size):
                    sum_val += hidden[hidden_base + h] * embed_weights[weight_base + h]

                output[(b * seq + s) * vocab_size + v] = sum_val * scale

    return output


def get_version() -> str:
    """Get lm_head_matmul library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_lm_head_matmul_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "lm_head_matmul",
    "lm_head_matmul_small_batch",
    "lm_head_matmul_with_bias",
    "lm_head_matmul_scaled",
    "get_version",
]
