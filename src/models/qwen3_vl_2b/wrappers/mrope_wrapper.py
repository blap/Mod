"""
MRoPE - Multi-dimensional Rotary Position Embeddings

Python wrapper for C++ mrope.dll implementation.

Usage:
    from inference_pio.models.qwen3_vl_2b.ops import mrope

    # Apply MRoPE to Q and K tensors
    mrope.apply_mrope(q_list, k_list, B, H, S, D, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, position_ids)

    # Precompute sin/cos tables
    cos, sin = mrope.precompute_rope_sin_cos(max_pos, dim, theta)
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Tuple

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ mrope library."""
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libmrope.dll" if os.name == "nt" else "libmrope.so"
    lib_path = Path(__file__).parent / lib_name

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

    # apply_mrope
    lib.apply_mrope.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # q
        ctypes.POINTER(ctypes.c_float),  # k
        ctypes.c_int,  # B
        ctypes.c_int,  # H
        ctypes.c_int,  # S
        ctypes.c_int,  # D
        ctypes.POINTER(ctypes.c_float),  # cos_t
        ctypes.POINTER(ctypes.c_float),  # sin_t
        ctypes.POINTER(ctypes.c_float),  # cos_h
        ctypes.POINTER(ctypes.c_float),  # sin_h
        ctypes.POINTER(ctypes.c_float),  # cos_w
        ctypes.POINTER(ctypes.c_float),  # sin_w
        ctypes.POINTER(ctypes.c_int),  # position_ids
    ]
    lib.apply_mrope.restype = None

    # apply_rope_standard
    lib.apply_rope_standard.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # q
        ctypes.POINTER(ctypes.c_float),  # k
        ctypes.c_int,  # B
        ctypes.c_int,  # H
        ctypes.c_int,  # S
        ctypes.c_int,  # D
        ctypes.POINTER(ctypes.c_float),  # cos
        ctypes.POINTER(ctypes.c_float),  # sin
    ]
    lib.apply_rope_standard.restype = None

    # apply_rope_query_only
    lib.apply_rope_query_only.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # q
        ctypes.c_int,  # B
        ctypes.c_int,  # H
        ctypes.c_int,  # S
        ctypes.c_int,  # D
        ctypes.POINTER(ctypes.c_float),  # cos
        ctypes.POINTER(ctypes.c_float),  # sin
    ]
    lib.apply_rope_query_only.restype = None

    # precompute_rope_sin_cos
    lib.precompute_rope_sin_cos.argtypes = [
        ctypes.c_int,  # max_pos
        ctypes.c_int,  # dim
        ctypes.c_float,  # theta
        ctypes.POINTER(ctypes.c_float),  # cos_out
        ctypes.POINTER(ctypes.c_float),  # sin_out
    ]
    lib.precompute_rope_sin_cos.restype = None

    # precompute_rope_sin_cos_custom
    lib.precompute_rope_sin_cos_custom.argtypes = [
        ctypes.c_int,  # max_pos
        ctypes.c_int,  # dim
        ctypes.c_float,  # theta
        ctypes.POINTER(ctypes.c_float),  # cos_out
        ctypes.POINTER(ctypes.c_float),  # sin_out
    ]
    lib.precompute_rope_sin_cos_custom.restype = None

    # get_mrope_version
    lib.get_mrope_version.argtypes = []
    lib.get_mrope_version.restype = ctypes.c_char_p


def apply_mrope(
    q: List[float],
    k: List[float],
    B: int,
    H: int,
    S: int,
    D: int,
    cos_t: List[float],
    sin_t: List[float],
    cos_h: List[float],
    sin_h: List[float],
    cos_w: List[float],
    sin_w: List[float],
    position_ids: List[int],
) -> Tuple[List[float], List[float]]:
    """
    Apply Multi-dimensional RoPE to Q and K tensors.

    Args:
        q: Query tensor [B, H, S, D] (flattened)
        k: Key tensor [B, H, S, D] (flattened)
        B: Batch size
        H: Number of heads
        S: Sequence length
        D: Head dimension
        cos_t: Cosine table for temporal dimension
        sin_t: Sine table for temporal dimension
        cos_h: Cosine table for height dimension
        sin_h: Sine table for height dimension
        cos_w: Cosine table for width dimension
        sin_w: Sine table for width dimension
        position_ids: Position IDs [S, 3] (flattened)

    Returns:
        Tuple of (rotated_q, rotated_k)
    """
    lib = _get_library()

    # Make copies to avoid modifying input
    q_out = list(q)
    k_out = list(k)

    if lib is not None:
        q_array = (ctypes.c_float * len(q))(*q_out)
        k_array = (ctypes.c_float * len(k))(*k_out)
        cos_t_array = (ctypes.c_float * len(cos_t))(*cos_t)
        sin_t_array = (ctypes.c_float * len(sin_t))(*sin_t)
        cos_h_array = (ctypes.c_float * len(cos_h))(*cos_h)
        sin_h_array = (ctypes.c_float * len(sin_h))(*sin_h)
        cos_w_array = (ctypes.c_float * len(cos_w))(*cos_w)
        sin_w_array = (ctypes.c_float * len(sin_w))(*sin_w)
        pos_array = (ctypes.c_int * len(position_ids))(*position_ids)

        lib.apply_mrope(
            q_array,
            k_array,
            B,
            H,
            S,
            D,
            cos_t_array,
            sin_t_array,
            cos_h_array,
            sin_h_array,
            cos_w_array,
            sin_w_array,
            pos_array,
        )

        return list(q_array), list(k_array)
    else:
        # Python fallback - not implemented, return original
        return q_out, k_out


def apply_rope(
    q: List[float],
    k: List[float],
    B: int,
    H: int,
    S: int,
    D: int,
    cos: List[float],
    sin: List[float],
) -> Tuple[List[float], List[float]]:
    """
    Apply standard RoPE to Q and K tensors.

    Args:
        q: Query tensor [B, H, S, D] (flattened)
        k: Key tensor [B, H, S, D] (flattened)
        B: Batch size
        H: Number of heads
        S: Sequence length
        D: Head dimension
        cos: Cosine table [max_pos, D/2]
        sin: Sine table [max_pos, D/2]

    Returns:
        Tuple of (rotated_q, rotated_k)
    """
    lib = _get_library()

    q_out = list(q)
    k_out = list(k)

    if lib is not None:
        q_array = (ctypes.c_float * len(q))(*q_out)
        k_array = (ctypes.c_float * len(k))(*k_out)
        cos_array = (ctypes.c_float * len(cos))(*cos)
        sin_array = (ctypes.c_float * len(sin))(*sin)

        lib.apply_rope_standard(q_array, k_array, B, H, S, D, cos_array, sin_array)

        return list(q_array), list(k_array)
    else:
        return q_out, k_out


def precompute_rope_sin_cos(
    max_pos: int, dim: int, theta: float = 10000.0
) -> Tuple[List[float], List[float]]:
    """
    Precompute sine and cosine tables for RoPE.

    Args:
        max_pos: Maximum position
        dim: Dimension (should be D/2)
        theta: RoPE theta parameter

    Returns:
        Tuple of (cos_table, sin_table)
    """
    lib = _get_library()

    cos_out = [0.0] * (max_pos * dim)
    sin_out = [0.0] * (max_pos * dim)

    if lib is not None:
        cos_array = (ctypes.c_float * len(cos_out))(*cos_out)
        sin_array = (ctypes.c_float * len(sin_out))(*sin_out)

        lib.precompute_rope_sin_cos(max_pos, dim, theta, cos_array, sin_array)

        return list(cos_array), list(sin_array)
    else:
        # Python fallback
        return _precompute_rope_python(max_pos, dim, theta)


def _precompute_rope_python(
    max_pos: int, dim: int, theta: float = 10000.0
) -> Tuple[List[float], List[float]]:
    """Python fallback for RoPE precomputation."""
    import math

    cos_out = []
    sin_out = []

    for pos in range(max_pos):
        for i in range(dim):
            freq = 1.0 / (theta ** (2.0 * i / dim))
            angle = pos * freq
            cos_out.append(math.cos(angle))
            sin_out.append(math.sin(angle))

    return cos_out, sin_out


def get_version() -> str:
    """Get mrope library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallbacks)"
    version = lib.get_mrope_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "apply_mrope",
    "apply_rope",
    "precompute_rope_sin_cos",
    "get_version",
]
