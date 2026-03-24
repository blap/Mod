"""
MRoPE - Multi-dimensional Rotary Position Embeddings - Python Wrapper

Provides interleaved rotary position embeddings for Qwen3-VL and similar models.

Usage:
    from inference_pio.plugins.common import mrope

    # Apply MRoPE
    mrope.apply_mrope(q, k, cos, sin, B, S, H, D)

    # Precompute sin/cos
    sin_out, cos_out = mrope.precompute_rope_sin_cos(max_pos, dim, theta)
"""

import ctypes
import math
from pathlib import Path
from typing import List, Optional, Tuple

# ============================================================================
# C++ Library Loading
# ============================================================================

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ mrope library."""
    global _lib

    if _lib is not None:
        return _lib

    possible_names = [
        "libmrope.dll",
        "libmrope.so",
        "mrope.dll",
        "mrope.so",
    ]

    search_paths = [
        Path(__file__).parent,
        Path(__file__).parent.parent / "core" / "engine",
    ]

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
    """Get the loaded library or None."""
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # apply_mrope(float* q, float* k, const float* cos, const float* sin, int B, int S, int H, int D)
    lib.apply_mrope.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.apply_mrope.restype = None

    # apply_rope_standard(float* q, float* k, const float* cos, const float* sin, int B, int S, int H, int D)
    lib.apply_rope_standard.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.apply_rope_standard.restype = None

    # precompute_rope_sin_cos(float* sin_out, float* cos_out, int max_pos, int dim, float theta)
    lib.precompute_rope_sin_cos.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.precompute_rope_sin_cos.restype = None

    # get_mrope_version()
    lib.get_mrope_version.argtypes = []
    lib.get_mrope_version.restype = ctypes.c_char_p


# ============================================================================
# Public API
# ============================================================================


def apply_mrope(
    q: List[float],
    k: List[float],
    cos: List[float],
    sin: List[float],
    B: int,
    S: int,
    H: int,
    D: int,
) -> Tuple[List[float], List[float]]:
    """
    Apply interleaved MRoPE to query and key tensors.

    Args:
        q: Query tensor [B, S, H, D] (flattened)
        k: Key tensor [B, S, H, D] (flattened)
        cos: Cosine values [S, D/2] (flattened)
        sin: Sine values [S, D/2] (flattened)
        B: Batch size
        S: Sequence length
        H: Number of heads
        D: Head dimension

    Returns:
        Tuple of (rotated_q, rotated_k)
    """
    lib = _get_library()

    q_out = q.copy()
    k_out = k.copy()

    if lib is not None:
        q_array = (ctypes.c_float * len(q_out))(*q_out)
        k_array = (ctypes.c_float * len(k_out))(*k_out)
        cos_array = (ctypes.c_float * len(cos))(*cos)
        sin_array = (ctypes.c_float * len(sin))(*sin)

        lib.apply_mrope(q_array, k_array, cos_array, sin_array, B, S, H, D)

        q_out = list(q_array)
        k_out = list(k_array)
    else:
        # Python fallback
        q_out, k_out = _apply_mrope_python(q, k, cos, sin, B, S, H, D)

    return q_out, k_out


def apply_rope_standard(
    q: List[float],
    k: List[float],
    cos: List[float],
    sin: List[float],
    B: int,
    S: int,
    H: int,
    D: int,
) -> Tuple[List[float], List[float]]:
    """
    Apply standard RoPE to query and key tensors.

    Args:
        q: Query tensor [B, S, H, D] (flattened)
        k: Key tensor [B, S, H, D] (flattened)
        cos: Cosine values [S, D/2] (flattened)
        sin: Sine values [S, D/2] (flattened)
        B: Batch size
        S: Sequence length
        H: Number of heads
        D: Head dimension

    Returns:
        Tuple of (rotated_q, rotated_k)
    """
    lib = _get_library()

    q_out = q.copy()
    k_out = k.copy()

    if lib is not None:
        q_array = (ctypes.c_float * len(q_out))(*q_out)
        k_array = (ctypes.c_float * len(k_out))(*k_out)
        cos_array = (ctypes.c_float * len(cos))(*cos)
        sin_array = (ctypes.c_float * len(sin))(*sin)

        lib.apply_rope_standard(q_array, k_array, cos_array, sin_array, B, S, H, D)

        q_out = list(q_array)
        k_out = list(k_array)
    else:
        q_out, k_out = _apply_rope_standard_python(q, k, cos, sin, B, S, H, D)

    return q_out, k_out


def precompute_rope_sin_cos(
    max_pos: int, dim: int, theta: float = 10000.0
) -> Tuple[List[float], List[float]]:
    """
    Precompute sin and cos tables for rotary position embeddings.

    Args:
        max_pos: Maximum position (sequence length)
        dim: Dimension (D/2 for RoPE)
        theta: Base frequency (default 10000.0)

    Returns:
        Tuple of (sin_table, cos_table)
    """
    lib = _get_library()

    sin_out = [0.0] * (max_pos * dim)
    cos_out = [0.0] * (max_pos * dim)

    if lib is not None:
        sin_array = (ctypes.c_float * len(sin_out))(*sin_out)
        cos_array = (ctypes.c_float * len(cos_out))(*cos_out)

        lib.precompute_rope_sin_cos(sin_array, cos_array, max_pos, dim, theta)

        sin_out = list(sin_array)
        cos_out = list(cos_array)
    else:
        sin_out, cos_out = _precompute_rope_sin_cos_python(max_pos, dim, theta)

    return sin_out, cos_out


def get_version() -> str:
    """Get mrope library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"

    version = lib.get_mrope_version()
    return version.decode("utf-8") if version else "Unknown"


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _apply_mrope_python(
    q: List[float],
    k: List[float],
    cos: List[float],
    sin: List[float],
    B: int,
    S: int,
    H: int,
    D: int,
) -> Tuple[List[float], List[float]]:
    """Pure Python MRoPE application."""
    q_out = q.copy()
    k_out = k.copy()
    half_d = D // 2

    for b in range(B):
        for s in range(S):
            for h in range(H):
                base_idx = (b * S * H + s * H + h) * D

                for d in range(half_d):
                    q_idx = base_idx + d
                    k_idx = base_idx + d

                    q_real = q_out[q_idx]
                    q_imag = q_out[q_idx + half_d]
                    k_real = k_out[k_idx]
                    k_imag = k_out[k_idx + half_d]

                    cos_val = cos[s * half_d + d]
                    sin_val = sin[s * half_d + d]

                    q_out[q_idx] = q_real * cos_val - q_imag * sin_val
                    q_out[q_idx + half_d] = q_real * sin_val + q_imag * cos_val

                    k_out[k_idx] = k_real * cos_val - k_imag * sin_val
                    k_out[k_idx + half_d] = k_real * sin_val + k_imag * cos_val

    return q_out, k_out


def _apply_rope_standard_python(
    q: List[float],
    k: List[float],
    cos: List[float],
    sin: List[float],
    B: int,
    S: int,
    H: int,
    D: int,
) -> Tuple[List[float], List[float]]:
    """Pure Python standard RoPE application."""
    q_out = q.copy()
    k_out = k.copy()
    half_d = D // 2

    for b in range(B):
        for s in range(S):
            for h in range(H):
                base_idx = (b * S * H + s * H + h) * D

                for d in range(half_d):
                    idx1 = base_idx + 2 * d
                    idx2 = base_idx + 2 * d + 1

                    q_real = q_out[idx1]
                    q_imag = q_out[idx2]
                    k_real = k_out[idx1]
                    k_imag = k_out[idx2]

                    cos_val = cos[s * half_d + d]
                    sin_val = sin[s * half_d + d]

                    q_out[idx1] = q_real * cos_val - q_imag * sin_val
                    q_out[idx2] = q_real * sin_val + q_imag * cos_val

                    k_out[idx1] = k_real * cos_val - k_imag * sin_val
                    k_out[idx2] = k_real * sin_val + k_imag * cos_val

    return q_out, k_out


def _precompute_rope_sin_cos_python(
    max_pos: int, dim: int, theta: float
) -> Tuple[List[float], List[float]]:
    """Pure Python sin/cos precomputation."""
    sin_out = []
    cos_out = []

    for i in range(max_pos):
        for j in range(dim):
            freq = 1.0 / (theta ** (2.0 * j / dim))
            angle = i * freq
            sin_out.append(math.sin(angle))
            cos_out.append(math.cos(angle))

    return sin_out, cos_out


# ============================================================================
# Module Info
# ============================================================================

__all__ = [
    "apply_mrope",
    "apply_rope_standard",
    "precompute_rope_sin_cos",
    "get_version",
]
