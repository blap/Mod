"""
Position Embeddings - Python Wrapper

Provides precomputed sin/cos tables for rotary position embeddings.

Usage:
    from inference_pio.plugins.common import position_embed

    # Precompute sin/cos
    sin_out, cos_out = position_embed.precompute_sin_cos(max_pos, dim, theta)
"""

import ctypes
import math
from pathlib import Path
from typing import List, Optional, Tuple

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libposition_embed.dll",
        "libposition_embed.so",
        "position_embed.dll",
        "position_embed.so",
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
    lib.precompute_sin_cos.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.precompute_sin_cos.restype = None
    lib.get_position_embed_version.argtypes = []
    lib.get_position_embed_version.restype = ctypes.c_char_p


def precompute_sin_cos(
    max_pos: int, dim: int, theta: float = 10000.0
) -> Tuple[List[float], List[float]]:
    """Precompute sin and cos tables for position embeddings."""
    lib = _get_library()

    sin_out = [0.0] * (max_pos * dim)
    cos_out = [0.0] * (max_pos * dim)

    if lib is not None:
        sin_array = (ctypes.c_float * len(sin_out))(*sin_out)
        cos_array = (ctypes.c_float * len(cos_out))(*cos_out)
        lib.precompute_sin_cos(sin_array, cos_array, max_pos, dim, theta)
        sin_out = list(sin_array)
        cos_out = list(cos_array)
    else:
        sin_out, cos_out = _precompute_sin_cos_python(max_pos, dim, theta)

    return sin_out, cos_out


def _precompute_sin_cos_python(
    max_pos: int, dim: int, theta: float
) -> Tuple[List[float], List[float]]:
    """Pure Python sin/cos precomputation."""
    sin_out = []
    cos_out = []

    for i in range(max_pos):
        for j in range(dim):
            freq = 1.0 / math.pow(theta, (2.0 * j) / dim)
            angle = i * freq
            sin_out.append(math.sin(angle))
            cos_out.append(math.cos(angle))

    return sin_out, cos_out


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_position_embed_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = ["precompute_sin_cos", "get_version"]
