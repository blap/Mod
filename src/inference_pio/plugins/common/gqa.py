"""
GQA - Grouped Query Attention - Python Wrapper

Provides KV head repetition for Grouped Query Attention.

Usage:
    from inference_pio.plugins.common import gqa

    # Repeat KV heads
    gqa.repeat_kv_heads(kv, B, S, KV_H, D, n_rep)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ gqa library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = ["libgqa.dll", "libgqa.so", "gqa.dll", "gqa.so"]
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
    lib.repeat_kv_heads.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # kv_input
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,  # B, S, KV_H, D, n_rep
        ctypes.POINTER(ctypes.c_float),  # kv_output
    ]
    lib.repeat_kv_heads.restype = None
    lib.get_gqa_version.argtypes = []
    lib.get_gqa_version.restype = ctypes.c_char_p


def repeat_kv_heads(
    kv: List[float], B: int, S: int, KV_H: int, D: int, n_rep: int
) -> Optional[List[float]]:
    """Repeat KV heads for Grouped Query Attention."""
    lib = _get_library()

    # Calculate output size (H = KV_H * n_rep)
    H = KV_H * n_rep
    total_out = B * S * H * D
    kv_out = [0.0] * total_out

    if lib is not None:
        # C++ library modifies output array in-place
        kv_array = (ctypes.c_float * len(kv))(*kv)
        out_array = (ctypes.c_float * total_out)()
        lib.repeat_kv_heads(kv_array, B, S, KV_H, D, n_rep, out_array)
        kv_out = list(out_array)
    else:
        # Python fallback
        kv_out = _repeat_kv_heads_python(kv, B, S, KV_H, D, n_rep)

    return kv_out


def _repeat_kv_heads_python(
    kv: List[float], B: int, S: int, KV_H: int, D: int, n_rep: int
) -> List[float]:
    """Pure Python KV head repetition."""
    total_out = B * S * KV_H * n_rep * D
    output = [0.0] * total_out

    for b in range(B):
        for s in range(S):
            for kv_h in range(KV_H):
                for rep in range(n_rep):
                    out_base = (b * S * KV_H * n_rep + s * KV_H * n_rep + kv_h * n_rep + rep) * D
                    in_base = (b * S * KV_H + s * KV_H + kv_h) * D
                    for d in range(D):
                        output[out_base + d] = kv[in_base + d]

    return output


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_gqa_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = ["repeat_kv_heads", "get_version"]
