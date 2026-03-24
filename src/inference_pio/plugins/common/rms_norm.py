"""
RMSNorm - Python Wrapper

Provides Root Mean Square Layer Normalization.

Usage:
    from inference_pio.plugins.common import rms_norm

    # RMSNorm
    output = rms_norm.rms_norm(input, weight, rows, cols, eps)
"""

import ctypes
import math
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib

    possible_names = ["librms_norm.dll", "librms_norm.so", "rms_norm.dll", "rms_norm.so"]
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
    lib.rms_norm.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.rms_norm.restype = None
    lib.get_rms_norm_version.argtypes = []
    lib.get_rms_norm_version.restype = ctypes.c_char_p


def rms_norm(
    input_data: List[float], weight: List[float], rows: int, cols: int, eps: float = 1e-6
) -> Optional[List[float]]:
    """RMSNorm: normalize using root mean square."""
    lib = _get_library()
    output = [0.0] * len(input_data)

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)
        weight_array = (ctypes.c_float * len(weight))(*weight)
        lib.rms_norm(input_array, output_array, weight_array, rows, cols, eps)
        output = list(output_array)
    else:
        output = _rms_norm_python(input_data, weight, rows, cols, eps)

    return output


def _rms_norm_python(
    input_data: List[float], weight: List[float], rows: int, cols: int, eps: float
) -> List[float]:
    """Pure Python RMSNorm."""
    output = []

    for r in range(rows):
        row_start = r * cols
        row = input_data[row_start : row_start + cols]

        # Compute RMS
        sum_sq = sum(x * x for x in row)
        rms = math.sqrt(sum_sq / cols + eps)

        # Normalize and scale
        for c in range(cols):
            output.append((row[c] / rms) * weight[c])

    return output


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_rms_norm_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = ["rms_norm", "get_version"]
