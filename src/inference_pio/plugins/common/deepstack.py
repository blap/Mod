"""
DeepStack - Sequence Repetition - Python Wrapper

Provides sequence repetition operations for multi-modal models.

Usage:
    from inference_pio.plugins.common import deepstack

    # Repeat sequence
    output = deepstack.repeat_sequence(input, B, S, H, D, repeat_times)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib

    possible_names = ["libdeepstack.dll", "libdeepstack.so", "deepstack.dll", "deepstack.so"]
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
    lib.repeat_sequence.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.repeat_sequence.restype = None
    lib.get_deepstack_version.argtypes = []
    lib.get_deepstack_version.restype = ctypes.c_char_p


def repeat_sequence(
    input_data: List[float], B: int, S: int, H: int, D: int, repeat_times: int
) -> Optional[List[float]]:
    """Repeat sequence elements along the sequence dimension."""
    lib = _get_library()

    output_size = B * S * repeat_times * H * D
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)
        lib.repeat_sequence(input_array, output_array, B, S, H, D, repeat_times)
        output = list(output_array)
    else:
        output = _repeat_sequence_python(input_data, B, S, H, D, repeat_times)

    return output


def _repeat_sequence_python(
    input_data: List[float], B: int, S: int, H: int, D: int, repeat_times: int
) -> List[float]:
    """Pure Python sequence repetition."""
    output_size = B * S * repeat_times * H * D
    output = [0.0] * output_size

    for b in range(B):
        for h in range(H):
            for d in range(D):
                for s in range(S):
                    in_idx = ((b * S + s) * H + h) * D + d
                    value = input_data[in_idx]
                    for rep in range(repeat_times):
                        out_s = s * repeat_times + rep
                        out_idx = ((b * S * repeat_times + out_s) * H + h) * D + d
                        output[out_idx] = value

    return output


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_deepstack_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = ["repeat_sequence", "get_version"]
