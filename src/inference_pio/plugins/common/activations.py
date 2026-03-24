"""
Activation Functions - Python Wrapper

Provides SiLU, GELU, ReLU and other activation functions.

Usage:
    from inference_pio.plugins.common import activations

    # SiLU activation
    output = activations.silu_activation(input)

    # GELU activation
    output = activations.gelu_activation(input)

    # ReLU activation
    output = activations.relu_activation(input)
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

    possible_names = [
        "libactivations.dll",
        "libactivations.so",
        "activations.dll",
        "activations.so",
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
    lib.silu_activation.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.silu_activation.restype = None
    lib.gelu_activation.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.gelu_activation.restype = None
    lib.relu_activation.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.relu_activation.restype = None
    lib.get_activations_version.argtypes = []
    lib.get_activations_version.restype = ctypes.c_char_p


def silu_activation(input_data: List[float]) -> Optional[List[float]]:
    """SiLU (Sigmoid Linear Unit) activation: x * sigmoid(x)"""
    lib = _get_library()
    output = [0.0] * len(input_data)

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)
        lib.silu_activation(input_array, output_array, len(input_data))
        output = list(output_array)
    else:
        output = _silu_python(input_data)

    return output


def gelu_activation(input_data: List[float]) -> Optional[List[float]]:
    """GELU (Gaussian Errorr Linear Unit) activation."""
    lib = _get_library()
    output = [0.0] * len(input_data)

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)
        lib.gelu_activation(input_array, output_array, len(input_data))
        output = list(output_array)
    else:
        output = _gelu_python(input_data)

    return output


def relu_activation(input_data: List[float]) -> Optional[List[float]]:
    """ReLU (Rectified Linear Unit) activation: max(0, x)"""
    lib = _get_library()
    output = [0.0] * len(input_data)

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)
        lib.relu_activation(input_array, output_array, len(input_data))
        output = list(output_array)
    else:
        output = _relu_python(input_data)

    return output


def _silu_python(input_data: List[float]) -> List[float]:
    """Pure Python SiLU."""
    return [x / (1.0 + math.exp(-x)) for x in input_data]


def _gelu_python(input_data: List[float]) -> List[float]:
    """Pure Python GELU (approximate)."""
    SQRT_2_OVER_PI = 0.7978845608028654
    COEF = 0.044715
    result = []
    for x in input_data:
        x_cubed = x * x * x
        inner = SQRT_2_OVER_PI * (x + COEF * x_cubed)
        tanh_val = math.tanh(inner)
        cdf = 0.5 * (1.0 + tanh_val)
        result.append(x * cdf)
    return result


def _relu_python(input_data: List[float]) -> List[float]:
    """Pure Python ReLU."""
    return [max(0.0, x) for x in input_data]


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_activations_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = ["silu_activation", "gelu_activation", "relu_activation", "get_version"]
