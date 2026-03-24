"""
Tensor Permute - Python Wrapper

Provides fast tensor permutation between NCHW and NHWC formats,
plus tensor reshape operations.

Usage:
    from inference_pio.plugins.common import tensor_permute

    # NCHW to NHWC
    output = tensor_permute.permute_nchw_to_nhwc(input_data, N, C, H, W)

    # NHWC to NCHW
    output = tensor_permute.permute_nhwc_to_nchw(input_data, N, H, W, C)

    # Reshape
    output = tensor_permute.reshape_tensor(input_data, new_size)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

# ============================================================================
# C++ Library Loading
# ============================================================================

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ tensor_permute library."""
    global _lib

    if _lib is not None:
        return _lib

    possible_names = [
        "libtensor_permute.dll",
        "libtensor_permute.so",
        "tensor_permute.dll",
        "tensor_permute.so",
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

    # permute_nchw_to_nhwc(const float* input, float* output, int N, int C, int H, int W)
    lib.permute_nchw_to_nhwc.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.permute_nchw_to_nhwc.restype = None

    # permute_nhwc_to_nchw(const float* input, float* output, int N, int H, int W, int C)
    lib.permute_nhwc_to_nchw.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.permute_nhwc_to_nchw.restype = None

    # reshape_tensor(const float* input, float* output, int size)
    lib.reshape_tensor.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.reshape_tensor.restype = None

    # get_tensor_permute_version()
    lib.get_tensor_permute_version.argtypes = []
    lib.get_tensor_permute_version.restype = ctypes.c_char_p

    # get_parallel_threshold()
    lib.get_parallel_threshold.argtypes = []
    lib.get_parallel_threshold.restype = ctypes.c_int


# ============================================================================
# Public API
# ============================================================================


def permute_nchw_to_nhwc(
    input_data: List[float], N: int, C: int, H: int, W: int
) -> Optional[List[float]]:
    """
    Permute tensor from NCHW format to NHWC format.

    Args:
        input_data: Input tensor in NCHW format (flattened)
        N: Batch size
        C: Number of channels
        H: Height
        W: Width

    Returns:
        Output tensor in NHWC format (flattened), or None on failure
    """
    lib = _get_library()
    if lib is None:
        return _permute_nchw_to_nhwc_python(input_data, N, C, H, W)

    total_elements = N * C * H * W
    output = [0.0] * total_elements

    input_array = (ctypes.c_float * len(input_data))(*input_data)
    output_array = (ctypes.c_float * len(output))(*output)

    lib.permute_nchw_to_nhwc(input_array, output_array, N, C, H, W)

    return list(output_array)


def permute_nhwc_to_nchw(
    input_data: List[float], N: int, H: int, W: int, C: int
) -> Optional[List[float]]:
    """
    Permute tensor from NHWC format to NCHW format.

    Args:
        input_data: Input tensor in NHWC format (flattened)
        N: Batch size
        H: Height
        W: Width
        C: Number of channels

    Returns:
        Output tensor in NCHW format (flattened), or None on failure
    """
    lib = _get_library()
    if lib is None:
        return _permute_nhwc_to_nchw_python(input_data, N, H, W, C)

    total_elements = N * H * W * C
    output = [0.0] * total_elements

    input_array = (ctypes.c_float * len(input_data))(*input_data)
    output_array = (ctypes.c_float * len(output))(*output)

    lib.permute_nhwc_to_nchw(input_array, output_array, N, H, W, C)

    return list(output_array)


def reshape_tensor(input_data: List[float], size: int) -> Optional[List[float]]:
    """
    Reshape tensor by copying data.

    Args:
        input_data: Input tensor data (flattened)
        size: Number of elements to copy

    Returns:
        Output tensor data (flattened), or None on failure
    """
    lib = _get_library()
    if lib is None:
        return input_data[:size] if len(input_data) >= size else None

    output = [0.0] * size

    input_array = (ctypes.c_float * len(input_data))(*input_data)
    output_array = (ctypes.c_float * size)(*output)

    lib.reshape_tensor(input_array, output_array, size)

    return list(output_array)


def get_version() -> str:
    """Get tensor permute library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"

    version = lib.get_tensor_permute_version()
    return version.decode("utf-8") if version else "Unknown"


def get_parallel_threshold() -> int:
    """Get the parallel processing threshold."""
    lib = _get_library()
    if lib is None:
        return PARALLEL_THRESHOLD_PYTHON

    return lib.get_parallel_threshold()


# ============================================================================
# Python Fallback Implementations
# ============================================================================

PARALLEL_THRESHOLD_PYTHON = 4096


def _permute_nchw_to_nhwc_python(
    input_data: List[float], N: int, C: int, H: int, W: int
) -> List[float]:
    """Pure Python NCHW to NHWC permutation."""
    output = [0.0] * (N * H * W * C)

    for n in range(N):
        for h in range(H):
            for w in range(W):
                for c in range(C):
                    input_idx = n * C * H * W + c * H * W + h * W + w
                    output_idx = n * H * W * C + h * W * C + w * C + c
                    output[output_idx] = input_data[input_idx]

    return output


def _permute_nhwc_to_nchw_python(
    input_data: List[float], N: int, H: int, W: int, C: int
) -> List[float]:
    """Pure Python NHWC to NCHW permutation."""
    output = [0.0] * (N * C * H * W)

    for n in range(N):
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    input_idx = n * H * W * C + h * W * C + w * C + c
                    output_idx = n * C * H * W + c * H * W + h * W + w
                    output[output_idx] = input_data[input_idx]

    return output


# ============================================================================
# Module Info
# ============================================================================

__all__ = [
    "permute_nchw_to_nhwc",
    "permute_nhwc_to_nchw",
    "reshape_tensor",
    "get_version",
    "get_parallel_threshold",
]
