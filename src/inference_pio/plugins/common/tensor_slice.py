"""
Tensor Slice - 4D/2D Tensor Slicing with Permutation - Python Wrapper

Provides efficient tensor slicing operations for vision models,
including NCHW to NHWC permutation and arbitrary region extraction.

Usage:
    from inference_pio.plugins.common import tensor_slice

    # 4D slice with NCHW to NHWC permutation
    output = tensor_slice.tensor_slice_permute_4d(input, N, C, H, W, ...)

    # Simple 4D slice
    output = tensor_slice.tensor_slice_4d(input, N, C, H, W, ...)

    # 2D slice
    output = tensor_slice.tensor_slice_2d(input, rows, cols, ...)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ tensor_slice library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libtensor_slice.dll",
        "libtensor_slice.so",
        "tensor_slice.dll",
        "tensor_slice.so",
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
    # tensor_slice_permute_4d
    lib.tensor_slice_permute_4d.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.tensor_slice_permute_4d.restype = None

    # tensor_slice_4d
    lib.tensor_slice_4d.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.tensor_slice_4d.restype = None

    # tensor_slice_2d
    lib.tensor_slice_2d.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.tensor_slice_2d.restype = None

    # Version
    lib.get_tensor_slice_version.argtypes = []
    lib.get_tensor_slice_version.restype = ctypes.c_char_p


def tensor_slice_permute_4d(
    input_data: List[float],
    N: int,
    C: int,
    H: int,
    W: int,
    start_n: int,
    start_c: int,
    start_h: int,
    start_w: int,
    size_n: int,
    size_c: int,
    size_h: int,
    size_w: int,
) -> Optional[List[float]]:
    """
    4D tensor slice with permutation from NCHW to NHWC format.

    Args:
        input_data: Input tensor in NCHW format
        N: Input batch size
        C: Input number of channels
        H: Input height
        W: Input width
        start_n: Start index for batch dimension
        start_c: Start index for channel dimension
        start_h: Start index for height dimension
        start_w: Start index for width dimension
        size_n: Number of batch elements to extract
        size_c: Number of channels to extract
        size_h: Number of height elements to extract
        size_w: Number of width elements to extract

    Returns:
        Output tensor in NHWC format
    """
    lib = _get_library()

    output_size = size_n * size_h * size_w * size_c
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.tensor_slice_permute_4d(
            input_array,
            output_array,
            N,
            C,
            H,
            W,
            start_n,
            start_c,
            start_h,
            start_w,
            size_n,
            size_c,
            size_h,
            size_w,
        )
        output = list(output_array)
    else:
        output = _tensor_slice_permute_4d_python(
            input_data,
            N,
            C,
            H,
            W,
            start_n,
            start_c,
            start_h,
            start_w,
            size_n,
            size_c,
            size_h,
            size_w,
        )

    return output


def tensor_slice_4d(
    input_data: List[float],
    N: int,
    C: int,
    H: int,
    W: int,
    start_n: int,
    start_c: int,
    start_h: int,
    start_w: int,
    size_n: int,
    size_c: int,
    size_h: int,
    size_w: int,
) -> Optional[List[float]]:
    """
    Simple 4D tensor slice without permutation.

    Args:
        input_data: Input tensor [N, C, H, W]
        N: Input batch size
        C: Input number of channels
        H: Input height
        W: Input width
        start_n: Start index for batch dimension
        start_c: Start index for channel dimension
        start_h: Start index for height dimension
        start_w: Start index for width dimension
        size_n: Number of batch elements to extract
        size_c: Number of channels to extract
        size_h: Number of height elements to extract
        size_w: Number of width elements to extract

    Returns:
        Output tensor [size_n, size_c, size_h, size_w]
    """
    lib = _get_library()

    output_size = size_n * size_c * size_h * size_w
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.tensor_slice_4d(
            input_array,
            output_array,
            N,
            C,
            H,
            W,
            start_n,
            start_c,
            start_h,
            start_w,
            size_n,
            size_c,
            size_h,
            size_w,
        )
        output = list(output_array)
    else:
        output = _tensor_slice_4d_python(
            input_data,
            N,
            C,
            H,
            W,
            start_n,
            start_c,
            start_h,
            start_w,
            size_n,
            size_c,
            size_h,
            size_w,
        )

    return output


def tensor_slice_2d(
    input_data: List[float],
    rows: int,
    cols: int,
    start_row: int,
    start_col: int,
    size_row: int,
    size_col: int,
) -> Optional[List[float]]:
    """
    2D tensor slice for matrix operations.

    Args:
        input_data: Input tensor [rows, cols]
        rows: Input number of rows
        cols: Input number of columns
        start_row: Start row index
        start_col: Start column index
        size_row: Number of rows to extract
        size_col: Number of columns to extract

    Returns:
        Output tensor [size_row, size_col]
    """
    lib = _get_library()

    output_size = size_row * size_col
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.tensor_slice_2d(
            input_array, output_array, rows, cols, start_row, start_col, size_row, size_col
        )
        output = list(output_array)
    else:
        output = _tensor_slice_2d_python(
            input_data, rows, cols, start_row, start_col, size_row, size_col
        )

    return output


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _tensor_slice_permute_4d_python(
    input_data: List[float],
    N: int,
    C: int,
    H: int,
    W: int,
    start_n: int,
    start_c: int,
    start_h: int,
    start_w: int,
    size_n: int,
    size_c: int,
    size_h: int,
    size_w: int,
) -> List[float]:
    """Pure Python 4D tensor slice with NCHW to NHWC permutation."""
    output_size = size_n * size_h * size_w * size_c
    output = [0.0] * output_size

    for n in range(size_n):
        for h in range(size_h):
            for w in range(size_w):
                for c in range(size_c):
                    in_idx = (
                        (start_n + n) * C * H * W
                        + (start_c + c) * H * W
                        + (start_h + h) * W
                        + (start_w + w)
                    )
                    out_idx = n * size_h * size_w * size_c + h * size_w * size_c + w * size_c + c
                    output[out_idx] = input_data[in_idx]

    return output


def _tensor_slice_4d_python(
    input_data: List[float],
    N: int,
    C: int,
    H: int,
    W: int,
    start_n: int,
    start_c: int,
    start_h: int,
    start_w: int,
    size_n: int,
    size_c: int,
    size_h: int,
    size_w: int,
) -> List[float]:
    """Pure Python 4D tensor slice without permutation."""
    output_size = size_n * size_c * size_h * size_w
    output = [0.0] * output_size

    for n in range(size_n):
        for c in range(size_c):
            for h in range(size_h):
                for w in range(size_w):
                    in_idx = (
                        (start_n + n) * C * H * W
                        + (start_c + c) * H * W
                        + (start_h + h) * W
                        + (start_w + w)
                    )
                    out_idx = n * size_c * size_h * size_w + c * size_h * size_w + h * size_w + w
                    output[out_idx] = input_data[in_idx]

    return output


def _tensor_slice_2d_python(
    input_data: List[float],
    rows: int,
    cols: int,
    start_row: int,
    start_col: int,
    size_row: int,
    size_col: int,
) -> List[float]:
    """Pure Python 2D tensor slice."""
    output = [0.0] * (size_row * size_col)

    for r in range(size_row):
        for c in range(size_col):
            in_idx = (start_row + r) * cols + (start_col + c)
            out_idx = r * size_col + c
            output[out_idx] = input_data[in_idx]

    return output


def get_version() -> str:
    """Get tensor_slice library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_tensor_slice_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "tensor_slice_permute_4d",
    "tensor_slice_4d",
    "tensor_slice_2d",
    "get_version",
]
