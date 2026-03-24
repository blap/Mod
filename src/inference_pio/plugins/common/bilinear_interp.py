"""
Bilinear Interpolation - Image Resize Operations - Python Wrapper

Provides efficient bilinear interpolation for image resizing
and tensor upsampling/downsampling operations.

Usage:
    from inference_pio.plugins.common import bilinear_interp

    # Standard bilinear interpolation (HWC format)
    output = bilinear_interp.bilinear_interpolate(input, in_h, in_w, channels, out_h, out_w)

    # Batch bilinear interpolation (BHWC format)
    output = bilinear_interp.bilinear_interpolate_batch(input, batch, in_h, in_w, channels, out_h, out_w)

    # BCHW format (PyTorch style)
    output = bilinear_interp.bilinear_interpolate_bchw(input, batch, channels, in_h, in_w, out_h, out_w)

    # Nearest neighbor (faster, lower quality)
    output = bilinear_interp.nearest_interpolate(input, in_h, in_w, channels, out_h, out_w)
"""

import ctypes
import math
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ bilinear_interp library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libbilinear_interp.dll",
        "libbilinear_interp.so",
        "bilinear_interp.dll",
        "bilinear_interp.so",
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
    # bilinear_interpolate
    lib.bilinear_interpolate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bilinear_interpolate.restype = None

    # bilinear_interpolate_batch
    lib.bilinear_interpolate_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bilinear_interpolate_batch.restype = None

    # bilinear_interpolate_bchw
    lib.bilinear_interpolate_bchw.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bilinear_interpolate_bchw.restype = None

    # nearest_interpolate
    lib.nearest_interpolate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.nearest_interpolate.restype = None

    # nearest_interpolate_batch
    lib.nearest_interpolate_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.nearest_interpolate_batch.restype = None

    # bicubic_interpolate
    lib.bicubic_interpolate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bicubic_interpolate.restype = None

    # Version
    lib.get_bilinear_interp_version.argtypes = []
    lib.get_bilinear_interp_version.restype = ctypes.c_char_p


def bilinear_interpolate(
    input_data: List[float], in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> Optional[List[float]]:
    """
    Bilinear interpolation for image resize (HWC format).

    Args:
        input_data: Input tensor [in_h, in_w, channels]
        in_h: Input height
        in_w: Input width
        channels: Number of channels
        out_h: Output height
        out_w: Output width

    Returns:
        Output tensor [out_h, out_w, channels]
    """
    lib = _get_library()

    output_size = out_h * out_w * channels
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.bilinear_interpolate(input_array, output_array, in_h, in_w, channels, out_h, out_w)
        output = list(output_array)
    else:
        output = _bilinear_interpolate_python(input_data, in_h, in_w, channels, out_h, out_w)

    return output


def bilinear_interpolate_batch(
    input_data: List[float], batch: int, in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> Optional[List[float]]:
    """
    Bilinear interpolation with batch support (BHWC format).

    Args:
        input_data: Input tensor [batch, in_h, in_w, channels]
        batch: Batch size
        in_h: Input height
        in_w: Input width
        channels: Number of channels
        out_h: Output height
        out_w: Output width

    Returns:
        Output tensor [batch, out_h, out_w, channels]
    """
    lib = _get_library()

    output_size = batch * out_h * out_w * channels
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.bilinear_interpolate_batch(
            input_array, output_array, batch, in_h, in_w, channels, out_h, out_w
        )
        output = list(output_array)
    else:
        output = _bilinear_interpolate_batch_python(
            input_data, batch, in_h, in_w, channels, out_h, out_w
        )

    return output


def bilinear_interpolate_bchw(
    input_data: List[float], batch: int, channels: int, in_h: int, in_w: int, out_h: int, out_w: int
) -> Optional[List[float]]:
    """
    Bilinear interpolation for BCHW format (PyTorch style).

    Args:
        input_data: Input tensor [batch, channels, in_h, in_w]
        batch: Batch size
        channels: Number of channels
        in_h: Input height
        in_w: Input width
        out_h: Output height
        out_w: Output width

    Returns:
        Output tensor [batch, channels, out_h, out_w]
    """
    lib = _get_library()

    output_size = batch * channels * out_h * out_w
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.bilinear_interpolate_bchw(
            input_array, output_array, batch, channels, in_h, in_w, out_h, out_w
        )
        output = list(output_array)
    else:
        output = _bilinear_interpolate_bchw_python(
            input_data, batch, channels, in_h, in_w, out_h, out_w
        )

    return output


def nearest_interpolate(
    input_data: List[float], in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> Optional[List[float]]:
    """
    Nearest neighbor interpolation for image resize.

    Faster alternative to bilinear interpolation, but with lower quality.

    Args:
        input_data: Input tensor [in_h, in_w, channels]
        in_h: Input height
        in_w: Input width
        channels: Number of channels
        out_h: Output height
        out_w: Output width

    Returns:
        Output tensor [out_h, out_w, channels]
    """
    lib = _get_library()

    output_size = out_h * out_w * channels
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.nearest_interpolate(input_array, output_array, in_h, in_w, channels, out_h, out_w)
        output = list(output_array)
    else:
        output = _nearest_interpolate_python(input_data, in_h, in_w, channels, out_h, out_w)

    return output


def nearest_interpolate_batch(
    input_data: List[float], batch: int, in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> Optional[List[float]]:
    """
    Nearest neighbor interpolation with batch support.

    Args:
        input_data: Input tensor [batch, in_h, in_w, channels]
        batch: Batch size
        in_h: Input height
        in_w: Input width
        channels: Number of channels
        out_h: Output height
        out_w: Output width

    Returns:
        Output tensor [batch, out_h, out_w, channels]
    """
    lib = _get_library()

    output_size = batch * out_h * out_w * channels
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.nearest_interpolate_batch(
            input_array, output_array, batch, in_h, in_w, channels, out_h, out_w
        )
        output = list(output_array)
    else:
        output = _nearest_interpolate_batch_python(
            input_data, batch, in_h, in_w, channels, out_h, out_w
        )

    return output


def bicubic_interpolate(
    input_data: List[float], in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> Optional[List[float]]:
    """
    Bicubic interpolation for image resize.

    Higher quality than bilinear but slower. Uses 4x4 neighborhood.

    Args:
        input_data: Input tensor [in_h, in_w, channels]
        in_h: Input height
        in_w: Input width
        channels: Number of channels
        out_h: Output height
        out_w: Output width

    Returns:
        Output tensor [out_h, out_w, channels]
    """
    lib = _get_library()

    output_size = out_h * out_w * channels
    output = [0.0] * output_size

    if lib is not None:
        input_array = (ctypes.c_float * len(input_data))(*input_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.bicubic_interpolate(input_array, output_array, in_h, in_w, channels, out_h, out_w)
        output = list(output_array)
    else:
        output = _bicubic_interpolate_python(input_data, in_h, in_w, channels, out_h, out_w)

    return output


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _bilinear_interpolate_python(
    input_data: List[float], in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> List[float]:
    """Pure Python bilinear interpolation."""
    output = [0.0] * (out_h * out_w * channels)

    scale_y = in_h / out_h
    scale_x = in_w / out_w

    for c in range(channels):
        for y in range(out_h):
            for x in range(out_w):
                src_y = y * scale_y
                src_x = x * scale_x

                y0 = int(math.floor(src_y))
                x0 = int(math.floor(src_x))
                y1 = min(y0 + 1, in_h - 1)
                x1 = min(x0 + 1, in_w - 1)

                if y0 < 0:
                    y0 = 0
                if x0 < 0:
                    x0 = 0

                dy = src_y - y0
                dx = src_x - x0

                v00 = input_data[(y0 * in_w + x0) * channels + c]
                v01 = input_data[(y0 * in_w + x1) * channels + c]
                v10 = input_data[(y1 * in_w + x0) * channels + c]
                v11 = input_data[(y1 * in_w + x1) * channels + c]

                v0 = v00 * (1.0 - dx) + v01 * dx
                v1 = v10 * (1.0 - dx) + v11 * dx
                v = v0 * (1.0 - dy) + v1 * dy

                output[(y * out_w + x) * channels + c] = v

    return output


def _bilinear_interpolate_batch_python(
    input_data: List[float], batch: int, in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> List[float]:
    """Pure Python bilinear interpolation with batch."""
    output = [0.0] * (batch * out_h * out_w * channels)

    scale_y = in_h / out_h
    scale_x = in_w / out_w

    for b in range(batch):
        for c in range(channels):
            for y in range(out_h):
                for x in range(out_w):
                    src_y = y * scale_y
                    src_x = x * scale_x

                    y0 = int(math.floor(src_y))
                    x0 = int(math.floor(src_x))
                    y1 = min(y0 + 1, in_h - 1)
                    x1 = min(x0 + 1, in_w - 1)

                    if y0 < 0:
                        y0 = 0
                    if x0 < 0:
                        x0 = 0

                    dy = src_y - y0
                    dx = src_x - x0

                    in_base = b * in_h * in_w * channels
                    out_base = b * out_h * out_w * channels

                    v00 = input_data[(in_base + (y0 * in_w + x0) * channels) + c]
                    v01 = input_data[(in_base + (y0 * in_w + x1) * channels) + c]
                    v10 = input_data[(in_base + (y1 * in_w + x0) * channels) + c]
                    v11 = input_data[(in_base + (y1 * in_w + x1) * channels) + c]

                    v0 = v00 * (1.0 - dx) + v01 * dx
                    v1 = v10 * (1.0 - dx) + v11 * dx
                    v = v0 * (1.0 - dy) + v1 * dy

                    output[(out_base + (y * out_w + x) * channels) + c] = v

    return output


def _bilinear_interpolate_bchw_python(
    input_data: List[float], batch: int, channels: int, in_h: int, in_w: int, out_h: int, out_w: int
) -> List[float]:
    """Pure Python bilinear interpolation for BCHW format."""
    output = [0.0] * (batch * channels * out_h * out_w)

    scale_y = in_h / out_h
    scale_x = in_w / out_w

    for b in range(batch):
        for c in range(channels):
            for y in range(out_h):
                for x in range(out_w):
                    src_y = y * scale_y
                    src_x = x * scale_x

                    y0 = int(math.floor(src_y))
                    x0 = int(math.floor(src_x))
                    y1 = min(y0 + 1, in_h - 1)
                    x1 = min(x0 + 1, in_w - 1)

                    if y0 < 0:
                        y0 = 0
                    if x0 < 0:
                        x0 = 0

                    dy = src_y - y0
                    dx = src_x - x0

                    in_channel_base = b * channels * in_h * in_w + c * in_h * in_w
                    out_channel_base = b * channels * out_h * out_w + c * out_h * out_w

                    v00 = input_data[in_channel_base + y0 * in_w + x0]
                    v01 = input_data[in_channel_base + y0 * in_w + x1]
                    v10 = input_data[in_channel_base + y1 * in_w + x0]
                    v11 = input_data[in_channel_base + y1 * in_w + x1]

                    v0 = v00 * (1.0 - dx) + v01 * dx
                    v1 = v10 * (1.0 - dx) + v11 * dx
                    v = v0 * (1.0 - dy) + v1 * dy

                    output[out_channel_base + y * out_w + x] = v

    return output


def _nearest_interpolate_python(
    input_data: List[float], in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> List[float]:
    """Pure Python nearest neighbor interpolation."""
    output = [0.0] * (out_h * out_w * channels)

    scale_y = in_h / out_h
    scale_x = in_w / out_w

    for c in range(channels):
        for y in range(out_h):
            for x in range(out_w):
                src_y = int(y * scale_y)
                src_x = int(x * scale_x)

                if src_y >= in_h:
                    src_y = in_h - 1
                if src_x >= in_w:
                    src_x = in_w - 1
                if src_y < 0:
                    src_y = 0
                if src_x < 0:
                    src_x = 0

                output[(y * out_w + x) * channels + c] = input_data[
                    (src_y * in_w + src_x) * channels + c
                ]

    return output


def _nearest_interpolate_batch_python(
    input_data: List[float], batch: int, in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> List[float]:
    """Pure Python nearest neighbor interpolation with batch."""
    output = [0.0] * (batch * out_h * out_w * channels)

    scale_y = in_h / out_h
    scale_x = in_w / out_w

    for b in range(batch):
        for c in range(channels):
            for y in range(out_h):
                for x in range(out_w):
                    src_y = int(y * scale_y)
                    src_x = int(x * scale_x)

                    if src_y >= in_h:
                        src_y = in_h - 1
                    if src_x >= in_w:
                        src_x = in_w - 1
                    if src_y < 0:
                        src_y = 0
                    if src_x < 0:
                        src_x = 0

                    in_base = b * in_h * in_w * channels
                    out_base = b * out_h * out_w * channels

                    output[(out_base + (y * out_w + x) * channels) + c] = input_data[
                        (in_base + (src_y * in_w + src_x) * channels) + c
                    ]

    return output


def _bicubic_kernel(x: float) -> float:
    """Bicubic interpolation kernel (Catmull-Rom spline)."""
    abs_x = abs(x)
    if abs_x <= 1.0:
        return 1.5 * abs_x * abs_x * abs_x - 2.5 * abs_x * abs_x + 1.0
    elif abs_x < 2.0:
        return -0.5 * abs_x * abs_x * abs_x + 2.5 * abs_x * abs_x - 4.0 * abs_x + 2.0
    else:
        return 0.0


def _bicubic_interpolate_python(
    input_data: List[float], in_h: int, in_w: int, channels: int, out_h: int, out_w: int
) -> List[float]:
    """Pure Python bicubic interpolation."""
    output = [0.0] * (out_h * out_w * channels)

    scale_y = in_h / out_h
    scale_x = in_w / out_w

    for c in range(channels):
        for y in range(out_h):
            for x in range(out_w):
                src_y = y * scale_y
                src_x = x * scale_x

                y0 = int(math.floor(src_y))
                x0 = int(math.floor(src_x))

                dy = src_y - y0
                dx = src_x - x0

                result = 0.0

                for ky in range(-1, 3):
                    for kx in range(-1, 3):
                        yy = y0 + ky
                        xx = x0 + kx

                        if yy < 0:
                            yy = 0
                        if yy >= in_h:
                            yy = in_h - 1
                        if xx < 0:
                            xx = 0
                        if xx >= in_w:
                            xx = in_w - 1

                        v = input_data[(yy * in_w + xx) * channels + c]
                        w = _bicubic_kernel(dy - ky) * _bicubic_kernel(dx - kx)
                        result += v * w

                output[(y * out_w + x) * channels + c] = result

    return output


def get_version() -> str:
    """Get bilinear_interp library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_bilinear_interp_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "bilinear_interpolate",
    "bilinear_interpolate_batch",
    "bilinear_interpolate_bchw",
    "nearest_interpolate",
    "nearest_interpolate_batch",
    "bicubic_interpolate",
    "get_version",
]
