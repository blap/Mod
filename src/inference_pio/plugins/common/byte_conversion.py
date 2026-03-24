"""
Byte Conversion - Safetensors Byte to Float Conversion - Python Wrapper

Provides fast conversion from raw bytes to float32, float16, and bfloat16.
Used for efficient loading of safetensors and other binary model formats.

Usage:
    from inference_pio.plugins.common import byte_conversion

    # Convert bytes to float32
    floats = byte_conversion.bytes_to_float32(bytes_array, num_floats)

    # Convert bytes to float16
    floats = byte_conversion.bytes_to_float16(bytes_array, num_floats)

    # Convert bytes to bfloat16
    floats = byte_conversion.bytes_to_bfloat16(bytes_array, num_floats)

    # Generic dispatcher
    floats = byte_conversion.bytes_to_floats(bytes_array, num_elements, "F16")
"""

import struct
import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ byte_conversion library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libbyte_conversion.dll",
        "libbyte_conversion.so",
        "byte_conversion.dll",
        "byte_conversion.so",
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
    # bytes_to_float32
    lib.bytes_to_float32.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.bytes_to_float32.restype = None

    # float32_to_bytes
    lib.float32_to_bytes.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
    ]
    lib.float32_to_bytes.restype = None

    # bytes_to_float16
    lib.bytes_to_float16.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.bytes_to_float16.restype = None

    # float16_to_bytes
    lib.float16_to_bytes.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
    ]
    lib.float16_to_bytes.restype = None

    # bytes_to_bfloat16
    lib.bytes_to_bfloat16.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.bytes_to_bfloat16.restype = None

    # bfloat16_to_bytes
    lib.bfloat16_to_bytes.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
    ]
    lib.bfloat16_to_bytes.restype = None

    # bytes_to_floats (generic)
    lib.bytes_to_floats.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    lib.bytes_to_floats.restype = None

    # get_bytes_per_element
    lib.get_bytes_per_element.argtypes = [ctypes.c_char_p]
    lib.get_bytes_per_element.restype = ctypes.c_int

    # Version
    lib.get_byte_conversion_version.argtypes = []
    lib.get_byte_conversion_version.restype = ctypes.c_char_p


def bytes_to_float32(bytes_data: List[int], num_floats: int) -> Optional[List[float]]:
    """
    Fast bytes to float32 conversion.

    Args:
        bytes_data: Input byte array [num_floats * 4]
        num_floats: Number of float32 values to convert

    Returns:
        Output float array [num_floats]
    """
    lib = _get_library()

    output = [0.0] * num_floats

    if lib is not None:
        bytes_array = (ctypes.c_uint8 * len(bytes_data))(*bytes_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.bytes_to_float32(bytes_array, output_array, num_floats)
        output = list(output_array)
    else:
        output = _bytes_to_float32_python(bytes_data, num_floats)

    return output


def float32_to_bytes(floats: List[float], num_floats: int) -> Optional[List[int]]:
    """
    Fast float32 to bytes conversion.

    Args:
        floats: Input float array [num_floats]
        num_floats: Number of float32 values to convert

    Returns:
        Output byte array [num_floats * 4]
    """
    lib = _get_library()

    output_size = num_floats * 4
    output = [0] * output_size

    if lib is not None:
        floats_array = (ctypes.c_float * len(floats))(*floats)
        output_array = (ctypes.c_uint8 * len(output))(*output)

        lib.float32_to_bytes(floats_array, output_array, num_floats)
        output = list(output_array)
    else:
        output = _float32_to_bytes_python(floats, num_floats)

    return output


def bytes_to_float16(bytes_data: List[int], num_floats: int) -> Optional[List[float]]:
    """
    Fast bytes to float16 conversion.

    Args:
        bytes_data: Input byte array [num_floats * 2]
        num_floats: Number of float16 values to convert

    Returns:
        Output float array [num_floats]
    """
    lib = _get_library()

    output = [0.0] * num_floats

    if lib is not None:
        bytes_array = (ctypes.c_uint8 * len(bytes_data))(*bytes_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.bytes_to_float16(bytes_array, output_array, num_floats)
        output = list(output_array)
    else:
        output = _bytes_to_float16_python(bytes_data, num_floats)

    return output


def float16_to_bytes(floats: List[float], num_floats: int) -> Optional[List[int]]:
    """
    Fast float16 to bytes conversion.

    Args:
        floats: Input float array [num_floats]
        num_floats: Number of values to convert

    Returns:
        Output byte array [num_floats * 2]
    """
    lib = _get_library()

    output_size = num_floats * 2
    output = [0] * output_size

    if lib is not None:
        floats_array = (ctypes.c_float * len(floats))(*floats)
        output_array = (ctypes.c_uint8 * len(output))(*output)

        lib.float16_to_bytes(floats_array, output_array, num_floats)
        output = list(output_array)
    else:
        output = _float16_to_bytes_python(floats, num_floats)

    return output


def bytes_to_bfloat16(bytes_data: List[int], num_floats: int) -> Optional[List[float]]:
    """
    Fast bytes to bfloat16 conversion.

    Args:
        bytes_data: Input byte array [num_floats * 2]
        num_floats: Number of bfloat16 values to convert

    Returns:
        Output float array [num_floats]
    """
    lib = _get_library()

    output = [0.0] * num_floats

    if lib is not None:
        bytes_array = (ctypes.c_uint8 * len(bytes_data))(*bytes_data)
        output_array = (ctypes.c_float * len(output))(*output)

        lib.bytes_to_bfloat16(bytes_array, output_array, num_floats)
        output = list(output_array)
    else:
        output = _bytes_to_bfloat16_python(bytes_data, num_floats)

    return output


def bfloat16_to_bytes(floats: List[float], num_floats: int) -> Optional[List[int]]:
    """
    Fast bfloat16 to bytes conversion.

    Args:
        floats: Input float array [num_floats]
        num_floats: Number of values to convert

    Returns:
        Output byte array [num_floats * 2]
    """
    lib = _get_library()

    output_size = num_floats * 2
    output = [0] * output_size

    if lib is not None:
        floats_array = (ctypes.c_float * len(floats))(*floats)
        output_array = (ctypes.c_uint8 * len(output))(*output)

        lib.bfloat16_to_bytes(floats_array, output_array, num_floats)
        output = list(output_array)
    else:
        output = _bfloat16_to_bytes_python(floats, num_floats)

    return output


def bytes_to_floats(bytes_data: List[int], num_elements: int, dtype: str) -> Optional[List[float]]:
    """
    Generic dtype conversion dispatcher.

    Supported dtypes: "F32", "F16", "BF16"

    Args:
        bytes_data: Input byte array
        num_elements: Number of elements to convert
        dtype: Dtype string ("F32", "F16", "BF16")

    Returns:
        Output float array [num_elements]
    """
    lib = _get_library()

    output = [0.0] * num_elements

    if lib is not None:
        bytes_array = (ctypes.c_uint8 * len(bytes_data))(*bytes_data)
        output_array = (ctypes.c_float * len(output))(*output)
        dtype_bytes = dtype.encode("utf-8")

        lib.bytes_to_floats(bytes_array, output_array, num_elements, dtype_bytes)
        output = list(output_array)
    else:
        if dtype.upper() == "F32":
            output = _bytes_to_float32_python(bytes_data, num_elements)
        elif dtype.upper() == "F16":
            output = _bytes_to_float16_python(bytes_data, num_elements)
        elif dtype.upper() == "BF16":
            output = _bytes_to_bfloat16_python(bytes_data, num_elements)

    return output


def get_bytes_per_element(dtype: str) -> int:
    """
    Get bytes per element for a given dtype.

    Args:
        dtype: Dtype string ("F32", "F16", "BF16")

    Returns:
        Number of bytes per element
    """
    lib = _get_library()
    if lib is not None:
        dtype_bytes = dtype.encode("utf-8")
        return lib.get_bytes_per_element(dtype_bytes)

    # Python fallback
    dtype = dtype.upper()
    if dtype == "F32":
        return 4
    elif dtype in ("F16", "BF16"):
        return 2
    return 0


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _bytes_to_float32_python(bytes_data: List[int], num_floats: int) -> List[float]:
    """Pure Python bytes to float32 conversion."""
    output = []
    for i in range(num_floats):
        b = bytes_data[i * 4 : i * 4 + 4]
        int_val = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
        f = struct.unpack("f", struct.pack("I", int_val))[0]
        output.append(f)
    return output


def _float32_to_bytes_python(floats: List[float], num_floats: int) -> List[int]:
    """Pure Python float32 to bytes conversion."""
    output = []
    for i in range(num_floats):
        int_val = struct.unpack("I", struct.pack("f", floats[i]))[0]
        output.extend(
            [
                int_val & 0xFF,
                (int_val >> 8) & 0xFF,
                (int_val >> 16) & 0xFF,
                (int_val >> 24) & 0xFF,
            ]
        )
    return output


def _bytes_to_float16_python(bytes_data: List[int], num_floats: int) -> List[float]:
    """Pure Python bytes to float16 conversion."""
    output = []
    for i in range(num_floats):
        h = bytes_data[i * 2] | (bytes_data[i * 2 + 1] << 8)

        sign = (h & 0x8000) << 16
        exp = (h & 0x7C00) >> 10
        mant = h & 0x03FF

        if exp == 0:
            fp32 = sign
        elif exp == 31:
            fp32 = sign | (255 << 23) | (mant << 13)
        else:
            exp = exp - 15 + 127
            mant = mant << 13
            fp32 = sign | (exp << 23) | mant

        f = struct.unpack("f", struct.pack("I", fp32))[0]
        output.append(f)
    return output


def _float16_to_bytes_python(floats: List[float], num_floats: int) -> List[int]:
    """Pure Python float16 to bytes conversion."""
    output = []
    for i in range(num_floats):
        fp32 = struct.unpack("I", struct.pack("f", floats[i]))[0]

        sign = (fp32 >> 31) << 15
        exp = (fp32 >> 23) & 0xFF
        mant = fp32 & 0x7FFFFF

        if exp == 0:
            fp16 = sign
        elif exp == 255:
            fp16 = sign | 0x7C00 | (mant >> 13)
        else:
            new_exp = exp - 127 + 15
            if new_exp > 30:
                fp16 = sign | 0x7C00
            elif new_exp < 1:
                fp16 = sign
            else:
                fp16 = sign | (new_exp << 10) | (mant >> 13)

        output.extend([fp16 & 0xFF, (fp16 >> 8) & 0xFF])
    return output


def _bytes_to_bfloat16_python(bytes_data: List[int], num_floats: int) -> List[float]:
    """Pure Python bytes to bfloat16 conversion."""
    output = []
    for i in range(num_floats):
        bf16 = bytes_data[i * 2] | (bytes_data[i * 2 + 1] << 8)
        fp32 = bf16 << 16
        f = struct.unpack("f", struct.pack("I", fp32))[0]
        output.append(f)
    return output


def _bfloat16_to_bytes_python(floats: List[float], num_floats: int) -> List[int]:
    """Pure Python bfloat16 to bytes conversion."""
    output = []
    for i in range(num_floats):
        fp32 = struct.unpack("I", struct.pack("f", floats[i]))[0]
        bf16 = (fp32 >> 16) & 0xFFFF
        output.extend([bf16 & 0xFF, (bf16 >> 8) & 0xFF])
    return output


def get_version() -> str:
    """Get byte_conversion library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_byte_conversion_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "bytes_to_float32",
    "float32_to_bytes",
    "bytes_to_float16",
    "float16_to_bytes",
    "bytes_to_bfloat16",
    "bfloat16_to_bytes",
    "bytes_to_floats",
    "get_bytes_per_element",
    "get_version",
]
