"""
BF16/F16 Converter - Python Wrapper

Provides fast conversion from BFloat16 and Float16 to Float32 using C++ backend.
Falls back to pure Python implementation if C++ library is not available.

Usage:
    from inference_pio.plugins.common import bf16_converter

    # Convert BF16 bytes to float32 list
    floats = bf16_converter.bf16_to_float32(data)

    # Convert F16 bytes to float32 list
    floats = bf16_converter.f16_to_float32(data)
"""

import ctypes
import struct
from pathlib import Path
from typing import List, Optional

# ============================================================================
# C++ Library Loading
# ============================================================================

_lib: Optional[ctypes.CDLL] = None
_lib_path: Optional[str] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ bf16_converter library."""
    global _lib, _lib_path

    if _lib is not None:
        return _lib

    # Search for library in common directories
    possible_names = [
        "libbf16_converter.dll",
        "libbf16_converter.so",
        "bf16_converter.dll",
        "bf16_converter.so",
    ]

    search_paths = [
        Path(__file__).parent,
        Path(__file__).parent.parent / "core" / "model_loader",
        Path(__file__).parent.parent.parent / "core" / "model_loader",
    ]

    for base_path in search_paths:
        for name in possible_names:
            lib_path = base_path / name
            if lib_path.exists():
                try:
                    _lib = ctypes.CDLL(str(lib_path))
                    _lib_path = str(lib_path)
                    return _lib
                except OSError as e:  # noqa: F841
                    pass

    return None


def _get_library() -> Optional[ctypes.CDLL]:
    """Get the loaded library or None."""
    return _load_library()


# ============================================================================
# C++ Function Signatures
# ============================================================================


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # bf16_to_float32(const uint16_t* bf16_data, float* fp32_output, int count)
    lib.bf16_to_float32.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.bf16_to_float32.restype = None

    # bf16_to_float32_bytes(const uint8_t* data, float* fp32_output, size_t size_bytes)
    lib.bf16_to_float32_bytes.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.bf16_to_float32_bytes.restype = None

    # bf16_to_float32_batch_alloc(const uint8_t* data, size_t size_bytes, int* out_count)
    lib.bf16_to_float32_batch_alloc.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.bf16_to_float32_batch_alloc.restype = ctypes.POINTER(ctypes.c_float)

    # f16_to_float32(const uint16_t* f16_data, float* fp32_output, int count)
    lib.f16_to_float32.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.f16_to_float32.restype = None

    # f16_to_float32_bytes(const uint8_t* data, float* fp32_output, size_t size_bytes)
    lib.f16_to_float32_bytes.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.f16_to_float32_bytes.restype = None

    # f16_to_float32_batch_alloc(const uint8_t* data, size_t size_bytes, int* out_count)
    lib.f16_to_float32_batch_alloc.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.f16_to_float32_batch_alloc.restype = ctypes.POINTER(ctypes.c_float)

    # free_float_array(float* arr)
    lib.free_float_array.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.free_float_array.restype = None

    # get_converter_version()
    lib.get_converter_version.argtypes = []
    lib.get_converter_version.restype = ctypes.c_char_p

    # has_avx2_support()
    lib.has_avx2_support.argtypes = []
    lib.has_avx2_support.restype = ctypes.c_int

    # has_avx512_support()
    lib.has_avx512_support.argtypes = []
    lib.has_avx512_support.restype = ctypes.c_int

    # NEW: has_f16c_support()
    lib.has_f16c_support.argtypes = []
    lib.has_f16c_support.restype = ctypes.c_int

    # NEW: get_active_instruction_set()
    lib.get_active_instruction_set.argtypes = []
    lib.get_active_instruction_set.restype = ctypes.c_char_p

    # NEW: print_cpu_info()
    lib.print_cpu_info.argtypes = []
    lib.print_cpu_info.restype = None


# ============================================================================
# Public API - C++ Backend
# ============================================================================


def bf16_to_float32_batch_alloc(data: bytes, size_bytes: int) -> Optional[ctypes.POINTER]:
    """
    Convert BF16 bytes to float32 array (allocated by C++).

    Args:
        data: Raw BF16 bytes
        size_bytes: Size of data in bytes

    Returns:
        Pointer to float array (must be freed with free_float_array) or None
    """
    lib = _get_library()
    if lib is None:
        return None

    _setup_function_signatures(lib)

    out_count = ctypes.c_int(0)
    result = lib.bf16_to_float32_batch_alloc(
        (ctypes.c_uint8 * len(data)).from_buffer_copy(data),
        ctypes.c_size_t(size_bytes),
        ctypes.byref(out_count),
    )

    return result if result else None


def f16_to_float32_batch_alloc(data: bytes, size_bytes: int) -> Optional[ctypes.POINTER]:
    """
    Convert F16 bytes to float32 array (allocated by C++).

    Args:
        data: Raw F16 bytes
        size_bytes: Size of data in bytes

    Returns:
        Pointer to float array (must be freed with free_float_array) or None
    """
    lib = _get_library()
    if lib is None:
        return None

    _setup_function_signatures(lib)

    out_count = ctypes.c_int(0)
    result = lib.f16_to_float32_batch_alloc(
        (ctypes.c_uint8 * len(data)).from_buffer_copy(data),
        ctypes.c_size_t(size_bytes),
        ctypes.byref(out_count),
    )

    return result if result else None


def free_float_array(arr: ctypes.POINTER) -> None:
    """Free float array allocated by C++."""
    lib = _get_library()
    if lib is not None and arr:
        lib.free_float_array(arr)


def get_version() -> str:
    """Get converter library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"

    _setup_function_signatures(lib)
    version = lib.get_converter_version()
    return version.decode("utf-8") if version else "Unknown"


def has_avx2() -> bool:
    """Check if AVX2 support is available."""
    lib = _get_library()
    if lib is None:
        return False

    _setup_function_signatures(lib)
    return bool(lib.has_avx2_support())


def has_avx512() -> bool:
    """Check if AVX-512 support is available."""
    lib = _get_library()
    if lib is None:
        return False

    _setup_function_signatures(lib)
    return bool(lib.has_avx512_support())


def has_f16c() -> bool:
    """Check if F16C (Float16 Conversion) support is available."""
    lib = _get_library()
    if lib is None:
        return False

    _setup_function_signatures(lib)
    return bool(lib.has_f16c_support())


def get_active_instruction_set() -> str:
    """Get the active instruction set being used (AVX512, AVX2, or PORTABLE)."""
    lib = _get_library()
    if lib is None:
        return "PORTABLE (C++ library not loaded)"

    _setup_function_signatures(lib)
    result = lib.get_active_instruction_set()
    return result.decode("utf-8") if result else "UNKNOWN"


def print_cpu_info() -> None:
    """Print CPU feature information to stdout."""
    lib = _get_library()
    if lib is None:
        print("C++ library not loaded - using Python fallback")
        return

    _setup_function_signatures(lib)
    lib.print_cpu_info()


# ============================================================================
# Public API - High-level Functions
# ============================================================================


def bf16_to_float32(data: bytes) -> List[float]:
    """
    Convert BF16 bytes to float32 list.

    Uses C++ backend if available, falls back to pure Python.

    Args:
        data: Raw BF16 bytes (2 bytes per value)

    Returns:
        List of float32 values
    """
    # Try C++ backend first
    result_ptr = bf16_to_float32_batch_alloc(data, len(data))
    if result_ptr:
        count = len(data) // 2
        result = [result_ptr[i] for i in range(count)]
        free_float_array(result_ptr)
        return result

    # Fallback: pure Python implementation
    return _bf16_to_float32_python(data)


def f16_to_float32(data: bytes) -> List[float]:
    """
    Convert F16 bytes to float32 list.

    Uses C++ backend if available, falls back to pure Python.

    Args:
        data: Raw F16 bytes (2 bytes per value)

    Returns:
        List of float32 values
    """
    # Try C++ backend first
    result_ptr = f16_to_float32_batch_alloc(data, len(data))
    if result_ptr:
        count = len(data) // 2
        result = [result_ptr[i] for i in range(count)]
        free_float_array(result_ptr)
        return result

    # Fallback: pure Python implementation
    return _f16_to_float32_python(data)


# ============================================================================
# Pure Python Fallback Implementations
# ============================================================================


def _bf16_to_float32_python(data: bytes) -> List[float]:
    """Pure Python BF16 to float32 conversion."""
    result = []
    num_values = len(data) // 2

    for i in range(num_values):
        offset = i * 2
        bf16_bytes = data[offset : offset + 2]
        if len(bf16_bytes) < 2:
            break

        bf16_uint16 = struct.unpack("<H", bf16_bytes)[0]
        fp32_uint32 = bf16_uint16 << 16
        fp32_value = struct.unpack("<f", struct.pack("<I", fp32_uint32))[0]
        result.append(fp32_value)

    return result


def _f16_to_float32_python(data: bytes) -> List[float]:
    """Pure Python F16 to float32 conversion."""
    result = []
    num_values = len(data) // 2

    for i in range(num_values):
        offset = i * 2
        f16_bytes = data[offset : offset + 2]
        if len(f16_bytes) < 2:
            break

        f16_uint16 = struct.unpack("<H", f16_bytes)[0]

        sign = (f16_uint16 >> 15) & 0x0001
        exp = (f16_uint16 >> 10) & 0x001F
        mant = f16_uint16 & 0x03FF

        if exp == 0:
            if mant == 0:
                fp32_value = 0.0 if sign == 0 else -0.0
            else:
                shift = 1
                while (mant & (1 << (10 - shift))) == 0 and shift <= 10:
                    shift += 1
                mant = (mant << shift) & 0x03FF
                exp = 127 - (shift - 1)
                fp32_bits = (sign << 31) | (exp << 23) | (mant << 13)
                fp32_value = struct.unpack("<f", struct.pack("<I", fp32_bits))[0]
        elif exp == 31:
            if mant == 0:
                fp32_value = float("-inf") if sign else float("inf")
            else:
                fp32_value = float("nan")
        else:
            exp = exp - 15 + 127
            fp32_bits = (sign << 31) | (exp << 23) | (mant << 13)
            fp32_value = struct.unpack("<f", struct.pack("<I", fp32_bits))[0]

        result.append(fp32_value)

    return result


# ============================================================================
# Module Info
# ============================================================================

__all__ = [
    "bf16_to_float32",
    "f16_to_float32",
    "bf16_to_float32_batch_alloc",
    "f16_to_float32_batch_alloc",
    "free_float_array",
    "get_version",
    "has_avx2",
    "has_avx512",
    "has_f16c",
    "get_active_instruction_set",
    "print_cpu_info",
]
