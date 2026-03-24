"""
Python Wrappers for C++ Loader Optimizations - CPU Plugin Autocontido

Este módulo é completamente autocontido e não importa de plugins/common/.
Fornece wrappers para operações de carregamento de tensores otimizadas em C++.

Available wrappers:
- CppSafetensorsReader: Memory-mapped safetensors reader
- CppParallelTensorLoader: Parallel tensor loading with OpenMP
- CppLazyTensorLoader: Lazy loading with LRU eviction
- CppTensorPreprocessor: BF16/F16 to F32 conversion

Autocontido: Zero imports de plugins/common/
"""

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# Get the directory where this module is located
_MODULE_DIR = Path(__file__).parent

# Add DLL directory for Python 3.8+ on Windows
if os.name == "nt":
    dll_dir = str(_MODULE_DIR)
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(dll_dir)
        except Exception:
            pass
    # Also add to PATH for dependency resolution
    os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")

# Platform-specific library extension and prefix
if sys.platform == "win32":
    _LIB_EXTENSION = ".dll"
    _LIB_PREFIX = ""
else:
    _LIB_EXTENSION = ".so"
    _LIB_PREFIX = "lib"


def _get_lib_path(name: str, search_dirs: Optional[List[Path]] = None) -> Optional[str]:
    """
    Get the full path to a C++ library.

    Args:
        name: Library name
        search_dirs: Optional list of directories to search

    Returns:
        Full path to library or None if not found
    """
    filename = f"{_LIB_PREFIX}{name}{_LIB_EXTENSION}"

    # Diretórios de busca prioritários para plugin CPU
    cpu_search_dirs = [
        _MODULE_DIR.parent / "cpp_src",
        _MODULE_DIR.parent / "native_src",
        _MODULE_DIR / "cpp_src",
        _MODULE_DIR / "native_src",
        _MODULE_DIR,  # Current directory
    ]

    # Adicionar diretórios customizados se fornecidos
    if search_dirs:
        cpu_search_dirs = search_dirs + cpu_search_dirs

    for base_path in cpu_search_dirs:
        lib_path = base_path / filename
        if lib_path.exists():
            return str(lib_path)

    return None


def _load_library(name: str, search_dirs: Optional[List[Path]] = None) -> Optional[ctypes.CDLL]:
    """
    Load a C++ library, returning None if not found.

    Args:
        name: Library name
        search_dirs: Optional list of directories to search

    Returns:
        Loaded ctypes.CDLL or None
    """
    lib_path = _get_lib_path(name, search_dirs)
    if lib_path:
        try:
            return ctypes.CDLL(lib_path)
        except (OSError, FileNotFoundError):
            return None
    return None


# ============================================================================
# Data Classes
# ============================================================================


@dataclass
class TensorResult:
    """Result of tensor loading."""

    name: str
    data: Optional[bytes]
    shape: List[int]
    dtype: str
    success: bool
    error: str = ""


@dataclass
class LoaderStats:
    """Statistics for loader operations."""

    loaded_count: int = 0
    failed_count: int = 0
    total_bytes: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


# ============================================================================
# CppSafetensorsReader Wrapper
# ============================================================================


class CppSafetensorsReader:
    """
    Python wrapper for C++ SafetensorsReader with memory-mapped files.

    Features:
    - Zero-copy memory access via mmap
    - Thread-safe concurrent access
    - Fast header parsing

    Usage:
        reader = CppSafetensorsReader("model.safetensors")
        data = reader.get_tensor_data("layer.0.weight")
        info = reader.get_tensor_info("layer.0.weight")
    """

    def __init__(self, filepath: str):
        """
        Initialize SafetensorsReader.

        Args:
            filepath: Path to .safetensors file
        """
        self._filepath = filepath
        self._reader = None
        self._lib = _load_library("safetensors_reader")

        if self._lib:
            # Setup function signatures
            self._lib.create_safetensors_reader.argtypes = [ctypes.c_char_p]
            self._lib.create_safetensors_reader.restype = ctypes.c_void_p

            self._lib.free_safetensors_reader.argtypes = [ctypes.c_void_p]
            self._lib.free_safetensors_reader.restype = None

            self._lib.safetensors_get_tensor_data.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.safetensors_get_tensor_data.restype = ctypes.POINTER(ctypes.c_uint8)

            # Create reader
            try:
                self._reader = self._lib.create_safetensors_reader(filepath.encode("utf-8"))
            except (OSError, AttributeError):
                self._reader = None

    def __del__(self):
        """Cleanup on destruction."""
        self.close()

    def close(self):
        """Close the reader and release resources."""
        if self._reader and self._lib:
            try:
                self._lib.free_safetensors_reader(self._reader)
            except (OSError, AttributeError):
                pass
            self._reader = None

    def get_tensor_data(self, name: str) -> Optional[bytes]:
        """
        Get tensor data as bytes.

        Args:
            name: Tensor name

        Returns:
            Tensor data as bytes, or None if not found
        """
        if not self._reader or not self._lib:
            return None

        size = ctypes.c_size_t()
        data_ptr = self._lib.safetensors_get_tensor_data(
            self._reader, name.encode("utf-8"), ctypes.byref(size)
        )

        if data_ptr and size.value > 0:
            return bytes(ctypes.string_at(data_ptr, size.value))
        return None

    def get_tensor_info(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get tensor info (shape, dtype, size).

        Args:
            name: Tensor name

        Returns:
            Dict with 'shape', 'dtype', 'size', or None if not found
        """
        if not self._reader or not self._lib:
            return None

        shape_ptr = ctypes.POINTER(ctypes.c_int)()
        ndim = ctypes.c_int()
        dtype = ctypes.create_string_buffer(16)
        data_size = ctypes.c_size_t()

        result = self._lib.safetensors_get_tensor_info(
            self._reader,
            name.encode("utf-8"),
            ctypes.byref(shape_ptr),
            ctypes.byref(ndim),
            dtype,
            ctypes.byref(data_size),
        )

        if result == 0:
            shape = [shape_ptr[i] for i in range(ndim.value)]
            return {"shape": shape, "dtype": dtype.value.decode("utf-8"), "size": data_size.value}
        return None

    def get_all_keys(self) -> List[str]:
        """
        Get all tensor keys.

        Returns:
            List of tensor names
        """
        if not self._reader or not self._lib:
            return []

        count = ctypes.c_int()
        keys_ptr = self._lib.safetensors_get_all_keys(self._reader, ctypes.byref(count))

        if keys_ptr:
            keys = [keys_ptr[i].decode("utf-8") for i in range(count.value)]
            return keys
        return []

    @property
    def is_available(self) -> bool:
        """Check if C++ backend is available."""
        return self._reader is not None


# ============================================================================
# CppLazyTensorLoader Wrapper
# ============================================================================


class CppLazyTensorLoader:
    """
    Python wrapper for C++ LazyTensorLoader with LRU eviction.

    Features:
    - On-demand tensor loading
    - LRU cache eviction
    - Configurable memory limits

    Usage:
        loader = CppLazyTensorLoader(reader, max_memory_mb=512)
        tensor = loader.get_tensor("layer.0.weight")
    """

    def __init__(self, reader: CppSafetensorsReader, max_memory_mb: int = 512):
        """
        Initialize LazyTensorLoader.

        Args:
            reader: SafetensorsReader instance
            max_memory_mb: Maximum memory to use in MB
        """
        self._loader = None
        self._lib = _load_library("lazy_tensor_loader")

        if self._lib and reader._reader:
            # Setup function signatures
            self._lib.create_lazy_loader.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._lib.create_lazy_loader.restype = ctypes.c_void_p

            self._lib.free_lazy_loader.argtypes = [ctypes.c_void_p]
            self._lib.free_lazy_loader.restype = None

            self._lib.lazy_get_tensor.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_char_p,
            ]
            self._lib.lazy_get_tensor.restype = ctypes.c_int

            # Create loader
            self._loader = self._lib.create_lazy_loader(reader._reader, max_memory_mb)

    def __del__(self):
        """Cleanup on destruction."""
        self.close()

    def close(self):
        """Close the loader and release resources."""
        if self._loader and self._lib:
            self._lib.free_lazy_loader(self._loader)
            self._loader = None

    def get_tensor(self, name: str) -> Optional[TensorResult]:
        """
        Get a tensor (loads on demand if not cached).

        Args:
            name: Tensor name

        Returns:
            TensorResult or None if not found
        """
        if not self._loader or not self._lib:
            return None

        data_ptr = ctypes.POINTER(ctypes.c_uint8)()
        data_size = ctypes.c_size_t()
        shape_ptr = ctypes.POINTER(ctypes.c_int)()
        ndim = ctypes.c_int()
        dtype = ctypes.create_string_buffer(16)

        result = self._lib.lazy_get_tensor(
            self._loader,
            name.encode("utf-8"),
            ctypes.byref(data_ptr),
            ctypes.byref(data_size),
            ctypes.byref(shape_ptr),
            ctypes.byref(ndim),
            dtype,
        )

        if result:
            data = bytes(ctypes.string_at(data_ptr, data_size.value))
            shape = [shape_ptr[i] for i in range(ndim.value)] if ndim.value > 0 else []

            return TensorResult(
                name=name, data=data, shape=shape, dtype=dtype.value.decode("utf-8"), success=True
            )
        return None

    def is_loaded(self, name: str) -> bool:
        """Check if a tensor is already loaded."""
        if not self._loader or not self._lib:
            return False
        return bool(self._lib.lazy_is_loaded(self._loader, name.encode("utf-8")))

    def unload_all(self):
        """Unload all tensors."""
        if self._loader and self._lib:
            self._lib.lazy_unload_all(self._loader)

    @property
    def is_available(self) -> bool:
        """Check if C++ backend is available."""
        return self._loader is not None


# ============================================================================
# CppTensorPreprocessor Wrapper
# ============================================================================


class CppTensorPreprocessor:
    """
    Python wrapper for C++ TensorPreprocessor.

    Features:
    - BF16 to F32 conversion
    - F16 to F32 conversion
    - OpenMP parallel processing

    Usage:
        f32_data = CppTensorPreprocessor.convert_bf16_to_f32(bf16_bytes)
    """

    _lib = _load_library("tensor_preprocessor")

    @staticmethod
    def convert_bf16_to_f32(data: bytes) -> List[float]:
        """
        Convert BF16 bytes to Float32 list.

        Args:
            data: Raw BF16 bytes (2 bytes per value)

        Returns:
            List of float32 values
        """
        if not CppTensorPreprocessor._lib:
            # Fallback to Python
            return _convert_bf16_to_f32_python(data)

        count = ctypes.c_int()
        result_ptr = CppTensorPreprocessor._lib.convert_bf16_bytes_to_f32_alloc(
            data, len(data), ctypes.byref(count)
        )

        if result_ptr:
            result = [result_ptr[i] for i in range(count.value)]
            return result
        return []

    @staticmethod
    def convert_f16_to_f32(data: bytes) -> List[float]:
        """
        Convert F16 bytes to Float32 list.

        Args:
            data: Raw F16 bytes (2 bytes per value)

        Returns:
            List of float32 values
        """
        if not CppTensorPreprocessor._lib:
            # Fallback to Python
            return _convert_f16_to_f32_python(data)

        count = ctypes.c_int()
        result_ptr = CppTensorPreprocessor._lib.convert_f16_bytes_to_f32_alloc(
            data, len(data), ctypes.byref(count)
        )

        if result_ptr:
            result = [result_ptr[i] for i in range(count.value)]
            return result
        return []


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _convert_bf16_to_f32_python(data: bytes) -> List[float]:
    """Pure Python BF16 to F32 conversion."""
    import struct

    result = []
    num_values = len(data) // 2

    for i in range(num_values):
        offset = i * 2
        bf16_uint16 = struct.unpack("<H", data[offset : offset + 2])[0]
        fp32_uint32 = bf16_uint16 << 16
        fp32_value = struct.unpack("<f", struct.pack("<I", fp32_uint32))[0]
        result.append(fp32_value)

    return result


def _convert_f16_to_f32_python(data: bytes) -> List[float]:
    """Pure Python F16 to F32 conversion."""
    import struct

    result = []
    num_values = len(data) // 2

    for i in range(num_values):
        offset = i * 2
        f16_uint16 = struct.unpack("<H", data[offset : offset + 2])[0]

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
            fp32_value = float("-inf") if sign else float("inf") if mant == 0 else float("nan")
        else:
            exp = exp - 15 + 127
            fp32_bits = (sign << 31) | (exp << 23) | (mant << 13)
            fp32_value = struct.unpack("<f", struct.pack("<I", fp32_bits))[0]

        result.append(fp32_value)

    return result


# ============================================================================
# Convenience Functions
# ============================================================================


def check_cpp_availability() -> Dict[str, bool]:
    """Check availability of all C++ libraries."""
    return {
        "safetensors_reader": _load_library("safetensors_reader") is not None,
        "lazy_loader": _load_library("lazy_tensor_loader") is not None,
        "tensor_preprocessor": _load_library("tensor_preprocessor") is not None,
    }


__all__ = [
    "CppSafetensorsReader",
    "CppLazyTensorLoader",
    "CppTensorPreprocessor",
    "TensorResult",
    "LoaderStats",
    "check_cpp_availability",
]
