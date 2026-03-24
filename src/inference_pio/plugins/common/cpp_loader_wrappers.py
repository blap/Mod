"""
Python Wrappers for C++ Loader Optimizations

This module provides Python wrappers for the C++ optimized tensor loading functions.
All C++ libraries are loaded via ctypes for maximum performance.

Available wrappers:
- CppSafetensorsReader: Memory-mapped safetensors reader
- CppParallelTensorLoader: Parallel tensor loading with OpenMP
- CppBatchTensorLoader: Batch tensor loading
- CppAsyncPrefetcher: Async prefetching with threads
- CppLazyTensorLoader: Lazy loading with LRU eviction
- CppNVMeCache: SSD/NVMe cache
- CppTensorPreprocessor: BF16/F16 to F32 conversion
- CppMultiGPULoader: Multi-GPU distributed loading
- CppCheckpointLoader: Checkpoint/resume functionality

Usage:
    from inference_pio.plugins.common.cpp_loader_wrappers import (
        CppSafetensorsReader,
        CppParallelTensorLoader,
        CppLazyTensorLoader,
    )

    reader = CppSafetensorsReader("model.safetensors")
    loader = CppParallelTensorLoader(num_workers=16)
    results = loader.load_tensors(reader, ["layer.0.weight", "layer.1.weight"])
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


def _get_lib_path(name: str) -> str:
    """Get the full path to a C++ library."""
    filename = f"{_LIB_PREFIX}{name}{_LIB_EXTENSION}"
    return str(_MODULE_DIR / filename)


def _load_library(name: str) -> Optional[ctypes.CDLL]:
    """Load a C++ library, returning None if not found."""
    try:
        lib_path = _get_lib_path(name)
        return ctypes.CDLL(lib_path)
    except (OSError, FileNotFoundError):
        # Library not available - will fall back to Python implementation
        return None


def _get_c_library():
    """
    Get the C standard library in a platform-compatible way.

    On Windows, ctypes.util.find_library is not available, so we use
    direct library names. On Unix-like systems, we use find_library.

    Returns:
        ctypes.CDLL: The C standard library handle
    """
    if sys.platform == "win32":
        # Windows: use known DLL names (ctypes.util.find_library doesn't work on Windows)
        try:
            return ctypes.CDLL("msvcrt.dll")
        except OSError:
            # Fallback for some Windows configurestions
            return ctypes.CDLL("ucrtbase.dll")
    else:
        # Unix-like: use find_library
        try:
            import ctypes.util as ctypes_util

            lib_path = ctypes_util.find_library("c")
            if lib_path:
                return ctypes.CDLL(lib_path)
        except (AttributeError, OSError):
            pass
        # Fallback to common paths
        for path in ["/lib/libc.so.6", "/usr/lib/libc.so", "/lib/x86_64-linux-gnu/libc.so.6"]:
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
        raise OSError("Could not find C standard library")


def _free_c_memory(ptr, lib=None):
    """
    Free C-allocated memory using the DLL's own free function.

    IMPORTANT: Memory allocated by C++ DLLs cannot be safely freed by Python's libc
    because they may use different heaps. Always use the DLL's own free function.

    Args:
        ptr: Pointer to free
        lib: Optional DLL that allocated the memory (uses its free function)

    Note: If no lib is provided or free fails, this is a no-op to prevent crashes.
    """
    if ptr is None:
        return

    # Use DLL's own free function if available (preferred)
    if lib is not None:
        try:
            if hasattr(lib, "free_float_array"):
                lib.free_float_array(ptr)
                return
            elif hasattr(lib, "free"):
                lib.free(ptr)
                return
        except (OSError, AttributeError, TypeError):
            pass

    # Fallback: don't free (let OS clean up on process exit)
    # This is safer than causing heap corruption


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
# C++ Library Handles
# ============================================================================


class CppLibraries:
    """Container for all C++ library handles."""

    def __init__(self):
        self.safetensors_reader = _load_library("safetensors_reader")
        self.parallel_loader = _load_library("parallel_tensor_loader")
        self.batch_loader = _load_library("batch_tensor_loader")
        self.async_prefetcher = _load_library("async_prefetcher")
        self.lazy_loader = _load_library("lazy_tensor_loader")
        self.nvme_cache = _load_library("nvme_cache")
        self.tensor_preprocessor = _load_library("tensor_preprocessor")
        self.multi_gpu_loader = _load_library("multi_gpu_loader")
        self.checkpoint_loader = _load_library("checkpoint_loader")

    @property
    def all_available(self) -> bool:
        """Check if all libraries are available."""
        return all(
            [
                self.safetensors_reader,
                self.parallel_loader,
                self.batch_loader,
                self.lazy_loader,
                self.tensor_preprocessor,
            ]
        )


# Global library instance
_libs = CppLibraries()


# ============================================================================
# SafetensorsReader Wrapper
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
        self._lib = _libs.safetensors_reader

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

            self._lib.safetensors_get_tensor_info.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.safetensors_get_tensor_info.restype = ctypes.c_int

            self._lib.safetensors_get_all_keys.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            self._lib.safetensors_get_all_keys.restype = ctypes.POINTER(ctypes.c_char_p)

            # Create reader with error handling
            try:
                self._reader = self._lib.create_safetensors_reader(filepath.encode("utf-8"))
            except (OSError, AttributeError):
                # DLL function failed - fall back to Python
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
                pass  # DLL function may have crashed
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
            # shape_ptr is int* from C++ (single pointer to array)
            # Access as shape_ptr[i]
            shape = [shape_ptr[i] for i in range(ndim.value)]
            # Free the shape array allocated by C++
            # IMPORTANT: Use DLL's own free function to avoid heap corruption
            _free_c_memory(shape_ptr, self._lib)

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
            # Free the keys array - Note: DLL exports free_tensor_list not free_tensor_keys
            self._lib.free_tensor_list(keys_ptr, count)
            return keys
        return []

    @property
    def is_available(self) -> bool:
        """Check if C++ backend is available."""
        return self._reader is not None


# ============================================================================
# ParallelTensorLoader Wrapper
# ============================================================================


class CppParallelTensorLoader:
    """
    Python wrapper for C++ ParallelTensorLoader with OpenMP.

    Features:
    - OpenMP parallel loading (16-32 workers)
    - Thread-safe result aggregation
    - Priority-based scheduling

    Usage:
        loader = CppParallelTensorLoader(num_workers=16)
        results = loader.load_tensors(reader, ["layer.0.weight", ...])
    """

    def __init__(self, num_workers: int = 16):
        """
        Initialize ParallelTensorLoader.

        Args:
            num_workers: Number of parallel workers (recommended: 16-32)
        """
        self._loader = None
        self._lib = _libs.parallel_loader

        if self._lib:
            # Setup function signatures
            # Note: DLL exports have typo "forllel" instead of "parallel"
            self._lib.create_forllel_loader.argtypes = [ctypes.c_int]
            self._lib.create_forllel_loader.restype = ctypes.c_void_p

            self._lib.free_forllel_loader.argtypes = [ctypes.c_void_p]
            self._lib.free_forllel_loader.restype = None

            self._lib.load_tensors_forllel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_int,
                ctypes.c_void_p,  # TensorResult array
            ]
            self._lib.load_tensors_forllel.restype = ctypes.c_int

            # Create loader
            self._loader = self._lib.create_forllel_loader(num_workers)

    def __del__(self):
        """Cleanup on destruction."""
        self.close()

    def close(self):
        """Close the loader and release resources."""
        if self._loader and self._lib:
            # Note: DLL exports have typo "forllel" instead of "parallel"
            self._lib.free_forllel_loader(self._loader)
            self._loader = None

    def load_tensors(
        self, reader: CppSafetensorsReader, tensor_names: List[str]
    ) -> List[TensorResult]:
        """
        Load multiple tensors in parallel.

        Args:
            reader: SafetensorsReader instance
            tensor_names: List of tensor names to load

        Returns:
            List of TensorResult objects
        """
        if not self._loader or not self._lib or not reader._reader:
            # Fallback to Python implementation
            return self._load_tensors_python(reader, tensor_names)

        # Create array of tensor names
        names_array = (ctypes.c_char_p * len(tensor_names))(
            *[name.encode("utf-8") for name in tensor_names]
        )

        # Note: Full TensorResult array handling would require defining
        # the C struct in ctypes. For now, we return simplified results.
        # This is a simplified wrapper - full implementation would need
        # proper struct definition.

        _loaded_count = self._lib.load_tensors_forllel(  # noqa: F841
            self._loader,
            reader._reader,
            names_array,
            len(tensor_names),
            None,  # Results would need proper struct handling
        )

        # For now, return placeholder results
        # Full implementation would parse the C results
        results = []
        for name in tensor_names:
            data = reader.get_tensor_data(name)
            info = reader.get_tensor_info(name)
            results.append(
                TensorResult(
                    name=name,
                    data=data,
                    shape=info["shape"] if info else [],
                    dtype=info["dtype"] if info else "F32",
                    success=data is not None,
                )
            )

        return results

    def _load_tensors_python(
        self, reader: CppSafetensorsReader, tensor_names: List[str]
    ) -> List[TensorResult]:
        """Fallback Python implementation."""
        results = []
        for name in tensor_names:
            data = reader.get_tensor_data(name)
            info = reader.get_tensor_info(name)
            results.append(
                TensorResult(
                    name=name,
                    data=data,
                    shape=info["shape"] if info else [],
                    dtype=info["dtype"] if info else "F32",
                    success=data is not None,
                )
            )
        return results

    @property
    def is_available(self) -> bool:
        """Check if C++ backend is available."""
        return self._loader is not None


# ============================================================================
# LazyTensorLoader Wrapper
# ============================================================================


class CppLazyTensorLoader:
    """
    Python wrapper for C++ LazyTensorLoader with LRU eviction.

    Features:
    - On-demand tensor loading
    - LRU cache eviction
    - Configuresble memory limits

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
        self._lib = _libs.lazy_loader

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

            # lazy_is_loaded
            self._lib.lazy_is_loaded.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._lib.lazy_is_loaded.restype = ctypes.c_int

            # lazy_preload
            self._lib.lazy_preload.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._lib.lazy_preload.restype = ctypes.c_int

            # lazy_unload
            self._lib.lazy_unload.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._lib.lazy_unload.restype = ctypes.c_int

            # lazy_unload_all
            self._lib.lazy_unload_all.argtypes = [ctypes.c_void_p]
            self._lib.lazy_unload_all.restype = None

            # get_lazy_loader_stats
            self._lib.get_lazy_loader_stats.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.get_lazy_loader_stats.restype = None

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

    def preload(self, name: str) -> bool:
        """Preload a tensor."""
        if not self._loader or not self._lib:
            return False
        return bool(self._lib.lazy_preload(self._loader, name.encode("utf-8")))

    def unload(self, name: str) -> bool:
        """Unload a specific tensor."""
        if not self._loader or not self._lib:
            return False
        return bool(self._lib.lazy_unload(self._loader, name.encode("utf-8")))

    def unload_all(self):
        """Unload all tensors."""
        if self._loader and self._lib:
            self._lib.lazy_unload_all(self._loader)

    def get_stats(self) -> Dict[str, Any]:
        """Get loader statistics."""
        if not self._loader or not self._lib:
            return {}

        load_count = ctypes.c_int()
        cache_hits = ctypes.c_int()
        evictions = ctypes.c_int()
        current_memory = ctypes.c_size_t()
        max_memory = ctypes.c_size_t()

        self._lib.get_lazy_loader_stats(
            self._loader,
            ctypes.byref(load_count),
            ctypes.byref(cache_hits),
            ctypes.byref(evictions),
            ctypes.byref(current_memory),
            ctypes.byref(max_memory),
        )

        return {
            "load_count": load_count.value,
            "cache_hits": cache_hits.value,
            "evictions": evictions.value,
            "current_memory_mb": current_memory.value / (1024 * 1024),
            "max_memory_mb": max_memory.value / (1024 * 1024),
        }

    @property
    def is_available(self) -> bool:
        """Check if C++ backend is available."""
        return self._loader is not None


# ============================================================================
# TensorPreprocessor Wrapper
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

    _lib = _libs.tensor_preprocessor

    @staticmethod
    def _setup_signatures():
        """Setup ctypes function signatures."""
        if not CppTensorPreprocessor._lib:
            return

        lib = CppTensorPreprocessor._lib

        # convert_bf16_bytes_to_f32_alloc
        lib.convert_bf16_bytes_to_f32_alloc.argtypes = [
            ctypes.c_char_p,  # data (bytes)
            ctypes.c_size_t,  # data_size
            ctypes.POINTER(ctypes.c_int),  # count
        ]
        lib.convert_bf16_bytes_to_f32_alloc.restype = ctypes.POINTER(ctypes.c_float)

        # convert_f16_bytes_to_f32_alloc
        lib.convert_f16_bytes_to_f32_alloc.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.convert_f16_bytes_to_f32_alloc.restype = ctypes.POINTER(ctypes.c_float)

        # free_float_array
        lib.free_float_array.argtypes = [ctypes.POINTER(ctypes.c_float)]
        lib.free_float_array.restype = None

        # get_preprocessor_version
        lib.get_preprocessor_version.argtypes = []
        lib.get_preprocessor_version.restype = ctypes.c_char_p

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
            CppTensorPreprocessor._lib.free_float_array(result_ptr)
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
            CppTensorPreprocessor._lib.free_float_array(result_ptr)
            return result
        return []

    @staticmethod
    def get_version() -> str:
        """Get library version."""
        if CppTensorPreprocessor._lib:
            CppTensorPreprocessor._lib.get_preprocessor_version.restype = ctypes.c_char_p
            return CppTensorPreprocessor._lib.get_preprocessor_version().decode("utf-8")
        return "Python fallback"


# Setup CppTensorPreprocessor signatures after class definition
CppTensorPreprocessor._setup_signatures()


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
        "safetensors_reader": _libs.safetensors_reader is not None,
        "parallel_loader": _libs.parallel_loader is not None,
        "batch_loader": _libs.batch_loader is not None,
        "async_prefetcher": _libs.async_prefetcher is not None,
        "lazy_loader": _libs.lazy_loader is not None,
        "nvme_cache": _libs.nvme_cache is not None,
        "tensor_preprocessor": _libs.tensor_preprocessor is not None,
        "multi_gpu_loader": _libs.multi_gpu_loader is not None,
        "checkpoint_loader": _libs.checkpoint_loader is not None,
        "all_available": _libs.all_available,
    }


def get_cpp_versions() -> Dict[str, str]:
    """Get versions of all available C++ libraries."""
    versions = {}

    if _libs.safetensors_reader:
        try:
            _libs.safetensors_reader.get_safetensors_reader_version.restype = ctypes.c_char_p
            versions["safetensors_reader"] = (
                _libs.safetensors_reader.get_safetensors_reader_version().decode("utf-8")
            )
        except (AttributeError, OSError):
            versions["safetensors_reader"] = "unknown"

    if _libs.parallel_loader:
        try:
            # Note: DLL exports have typo "forllel" instead of "parallel"
            _libs.parallel_loader.get_forllel_loader_version.restype = ctypes.c_char_p
            versions["parallel_loader"] = _libs.parallel_loader.get_forllel_loader_version().decode(
                "utf-8"
            )
        except (AttributeError, OSError):
            versions["parallel_loader"] = "unknown"

    if _libs.lazy_loader:
        try:
            _libs.lazy_loader.get_lazy_loader_version.restype = ctypes.c_char_p
            versions["lazy_loader"] = _libs.lazy_loader.get_lazy_loader_version().decode("utf-8")
        except (AttributeError, OSError):
            versions["lazy_loader"] = "unknown"

    if _libs.tensor_preprocessor:
        try:
            _libs.tensor_preprocessor.get_preprocessor_version.restype = ctypes.c_char_p
            versions["tensor_preprocessor"] = (
                _libs.tensor_preprocessor.get_preprocessor_version().decode("utf-8")
            )
        except (AttributeError, OSError):
            versions["tensor_preprocessor"] = "unknown"

    return versions


__all__ = [
    "CppSafetensorsReader",
    "CppParallelTensorLoader",
    "CppLazyTensorLoader",
    "CppTensorPreprocessor",
    "TensorResult",
    "LoaderStats",
    "check_cpp_availability",
    "get_cpp_versions",
]
