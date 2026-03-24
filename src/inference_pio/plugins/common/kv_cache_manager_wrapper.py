"""
KV Cache Manager - Python Wrapper

SEM FALLBACK - DLL e OBRIGATORIA.

Provides efficient KV cache management for transformer inference.
Uses C++ backend - NO PYTHON FALLBACK.
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Tuple

_lib: Optional[ctypes.CDLL] = None
_KVCacheHandle = None
_DLL_LOADED = False


def _load_library() -> ctypes.CDLL:
    """
    Load the C++ KV cache manager library - SEM FALLBACK.

    Returns:
        ctypes.CDLL: Loaded library instance

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    global _lib, _DLL_LOADED

    if _lib is not None:
        return _lib

    lib_name = "libkv_cache_manager.dll" if os.name == "nt" else "libkv_cache_manager.so"
    lib_path = Path(__file__).parent / lib_name

    if not lib_path.exists():
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== KV CACHE ERROR - DLL NAO ENCONTRADA                      ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Required DLL not found: {lib_name}\n"
            f"\n"
            f"Expected path: {lib_path}\n"
            f"\n"
            f"This DLL is REQUIRED for KV Cache functionality.\n"
            f"Cannot continue without KV Cache optimization.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Ensure all DLLs are in:\n"
            f"     {os.path.dirname(__file__)}\n"
            f"  2. Run build script: python scripts/build_dlls.py\n"
            f"  3. Check that C++ build completed successfully\n"
            f"\n"
            f"{'=' * 70}\n"
        )

    try:
        _lib = ctypes.CDLL(str(lib_path))
        _setup_function_signatures(_lib)
        _DLL_LOADED = True
        return _lib
    except OSError as e:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== KV CACHE ERROR - FALHA AO CARREGAR DLL                   ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Failed to load KV Cache Manager DLL\n"
            f"\n"
            f"Path: {lib_path}\n"
            f"Error: {e}\n"
            f"\n"
            f"This DLL is REQUIRED for KV Cache functionality.\n"
            f"Cannot continue without KV Cache optimization.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Check if DLL is corrupted - rebuild if necessary\n"
            f"  2. Ensure all dependencies are installed\n"
            f"  3. Run: python scripts/build_dlls.py\n"
            f"\n"
            f"{'=' * 70}\n"
        )


def _get_library() -> ctypes.CDLL:
    """Get library instance - SEM FALLBACK."""
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""
    global _KVCacheHandle

    # KVCacheHandle is an opaque pointer (void*)
    # kv_cache_allocate takes a pointer to this handle (void**)
    _KVCacheHandle = ctypes.c_void_p

    # kv_cache_allocate - takes pointer to handle
    lib.kv_cache_allocate.argtypes = [
        ctypes.POINTER(_KVCacheHandle),  # void** - pointer to handle
        ctypes.c_int,  # num_layers
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # max_seq_len
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_dim
    ]
    lib.kv_cache_allocate.restype = ctypes.c_int

    # kv_cache_free - takes the handle directly
    lib.kv_cache_free.argtypes = [_KVCacheHandle]
    lib.kv_cache_free.restype = None

    # kv_cache_set_slice
    lib.kv_cache_set_slice.argtypes = [
        _KVCacheHandle,
        ctypes.c_int,  # layer
        ctypes.c_int,  # batch_idx
        ctypes.c_int,  # start_pos
        ctypes.POINTER(ctypes.c_float),  # k_data
        ctypes.POINTER(ctypes.c_float),  # v_data
        ctypes.c_int,  # seq_len
    ]
    lib.kv_cache_set_slice.restype = None

    # kv_cache_slice
    lib.kv_cache_slice.argtypes = [
        _KVCacheHandle,
        ctypes.c_int,  # layer
        ctypes.c_int,  # batch_idx
        ctypes.c_int,  # start_pos
        ctypes.c_int,  # seq_len
        ctypes.POINTER(ctypes.c_float),  # k_out
        ctypes.POINTER(ctypes.c_float),  # v_out
    ]
    lib.kv_cache_slice.restype = None

    # kv_cache_get_memory_mb
    lib.kv_cache_get_memory_mb.argtypes = [_KVCacheHandle]
    lib.kv_cache_get_memory_mb.restype = ctypes.c_float

    # get_kv_cache_version
    lib.get_kv_cache_version.argtypes = []
    lib.get_kv_cache_version.restype = ctypes.c_char_p


class KVCache:
    """
    KV Cache manager for transformer inference.

    SEM FALLBACK - usa apenas C++ backend.
    """

    def __init__(
        self,
        num_layers: int = 28,
        batch_size: int = 1,
        max_seq_len: int = 512,
        num_kv_heads: int = 8,
        head_dim: int = 128,
    ):
        """
        Initialize KV Cache - SEM FALLBACK.

        Args:
            num_layers: Number of transformer layers
            batch_size: Batch size
            max_seq_len: Maximum sequence length
            num_kv_heads: Number of KV heads
            head_dim: Head dimension

        Raises:
            RuntimeError: Se falhar alocacao ou DLL nao disponivel
        """
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self._cache = None
        self._using_cpp = True  # SEMPRE usa C++

        # CARREGAR DLL - SEM FALLBACK
        lib = _get_library()

        # Create a void* pointer variable that will receive the handle
        cache_ptr = _KVCacheHandle()

        # Call allocate - pass by reference so C++ can write the handle
        result = lib.kv_cache_allocate(
            ctypes.byref(cache_ptr), num_layers, batch_size, max_seq_len, num_kv_heads, head_dim
        )

        if result != 0:
            raise RuntimeError(
                f"\n{'=' * 70}\n"
                f"=== KV CACHE ERROR - FALHA NA ALOCACAO                   ===\n"
                f"{'=' * 70}\n"
                f"\n"
                f"Failed to allocate KV Cache\n"
                f"\n"
                f"Configuration:\n"
                f"  num_layers: {num_layers}\n"
                f"  batch_size: {batch_size}\n"
                f"  max_seq_len: {max_seq_len}\n"
                f"  num_kv_heads: {num_kv_heads}\n"
                f"  head_dim: {head_dim}\n"
                f"\n"
                f"Error code: {result}\n"
                f"\n"
                f"This is likely due to insufficient memory.\n"
                f"Try reducing batch_size or max_seq_len.\n"
                f"\n"
                f"{'=' * 70}\n"
            )

        # Store the handle value
        self._cache = cache_ptr

    def set_slice(
        self,
        layer: int,
        batch_idx: int,
        start_pos: int,
        k_data: List[float],
        v_data: List[float],
        seq_len: int,
    ) -> None:
        """
        Store K/V data at position in cache - SEM FALLBACK.

        Args:
            layer: Layer index
            batch_idx: Batch index
            start_pos: Start position in sequence
            k_data: Key data
            v_data: Value data
            seq_len: Sequence length
        """
        lib = _get_library()
        k_array = (ctypes.c_float * len(k_data))(*k_data)
        v_array = (ctypes.c_float * len(v_data))(*v_data)
        lib.kv_cache_set_slice(self._cache, layer, batch_idx, start_pos, k_array, v_array, seq_len)

    def slice(
        self, layer: int, batch_idx: int, start_pos: int, seq_len: int
    ) -> Tuple[List[float], List[float]]:
        """
        Retrieve K/V data from cache - SEM FALLBACK.

        Args:
            layer: Layer index
            batch_idx: Batch index
            start_pos: Start position in sequence
            seq_len: Sequence length

        Returns:
            Tuple of (k_data, v_data)
        """
        lib = _get_library()
        output_size = seq_len * self.num_kv_heads * self.head_dim
        k_out = (ctypes.c_float * output_size)()
        v_out = (ctypes.c_float * output_size)()

        lib.kv_cache_slice(self._cache, layer, batch_idx, start_pos, seq_len, k_out, v_out)

        return list(k_out), list(v_out)

    def get_memory_mb(self) -> float:
        """Get memory usage in MB."""
        lib = _get_library()
        return lib.kv_cache_get_memory_mb(self._cache)

    def free(self) -> None:
        """Free cache resources."""
        if self._cache is not None:
            lib = _get_library()
            lib.kv_cache_free(self._cache)
            self._cache = None


def get_version() -> str:
    """Get KV cache manager library version."""
    lib = _get_library()
    version = lib.get_kv_cache_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = ["KVCache", "get_version"]
