"""
KV Cache Prefix Matching Wrapper - Python Interface

Wrapper Python para kv_cache_prefix.dll
Funcionalidades:
- Compute prefix hash for token sequences
- Store and find prefixes in cache
- Get cache statistics

Usage:
    from inference_pio.plugins.common.kv_cache_prefix_wrapper import (
        KVCachePrefix,
        compute_prefix_hash,
        store_prefix,
        find_prefix
    )

    # Compute hash for token sequence
    hash_val = compute_prefix_hash(tokens)

    # Store prefix
    store_prefix(hash_val, length, layer_idx)

    # Find prefix
    found = find_prefix(hash_val, length, layer_idx)
"""

import ctypes
from pathlib import Path

# Get the directory of this file
_lib_dir = Path(__file__).parent

# Load kv_cache_prefix.dll
_kv_cache_prefix = None


def _load_library():
    """Load kv_cache_prefix.dll if it exists."""
    global _kv_cache_prefix
    lib_path = _lib_dir / "kv_cache_prefix.dll"
    if lib_path.exists():
        try:
            _kv_cache_prefix = ctypes.CDLL(str(lib_path))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load kv_cache_prefix.dll: {e}")
            return False
    return False


# Try to load on import
_load_library()


def compute_prefix_hash(tokens):
    """
    Compute rolling hash for token sequence.

    Args:
        tokens: List of token values (float or int)

    Returns:
        Hash value (uint64)
    """
    if not _kv_cache_prefix:
        return 0

    if not tokens:
        return 0

    # Convert to ctypes array
    if isinstance(tokens[0], float):
        arr = (ctypes.c_float * len(tokens))(*tokens)
        _kv_cache_prefix.kv_cache_compute_prefix_hash.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        _kv_cache_prefix.kv_cache_compute_prefix_hash.restype = ctypes.c_uint64
        return _kv_cache_prefix.kv_cache_compute_prefix_hash(arr, len(tokens))
    else:
        arr = (ctypes.c_int * len(tokens))(*tokens)
        _kv_cache_prefix.kv_cache_compute_prefix_hash_int.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        _kv_cache_prefix.kv_cache_compute_prefix_hash_int.restype = ctypes.c_uint64
        return _kv_cache_prefix.kv_cache_compute_prefix_hash_int(arr, len(tokens))


def store_prefix(hash_val, length, layer_idx=0):
    """
    Store prefix hash in cache.

    Args:
        hash_val: Hash value
        length: Prefix length
        layer_idx: Layer index (default: 0)
    """
    if not _kv_cache_prefix:
        return

    _kv_cache_prefix.kv_cache_store_prefix.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    _kv_cache_prefix.kv_cache_store_prefix(hash_val, length, layer_idx)


def find_prefix(hash_val, length, layer_idx=0):
    """
    Find prefix in cache.

    Args:
        hash_val: Hash value
        length: Expected length
        layer_idx: Layer index (default: 0)

    Returns:
        1 if found, 0 otherwise
    """
    if not _kv_cache_prefix:
        return 0

    _kv_cache_prefix.kv_cache_find_prefix.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    _kv_cache_prefix.kv_cache_find_prefix.restype = ctypes.c_int
    return _kv_cache_prefix.kv_cache_find_prefix(hash_val, length, layer_idx)


def find_longest_prefix(hash_val, max_length, layer_idx=0):
    """
    Find longest matching prefix.

    Args:
        hash_val: Hash value
        max_length: Maximum length to consider
        layer_idx: Layer index

    Returns:
        Length of longest matching prefix
    """
    if not _kv_cache_prefix:
        return 0

    _kv_cache_prefix.kv_cache_find_longest_prefix.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    _kv_cache_prefix.kv_cache_find_longest_prefix.restype = ctypes.c_int
    return _kv_cache_prefix.kv_cache_find_longest_prefix(hash_val, max_length, layer_idx)


def get_stats():
    """
    Get prefix cache statistics.

    Returns:
        Dictionary with total_entries and hit_rate
    """
    if not _kv_cache_prefix:
        return {"total_entries": 0, "hit_rate": 0.0}

    total_entries = ctypes.c_int()
    hit_rate = ctypes.c_float()

    _kv_cache_prefix.kv_cache_prefix_stats.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    _kv_cache_prefix.kv_cache_prefix_stats(ctypes.byref(total_entries), ctypes.byref(hit_rate))

    return {"total_entries": total_entries.value, "hit_rate": hit_rate.value}


def reset():
    """Reset prefix cache."""
    if _kv_cache_prefix:
        _kv_cache_prefix.kv_cache_prefix_reset()


def version():
    """Get version string."""
    if _kv_cache_prefix:
        _kv_cache_prefix.kv_cache_prefix_version.restype = ctypes.c_char_p
        return _kv_cache_prefix.kv_cache_prefix_version().decode("utf-8")
    return "N/A"


# Export all functions
__all__ = [
    "compute_prefix_hash",
    "store_prefix",
    "find_prefix",
    "find_longest_prefix",
    "get_stats",
    "reset",
    "version",
]
