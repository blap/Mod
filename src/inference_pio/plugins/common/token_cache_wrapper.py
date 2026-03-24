"""
Token Cache - Python Wrapper

SEM FALLBACK - DLL e OBRIGATORIA.

Efficient token sequence hashing with C++ backend.

Usage:
    from inference_pio.plugins.common import token_cache

    # Compute rolling hash
    hash_val = token_cache.rolling_hash(tokens, length)

    # Compute FNV-1a hash
    hash_val = token_cache.fnv1a_hash(tokens, length)

    # Find prefix match in cache
    match_idx = token_cache.find_prefix_match(
        current_tokens, current_len,
        cache_tokens, cache_lengths, cache_hashes,
        num_entries, max_prefix_len
    )
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> ctypes.CDLL:
    """
    Load the C++ token_cache library - SEM FALLBACK.

    Returns:
        ctypes.CDLL: Loaded library instance

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    global _lib
    if _lib is not None:
        return _lib

    lib_name = "libtoken_cache.dll" if os.name == "nt" else "libtoken_cache.so"
    lib_path = Path(__file__).parent / lib_name

    if not lib_path.exists():
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== TOKEN CACHE ERROR - DLL NAO ENCONTRADA                   ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Required DLL not found: {lib_name}\n"
            f"\n"
            f"Expected path: {lib_path}\n"
            f"\n"
            f"This DLL is REQUIRED for Token Cache functionality.\n"
            f"Cannot continue without Token Cache optimization.\n"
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
        return _lib
    except OSError as e:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== TOKEN CACHE ERROR - FALHA AO CARREGAR DLL                ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Failed to load Token Cache DLL\n"
            f"\n"
            f"Path: {lib_path}\n"
            f"Error: {e}\n"
            f"\n"
            f"This DLL is REQUIRED for Token Cache functionality.\n"
            f"Cannot continue without Token Cache optimization.\n"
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

    # rolling_hash
    lib.rolling_hash.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # tokens
        ctypes.c_int,  # length
        ctypes.c_uint64,  # base
        ctypes.c_uint64,  # mod
    ]
    lib.rolling_hash.restype = ctypes.c_uint64

    # fnv1a_hash
    lib.fnv1a_hash.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # tokens
        ctypes.c_int,  # length
    ]
    lib.fnv1a_hash.restype = ctypes.c_uint64

    # longest_common_prefix
    lib.longest_common_prefix.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # tokens1
        ctypes.POINTER(ctypes.c_int),  # tokens2
        ctypes.c_int,  # len1
        ctypes.c_int,  # len2
    ]
    lib.longest_common_prefix.restype = ctypes.c_int

    # find_prefix_match
    lib.find_prefix_match.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # current_tokens
        ctypes.c_int,  # current_len
        ctypes.POINTER(ctypes.c_int),  # cache_tokens
        ctypes.POINTER(ctypes.c_int),  # cache_lengths
        ctypes.POINTER(ctypes.c_uint64),  # cache_hashes
        ctypes.c_int,  # num_cache_entries
        ctypes.c_int,  # max_prefix_len
    ]
    lib.find_prefix_match.restype = ctypes.c_int

    # batch_compute_hashes
    lib.batch_compute_hashes.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # tokens
        ctypes.POINTER(ctypes.c_int),  # lengths
        ctypes.c_int,  # num_sequences
        ctypes.c_int,  # max_length
        ctypes.POINTER(ctypes.c_uint64),  # hashes
    ]
    lib.batch_compute_hashes.restype = None

    # add_to_cache
    lib.add_to_cache.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # cache_tokens
        ctypes.POINTER(ctypes.c_uint64),  # cache_hashes
        ctypes.POINTER(ctypes.c_int),  # cache_lengths
        ctypes.POINTER(ctypes.c_int),  # tokens
        ctypes.c_int,  # length
        ctypes.c_uint64,  # hash
        ctypes.c_int,  # entry_index
        ctypes.c_int,  # max_length
    ]
    lib.add_to_cache.restype = None

    # get_token_cache_version
    lib.get_token_cache_version.argtypes = []
    lib.get_token_cache_version.restype = ctypes.c_char_p


def rolling_hash(
    tokens: List[int], length: int, base: int = 31, mod: int = 0  # 0 means 2^64
) -> int:
    """
    Compute rolling hash for token sequence - SEM FALLBACK.

    Args:
        tokens: Token sequence
        length: Sequence length
        base: Hash base (default: 31)
        mod: Hash modulus (default: 2^64)

    Returns:
        64-bit hash value

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    tokens_array = (ctypes.c_int * len(tokens))(*tokens)
    return lib.rolling_hash(tokens_array, length, base, mod)


def fnv1a_hash(tokens: List[int], length: int) -> int:
    """
    Compute FNV-1a hash for token sequence - SEM FALLBACK.

    Args:
        tokens: Token sequence
        length: Sequence length

    Returns:
        64-bit FNV-1a hash

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    tokens_array = (ctypes.c_int * len(tokens))(*tokens)
    return lib.fnv1a_hash(tokens_array, length)


def longest_common_prefix(tokens1: List[int], tokens2: List[int], len1: int, len2: int) -> int:
    """
    Find longest common prefix between two token sequences - SEM FALLBACK.

    Args:
        tokens1: First token sequence
        tokens2: Second token sequence
        len1: Length of first sequence
        len2: Length of second sequence

    Returns:
        Length of longest common prefix

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    t1_array = (ctypes.c_int * len(tokens1))(*tokens1)
    t2_array = (ctypes.c_int * len(tokens2))(*tokens2)
    return lib.longest_common_prefix(t1_array, t2_array, len1, len2)


def find_prefix_match(
    current_tokens: List[int],
    current_len: int,
    cache_tokens: List[int],
    cache_lengths: List[int],
    cache_hashes: List[int],
    num_cache_entries: int,
    max_prefix_len: int,
) -> int:
    """
    Find matching prefix in cache using rolling hash - SEM FALLBACK.

    Args:
        current_tokens: Current token sequence
        current_len: Current sequence length
        cache_tokens: Cached token sequences (flattened)
        cache_lengths: Lengths of cached sequences
        cache_hashes: Rolling hashes of cached sequences
        num_cache_entries: Number of entries in cache
        max_prefix_len: Maximum prefix length to consider

    Returns:
        Index of best matching prefix, -1 if no match

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK

    curr_array = (ctypes.c_int * len(current_tokens))(*current_tokens)
    cache_t_array = (ctypes.c_int * len(cache_tokens))(*cache_tokens)
    cache_l_array = (ctypes.c_int * len(cache_lengths))(*cache_lengths)
    cache_h_array = (ctypes.c_uint64 * len(cache_hashes))(*cache_hashes)

    return lib.find_prefix_match(
        curr_array,
        current_len,
        cache_t_array,
        cache_l_array,
        cache_h_array,
        num_cache_entries,
        max_prefix_len,
    )


def batch_compute_hashes(tokens: List[int], lengths: List[int], max_length: int) -> List[int]:
    """
    Compute hashes for multiple token sequences (batched) - SEM FALLBACK.

    Args:
        tokens: All token sequences (flattened)
        lengths: Lengths of each sequence
        max_length: Maximum sequence length

    Returns:
        List of hashes (one per sequence)

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK
    num_sequences = len(lengths)
    hashes = [0] * num_sequences

    tokens_array = (ctypes.c_int * len(tokens))(*tokens)
    lengths_array = (ctypes.c_int * num_sequences)(*lengths)
    hashes_array = (ctypes.c_uint64 * num_sequences)(*hashes)

    lib.batch_compute_hashes(tokens_array, lengths_array, num_sequences, max_length, hashes_array)

    return list(hashes_array)


def get_version() -> str:
    """Get token cache library version."""
    lib = _get_library()
    version = lib.get_token_cache_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "rolling_hash",
    "fnv1a_hash",
    "longest_common_prefix",
    "find_prefix_match",
    "batch_compute_hashes",
    "get_version",
]
