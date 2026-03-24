"""
Attention Tensor Direct - Python Wrapper

SEM FALLBACK - DLL e OBRIGATORIA.

Provides optimized attention computation using C++ backend with direct tensor access.

Usage:
    from inference_pio.plugins.common.attention_tensor_direct_wrapper import attention_tensor_direct

    # Usar lista Python nativa
    q = [[1.0] * head_dim for _ in range(seq_len * num_heads)]
    k = [[1.0] * head_dim for _ in range(seq_len * num_heads)]
    v = [[1.0] * head_dim for _ in range(seq_len * num_heads)]

    output = attention_tensor_direct(q, k, v, num_heads, seq_len, head_dim, scale)
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Union

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> ctypes.CDLL:
    """
    Load the C++ attention tensor direct library - SEM FALLBACK.

    Returns:
        ctypes.CDLL: Loaded library instance

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    global _lib
    if _lib is not None:
        return _lib

    # Try multiple possible DLL names
    lib_names = [
        "attention_tensor_direct.dll",
        "libattention_tensor_direct.dll",
    ]

    lib_path = None
    for lib_name in lib_names:
        candidate = Path(__file__).parent / lib_name
        if candidate.exists():
            lib_path = candidate
            break

    if lib_path is None:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== ATTENTION ERROR - DLL NAO ENCONTRADA                      ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Required DLL not found: {lib_names}\n"
            f"\n"
            f"Expected path: {Path(__file__).parent}\n"
            f"\n"
            f"This DLL is REQUIRED for Attention functionality.\n"
            f"Cannot continue without Attention optimization.\n"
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
            f"=== ATTENTION ERROR - FALHA AO CARREGAR DLL                   ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Failed to load Attention DLL\n"
            f"\n"
            f"Path: {lib_path}\n"
            f"Error: {e}\n"
            f"\n"
            f"This DLL is REQUIRED for Attention functionality.\n"
            f"Cannot continue without Attention optimization.\n"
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

    # attention_tensor_direct
    lib.attention_tensor_direct.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # q_ptr
        ctypes.POINTER(ctypes.c_float),  # k_ptr
        ctypes.POINTER(ctypes.c_float),  # v_ptr
        ctypes.POINTER(ctypes.c_float),  # out_ptr
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # head_dim
        ctypes.c_float,  # scale
    ]
    lib.attention_tensor_direct.restype = None

    # softmax_tensor_direct
    lib.softmax_tensor_direct.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # data_ptr
        ctypes.c_int,  # n
    ]
    lib.softmax_tensor_direct.restype = None

    # get_attention_tensor_direct_version
    lib.get_attention_tensor_direct_version.argtypes = []
    lib.get_attention_tensor_direct_version.restype = ctypes.c_char_p


def attention_tensor_direct(
    q: Union[List[float], List[List[float]]],
    k: Union[List[float], List[List[float]]],
    v: Union[List[float], List[List[float]]],
    num_heads: int,
    seq_len: int,
    head_dim: int,
    scale: float,
) -> List[float]:
    """
    Compute scaled dot-product attention using C++ backend - SEM FALLBACK.

    Args:
        q: Query tensor [seq_len, num_heads, head_dim] - lista plana ou aninhada
        k: Key tensor [seq_len, num_heads, head_dim] - lista plana ou aninhada
        v: Value tensor [seq_len, num_heads, head_dim] - lista plana ou aninhada
        num_heads: Number of attention heads
        seq_len: Sequence length
        head_dim: Head dimension
        scale: Scaling factor (1.0 / sqrt(head_dim))

    Returns:
        Output tensor [seq_len, num_heads, head_dim] como lista plana

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK

    # Converter para lista plana se necessário
    def flatten(data):
        if isinstance(data[0], list):
            result = []
            for item in data:
                if isinstance(item[0], list):
                    for sub in item:
                        result.extend(sub)
                else:
                    result.extend(item)
            return result
        return data

    q_flat = flatten(q)
    k_flat = flatten(k)
    v_flat = flatten(v)

    # Validar input shapes
    expected_size = seq_len * num_heads * head_dim
    if len(q_flat) != expected_size:
        raise ValueError(f"Query size {len(q_flat)} != expected {expected_size}")
    if len(k_flat) != expected_size:
        raise ValueError(f"Key size {len(k_flat)} != expected {expected_size}")
    if len(v_flat) != expected_size:
        raise ValueError(f"Value size {len(v_flat)} != expected {expected_size}")

    # Criar array ctypes
    q_arr = (ctypes.c_float * expected_size)(*q_flat)
    k_arr = (ctypes.c_float * expected_size)(*k_flat)
    v_arr = (ctypes.c_float * expected_size)(*v_flat)
    out_arr = (ctypes.c_float * expected_size)()

    # Get pointers
    q_ptr = ctypes.cast(q_arr, ctypes.POINTER(ctypes.c_float))
    k_ptr = ctypes.cast(k_arr, ctypes.POINTER(ctypes.c_float))
    v_ptr = ctypes.cast(v_arr, ctypes.POINTER(ctypes.c_float))
    out_ptr = ctypes.cast(out_arr, ctypes.POINTER(ctypes.c_float))

    # Call C++ function
    lib.attention_tensor_direct(q_ptr, k_ptr, v_ptr, out_ptr, num_heads, seq_len, head_dim, scale)

    return list(out_arr)


def softmax_tensor_direct(data: Union[List[float], List[List[float]]], n: int) -> List[float]:
    """
    Compute softmax using C++ backend - SEM FALLBACK.

    Args:
        data: Input data - lista plana ou aninhada
        n: Number of elements

    Returns:
        Softmax output como lista plana

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _get_library()  # SEM FALLBACK

    # Converter para lista plana se necessário
    if isinstance(data[0], list):
        data_flat = []
        for item in data:
            if isinstance(item[0], list):
                for sub in item:
                    data_flat.extend(sub)
            else:
                data_flat.extend(item)
    else:
        data_flat = list(data)

    # Criar array ctypes
    data_arr = (ctypes.c_float * n)(*data_flat)

    # Get pointer
    data_ptr = ctypes.cast(data_arr, ctypes.POINTER(ctypes.c_float))

    # Call C++ function
    lib.softmax_tensor_direct(data_ptr, n)

    return list(data_arr)


def get_version() -> str:
    """Get attention tensor direct library version."""
    lib = _get_library()
    version = lib.get_attention_tensor_direct_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "attention_tensor_direct",
    "softmax_tensor_direct",
    "get_version",
]
