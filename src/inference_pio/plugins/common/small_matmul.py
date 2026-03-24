"""
Small Matrix Multiplications - Python Wrapper

Provides optimized matrix multiplication for transformer sizes.

Usage:
    from inference_pio.plugins.common import small_matmul

    # Matrix multiplication: C = A @ B
    C = small_matmul.small_matmul(A, B, M, N, K)

    # Batched matrix multiplication
    C = small_matmul.batched_small_matmul(A, B, batch, M, N, K)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libsmall_matmul.dll",
        "libsmall_matmul.so",
        "small_matmul.dll",
        "small_matmul.so",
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
    lib.small_matmul.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.small_matmul.restype = None
    lib.batched_small_matmul.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.batched_small_matmul.restype = None
    lib.get_small_matmul_version.argtypes = []
    lib.get_small_matmul_version.restype = ctypes.c_char_p


def small_matmul(A: List[float], B: List[float], M: int, N: int, K: int) -> Optional[List[float]]:
    """Matrix multiplication: C = A @ B where A=[M,K], B=[K,N], C=[M,N]"""
    lib = _get_library()
    output_size = M * N
    output = [0.0] * output_size

    if lib is not None:
        A_array = (ctypes.c_float * len(A))(*A)
        B_array = (ctypes.c_float * len(B))(*B)
        output_array = (ctypes.c_float * output_size)(*output)
        lib.small_matmul(A_array, B_array, output_array, M, N, K)
        output = list(output_array)
    else:
        output = _small_matmul_python(A, B, M, N, K)

    return output


def batched_small_matmul(
    A: List[float], B: List[float], batch: int, M: int, N: int, K: int
) -> Optional[List[float]]:
    """Batched matrix multiplication: C[b] = A[b] @ B[b]"""
    lib = _get_library()
    output_size = batch * M * N
    output = [0.0] * output_size

    if lib is not None:
        A_array = (ctypes.c_float * len(A))(*A)
        B_array = (ctypes.c_float * len(B))(*B)
        output_array = (ctypes.c_float * output_size)(*output)
        lib.batched_small_matmul(A_array, B_array, output_array, batch, M, N, K)
        output = list(output_array)
    else:
        output = _batched_small_matmul_python(A, B, batch, M, N, K)

    return output


def _small_matmul_python(A: List[float], B: List[float], M: int, N: int, K: int) -> List[float]:
    """Pure Python matrix multiplication."""
    output = []
    for m in range(M):
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += A[m * K + k] * B[k * N + n]
            output.append(s)
    return output


def _batched_small_matmul_python(
    A: List[float], B: List[float], batch: int, M: int, N: int, K: int
) -> List[float]:
    """Pure Python batched matrix multiplication."""
    output = []
    for b in range(batch):
        a_offset = b * M * K
        b_offset = b * K * N
        b * M * N
        for m in range(M):
            for n in range(N):
                s = 0.0
                for k in range(K):
                    s += A[a_offset + m * K + k] * B[b_offset + k * N + n]
                output.append(s)
    return output


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_small_matmul_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = ["small_matmul", "batched_small_matmul", "get_version"]
