"""
Flash Attention Wrapper - Python Interface

Wrapper Python para Flash Attention V3 Unificado em C++ com OpenMP.

Flash Attention reduz complexidade de O(N²) para O(N) através de blocking,
tornando-o ideal para vision encoders com sequências longas.

Versão current: V3 Unificado
- Detecção runtime de AVX2/AVX-512
- Fallback automático para CPUs sem AVX2
- Cache blocking/tiling otimizado
- Suporte a causal mask e attention mask

Usage:
    from inference_pio.plugins.cpu.native_src import flash_attention_wrapper as fa

    # Configuresção Vision Encoder
    B, N, D = 1, 576, 1024  # Batch, patches, hidden_dim
    num_heads = 16
    head_dim = D // num_heads  # 64

    # Createsr tensors de example
    Q = [1.0] * (B * N * D)
    K = [1.0] * (B * N * D)
    V = [1.0] * (B * N * D)

    # Executesr Flash Attention V3 (automático)
    output = fa.flash_attention(Q, K, V, B, N, D, num_heads)

    # Obter features disponíveis
    features = fa.get_features()
"""

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Tuple

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ flash attention library."""
    global _lib
    if _lib is not None:
        return _lib

    # Windows uses 'flash_attention.dll', Linux uses 'libflash_attention.so'
    if os.name == "nt":
        lib_names = ["flash_attention.dll", "libflash_attention.dll"]
    else:
        lib_names = ["libflash_attention.so"]

    # Search paths - corrected to match actual DLL locations
    search_paths = [
        Path(__file__).parent.parent / "cpp_src",  # cpu/cpp_src/ (primary location)
        Path(__file__).parent.parent.parent / "common",  # plugins/common/ (fallback)
        Path(__file__).parent,  # cpu/native_src/ (legacy fallback)
    ]

    for lib_name in lib_names:
        for base_path in search_paths:
            lib_path = base_path / lib_name
            if lib_path.exists():
                try:
                    _lib = ctypes.CDLL(str(lib_path))
                    _setup_function_signatures(_lib)
                    return _lib
                except OSError as e:
                    print(f"Failed to load {lib_path}: {e}")
                    continue

    return None


def _get_library() -> Optional[ctypes.CDLL]:
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    """Setup C++ function signatures for ctypes."""

    # flash_attention (unified V3)
    lib.flash_attention.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # head_dim
        ctypes.c_int,  # causal
        ctypes.POINTER(ctypes.c_float),  # attention_mask (can be NULL)
    ]
    lib.flash_attention.restype = ctypes.c_int

    # flash_attention_with_qkv (unified V3)
    lib.flash_attention_with_qkv.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # hidden_states
        ctypes.POINTER(ctypes.c_float),  # qkv_weight
        ctypes.POINTER(ctypes.c_float),  # qkv_bias
        ctypes.POINTER(ctypes.c_float),  # out_weight
        ctypes.POINTER(ctypes.c_float),  # out_bias
        ctypes.POINTER(ctypes.c_float),  # output
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # causal
    ]
    lib.flash_attention_with_qkv.restype = ctypes.c_int

    # get_flash_attention_version
    lib.get_flash_attention_version.argtypes = []
    lib.get_flash_attention_version.restype = ctypes.c_char_p

    # get_flash_attention_features
    lib.get_flash_attention_features.argtypes = []
    lib.get_flash_attention_features.restype = ctypes.c_char_p


def flash_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    causal: int = 0,
    attention_mask: Optional[List[float]] = None,
) -> List[float]:
    """
    Flash Attention V3 Unificado.

    Implementation unificada com detecção runtime de AVX2/AVX-512:
    - CPUs com AVX-512: usa vetorização AVX-512
    - CPUs com AVX2: usa vetorização AVX2
    - CPUs sem AVX2: usa fallback portable

    Args:
        Q: Query tensor [B, N, D] (flattened)
        K: Key tensor [B, N, D] (flattened)
        V: Value tensor [B, N, D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads
        causal: Causal mask flag (1=true, 0=false)
        attention_mask: Optional attention mask [N, N] or None

    Returns:
        Output tensor [B, N, D] (flattened)
    """
    lib = _get_library()
    head_dim = D // num_heads

    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * output_size)(*output)

        mask_array = None
        if attention_mask is not None:
            mask_array = (ctypes.c_float * len(attention_mask))(*attention_mask)

        ret = lib.flash_attention(
            Q_array, K_array, V_array, O_array, B, N, D, num_heads, head_dim, causal, mask_array
        )

        if ret != 0:
            raise RuntimeError("Flash Attention execution failed")

        return list(O_array)
    else:
        raise RuntimeError("Flash Attention C++ library not found")


def flash_attention_with_qkv(
    hidden_states: List[float],
    qkv_weight: List[float],
    qkv_bias: List[float],
    out_weight: List[float],
    out_bias: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    causal: int = 0,
) -> List[float]:
    """
    Flash Attention V3 com QKV projection integrado.

    Combina QKV projection + Flash Attention em uma única function
    para reduzir overhead de memory.

    Args:
        hidden_states: Input [B, N, D] (flattened)
        qkv_weight: QKV weight [3*D, D] (flattened)
        qkv_bias: QKV bias [3*D] (flattened)
        out_weight: Output weight [D, D] (flattened)
        out_bias: Output bias [D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads
        causal: Causal mask flag (1=true, 0=false)

    Returns:
        Output tensor [B, N, D] (flattened)
    """
    lib = _get_library()
    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        hidden_array = (ctypes.c_float * len(hidden_states))(*hidden_states)
        qkv_w_array = (ctypes.c_float * len(qkv_weight))(*qkv_weight)
        qkv_b_array = (ctypes.c_float * len(qkv_bias))(*qkv_bias)
        out_w_array = (ctypes.c_float * len(out_weight))(*out_weight)
        out_b_array = (ctypes.c_float * len(out_bias))(*out_bias)
        O_array = (ctypes.c_float * output_size)(*output)

        ret = lib.flash_attention_with_qkv(
            hidden_array,
            qkv_w_array,
            qkv_b_array,
            out_w_array,
            out_b_array,
            O_array,
            B,
            N,
            D,
            num_heads,
            causal,
        )

        if ret != 0:
            raise RuntimeError("Flash Attention QKV execution failed")

        return list(O_array)
    else:
        raise RuntimeError("Flash Attention C++ library not found")


def get_timestamp_us() -> float:
    """
    Get timestamp in microseconds for benchmarking.

    Returns:
        Timestamp in microseconds
    """
    lib = _get_library()
    if lib is not None:
        return lib.get_timestamp_us()
    return 0.0


def benchmark_flash_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    causal: int = 0,
    num_runs: int = 10,
) -> Tuple[float, List[float]]:
    """
    Benchmark Flash Attention V3.

    Args:
        Q: Query tensor [B, N, D] (flattened)
        K: Key tensor [B, N, D] (flattened)
        V: Value tensor [B, N, D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads
        causal: Causal mask flag (1=true, 0=false)
        num_runs: Number of benchmark runs

    Returns:
        Tuple of (average_time_ms, output)
    """
    lib = _get_library()
    if lib is None:
        raise RuntimeError("Flash Attention C++ library not found")

    head_dim = D // num_heads
    output_size = B * N * D

    Q_array = (ctypes.c_float * len(Q))(*Q)
    K_array = (ctypes.c_float * len(K))(*K)
    V_array = (ctypes.c_float * len(V))(*V)
    O_array = (ctypes.c_float * output_size)()

    # Warmup
    lib.flash_attention(
        Q_array, K_array, V_array, O_array, B, N, D, num_heads, head_dim, causal, None
    )

    # Benchmark
    total_time = 0.0
    for _ in range(num_runs):
        start = lib.get_timestamp_us()
        lib.flash_attention(
            Q_array, K_array, V_array, O_array, B, N, D, num_heads, head_dim, causal, None
        )
        end = lib.get_timestamp_us()
        total_time += end - start

    avg_time_ms = (total_time / num_runs) / 1000.0
    return avg_time_ms, list(O_array)


def get_version() -> str:
    """Get flash attention library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (library not found)"
    version = lib.get_flash_attention_version()
    return version.decode("utf-8") if version else "Unknown"


def get_features() -> str:
    """Get flash attention library features."""
    lib = _get_library()
    if lib is None:
        return "N/A (library not found)"
    features = lib.get_flash_attention_features()
    return features.decode("utf-8") if features else "Unknown"


def is_available() -> bool:
    """Check if Flash Attention C++ library is available."""
    return _get_library() is not None


__all__ = [
    "flash_attention",
    "flash_attention_with_qkv",
    "benchmark_flash_attention",
    "get_timestamp_us",
    "get_version",
    "get_features",
    "is_available",
]
