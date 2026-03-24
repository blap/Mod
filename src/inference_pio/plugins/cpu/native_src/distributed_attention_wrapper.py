"""
Distributed Attention Wrapper - Python Interface

Wrapper Python para Distributed Flash Attention com Multi-threading Distribuído.

Implementa otimizações avançadas para CPUs multi-core:
1. Thread Pool com Work Stealing - Balanceamento dinâmico de carga
2. Cache-Aware Data Partitioning - Particionamento por cache line (64 bytes)
3. Lock-Free Synchronization - Atomic operations e barrier-free
4. NUMA-Aware Allocation - Allocatesção de memory no nó NUMA correto
5. AVX2/AVX-512 Vectorization - Instruções vetoriais para máxima performance

Configuresção Vision Encoder (Qwen3-VL-2B):
- 24 transformer blocks
- 16 attention heads
- N = 576 patches (24x24 grid para 384x384)
- D = 1024 dimensões
- head_dim = 64

Performance Esperada:
- 1 thread: baseline (~2.7s/block)
- 4 threads: ~0.7s/block (4x speedup)
- 8 threads: ~0.4s/block (7x speedup)
- 16 threads: ~0.25s/block (11x speedup)

Usage:
    from inference_pio.plugins.cpu.native_src import distributed_attention_wrapper as dist_attn

    # Configuresção Vision Encoder
    B, N, D = 1, 576, 1024  # Batch, patches, hidden_dim
    num_heads = 16
    head_dim = D // num_heads  # 64
    scale = 1.0 / (head_dim ** 0.5)

    # Createsr tensors de example
    Q = [1.0] * (B * N * D)
    K = [1.0] * (B * N * D)
    V = [1.0] * (B * N * D)

    # Executesr Distributed Attention com 8 threads
    output = dist_attn.distributed_flash_attention(
        Q, K, V, B, N, D, num_heads, num_threads=8
    )

    # Usar seleção automática de estratégia
    output = dist_attn.distributed_flash_attention_auto(
        Q, K, V, B, N, D, num_heads, num_threads=8
    )

    # Obter número ótimo de threads
    optimal_threads = dist_attn.get_optimal_num_threads(num_heads)
"""

import ctypes
from pathlib import Path
from typing import List, Optional, Tuple

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ distributed attention library."""
    global _lib
    if _lib is not None:
        return _lib

    # Try both naming conventions (Windows vs Linux)
    lib_names = [
        "distributed_attention.dll",
        "libdistributed_attention.dll",
        "distributed_attention.so",
        "libdistributed_attention.so",
    ]

    # Search paths
    search_paths = [
        Path(__file__).parent,  # cpu/native_src/
        Path(__file__).parent.parent / "common",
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

    # distributed_flash_attention (Work Stealing)
    lib.distributed_flash_attention.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # head_dim
        ctypes.c_float,  # scale
        ctypes.c_int,  # num_threads
    ]
    lib.distributed_flash_attention.restype = None

    # distributed_flash_attention_cache_aware
    lib.distributed_flash_attention_cache_aware.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # head_dim
        ctypes.c_float,  # scale
        ctypes.c_int,  # num_threads
    ]
    lib.distributed_flash_attention_cache_aware.restype = None

    # distributed_flash_attention_auto
    lib.distributed_flash_attention_auto.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # head_dim
        ctypes.c_float,  # scale
        ctypes.c_int,  # num_threads
    ]
    lib.distributed_flash_attention_auto.restype = None

    # get_timestamp_us
    lib.get_timestamp_us.argtypes = []
    lib.get_timestamp_us.restype = ctypes.c_double

    # get_distributed_attention_version
    lib.get_distributed_attention_version.argtypes = []
    lib.get_distributed_attention_version.restype = ctypes.c_char_p

    # get_distributed_attention_features
    lib.get_distributed_attention_features.argtypes = []
    lib.get_distributed_attention_features.restype = ctypes.c_char_p

    # get_distributed_attention_max_threads
    lib.get_distributed_attention_max_threads.argtypes = []
    lib.get_distributed_attention_max_threads.restype = ctypes.c_int

    # get_optimal_num_threads
    lib.get_optimal_num_threads.argtypes = [ctypes.c_int]
    lib.get_optimal_num_threads.restype = ctypes.c_int

    # benchmark_distributed_attention
    lib.benchmark_distributed_attention.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # Q
        ctypes.POINTER(ctypes.c_float),  # K
        ctypes.POINTER(ctypes.c_float),  # V
        ctypes.POINTER(ctypes.c_float),  # O
        ctypes.c_int,  # B
        ctypes.c_int,  # N
        ctypes.c_int,  # D
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # head_dim
        ctypes.c_float,  # scale
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # num_runs
    ]
    lib.benchmark_distributed_attention.restype = ctypes.c_double


def distributed_flash_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    scale: Optional[float] = None,
    num_threads: int = 4,
) -> List[float]:
    """
    Distributed Flash Attention com Work Stealing.

    Implementa thread pool com work stealing para balanceamento
    dinâmico de carga entre threads.

    Features:
    - Work Stealing Queue para load balancing
    - Thread-local buffers para evitar allocatesção repetida
    - Lock-free task stealing

    Args:
        Q: Query tensor [B, N, D] (flattened)
        K: Key tensor [B, N, D] (flattened)
        V: Value tensor [B, N, D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads
        scale: Attention scale (default: 1/sqrt(head_dim))
        num_threads: Number of threads to use

    Returns:
        Output tensor [B, N, D] (flattened)

    Expected speedup: 4-8x vs single thread (depending on core count)
    """
    lib = _get_library()
    head_dim = D // num_heads
    if scale is None:
        scale = 1.0 / (head_dim**0.5)

    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * output_size)(*output)

        lib.distributed_flash_attention(
            Q_array, K_array, V_array, O_array, B, N, D, num_heads, head_dim, scale, num_threads
        )

        return list(O_array)
    else:
        raise RuntimeError("Distributed Attention C++ library not found")


def distributed_flash_attention_cache_aware(
    Q: List[float],
    K: List[float],
    V: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    scale: Optional[float] = None,
    num_threads: int = 4,
) -> List[float]:
    """
    Distributed Flash Attention com Cache-Aware Partitioning.

    Particiona dados por cache line (64 bytes) para:
    - Evitar false sharing entre threads
    - Melhorar localidade de cache
    - Reduzir cache misses

    Args:
        Q: Query tensor [B, N, D] (flattened)
        K: Key tensor [B, N, D] (flattened)
        V: Value tensor [B, N, D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads
        scale: Attention scale (default: 1/sqrt(head_dim))
        num_threads: Number of threads to use

    Returns:
        Output tensor [B, N, D] (flattened)

    Best for: 2-4 threads com dados que cabem em cache L2/L3
    """
    lib = _get_library()
    head_dim = D // num_heads
    if scale is None:
        scale = 1.0 / (head_dim**0.5)

    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * output_size)(*output)

        lib.distributed_flash_attention_cache_aware(
            Q_array, K_array, V_array, O_array, B, N, D, num_heads, head_dim, scale, num_threads
        )

        return list(O_array)
    else:
        raise RuntimeError("Distributed Attention C++ library not found")


def distributed_flash_attention_auto(
    Q: List[float],
    K: List[float],
    V: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    scale: Optional[float] = None,
    num_threads: int = 4,
) -> List[float]:
    """
    Distributed Flash Attention - Dispatcher Automático.

    Seleciona automaticamente a melhor implementation baseada
    no número de threads:
    - 1-2 threads: Cache-Aware (menor overhead)
    - 3-8 threads: Work Stealing (balanceamento ideal)
    - 9+ threads: Lock-Free (menor contenção)

    Args:
        Q: Query tensor [B, N, D] (flattened)
        K: Key tensor [B, N, D] (flattened)
        V: Value tensor [B, N, D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads
        scale: Attention scale (default: 1/sqrt(head_dim))
        num_threads: Number of threads to use

    Returns:
        Output tensor [B, N, D] (flattened)

    Recommended: Use this function for automatic strategy selection
    """
    lib = _get_library()
    head_dim = D // num_heads
    if scale is None:
        scale = 1.0 / (head_dim**0.5)

    output_size = B * N * D
    output = [0.0] * output_size

    if lib is not None:
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * output_size)(*output)

        lib.distributed_flash_attention_auto(
            Q_array, K_array, V_array, O_array, B, N, D, num_heads, head_dim, scale, num_threads
        )

        return list(O_array)
    else:
        raise RuntimeError("Distributed Attention C++ library not found")


def distributed_flash_attention_with_qkv(
    hidden_states: List[float],
    qkv_weight: List[float],
    qkv_bias: List[float],
    out_weight: List[float],
    out_bias: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    num_threads: int = 4,
) -> List[float]:
    """
    Distributed Flash Attention com QKV projection integrado.

    Combina QKV projection + Distributed Flash Attention em uma única function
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
        num_threads: Number of threads to use

    Returns:
        Output tensor [B, N, D] (flattened)
    """
    # Primeiro fazer QKV projection
    head_dim = D // num_heads
    scale = 1.0 / (head_dim**0.5)

    # Allocatesr Q, K, V
    Q = [0.0] * (B * N * D)
    K = [0.0] * (B * N * D)
    V = [0.0] * (B * N * D)

    # QKV projection (Python fallback - pode ser otimizado com C++)
    for b in range(B):
        for n in range(N):
            in_offset = (b * N + n) * D
            for d in range(D):
                q_val = qkv_bias[d] if qkv_bias else 0.0
                k_val = qkv_bias[D + d] if qkv_bias else 0.0
                v_val = qkv_bias[2 * D + d] if qkv_bias else 0.0

                for d2 in range(D):
                    h = hidden_states[in_offset + d2]
                    q_val += h * qkv_weight[d * D + d2]
                    k_val += h * qkv_weight[(D + d) * D + d2]
                    v_val += h * qkv_weight[(2 * D + d) * D + d2]

                Q[in_offset + d] = q_val
                K[in_offset + d] = k_val
                V[in_offset + d] = v_val

    # Distributed Flash Attention
    O = distributed_flash_attention_auto(Q, K, V, B, N, D, num_heads, scale, num_threads)

    # Output projection
    output = [0.0] * (B * N * D)
    for b in range(B):
        for n in range(N):
            out_offset = (b * N + n) * D
            for d in range(D):
                result = out_bias[d] if out_bias else 0.0
                for d2 in range(D):
                    result += O[out_offset + d2] * out_weight[d * D + d2]
                output[out_offset + d] = result

    return output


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


def benchmark_distributed_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    B: int,
    N: int,
    D: int,
    num_heads: int = 16,
    num_threads: int = 4,
    num_runs: int = 10,
) -> Tuple[float, List[float]]:
    """
    Benchmark Distributed Flash Attention.

    Args:
        Q: Query tensor [B, N, D] (flattened)
        K: Key tensor [B, N, D] (flattened)
        V: Value tensor [B, N, D] (flattened)
        B: Batch size
        N: Number of patches/sequence length
        D: Hidden dimension
        num_heads: Number of attention heads
        num_threads: Number of threads to use
        num_runs: Number of benchmark runs

    Returns:
        Tuple of (average_time_ms, output)
    """
    lib = _get_library()
    if lib is None:
        raise RuntimeError("Distributed Attention C++ library not found")

    head_dim = D // num_heads
    scale = 1.0 / (head_dim**0.5)
    output_size = B * N * D

    Q_array = (ctypes.c_float * len(Q))(*Q)
    K_array = (ctypes.c_float * len(K))(*K)
    V_array = (ctypes.c_float * len(V))(*V)
    O_array = (ctypes.c_float * output_size)()

    # Benchmark
    avg_time_us = lib.benchmark_distributed_attention(
        Q_array,
        K_array,
        V_array,
        O_array,
        B,
        N,
        D,
        num_heads,
        head_dim,
        scale,
        num_threads,
        num_runs,
    )

    avg_time_ms = avg_time_us / 1000.0
    return avg_time_ms, list(O_array)


def get_version() -> str:
    """Get distributed attention library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (library not found)"
    version = lib.get_distributed_attention_version()
    return version.decode("utf-8") if version else "Unknown"


def get_features() -> str:
    """Get distributed attention library features."""
    lib = _get_library()
    if lib is None:
        return "N/A (library not found)"
    features = lib.get_distributed_attention_features()
    return features.decode("utf-8") if features else "Unknown"


def get_max_threads() -> int:
    """Get maximum supported threads."""
    lib = _get_library()
    if lib is None:
        return 64  # Default MAX_THREADS
    return lib.get_distributed_attention_max_threads()


def get_optimal_num_threads(num_heads: int = 16) -> int:
    """
    Get optimal number of threads for given number of heads.

    Heurística: 1 thread per 2 heads, limitado por MAX_THREADS.

    Args:
        num_heads: Number of attention heads

    Returns:
        Optimal number of threads
    """
    lib = _get_library()
    if lib is None:
        return min(num_heads, 8)  # Default heuristic
    return lib.get_optimal_num_threads(num_heads)


def is_available() -> bool:
    """Check if Distributed Attention C++ library is available."""
    return _get_library() is not None


__all__ = [
    "distributed_flash_attention",
    "distributed_flash_attention_cache_aware",
    "distributed_flash_attention_auto",
    "distributed_flash_attention_with_qkv",
    "benchmark_distributed_attention",
    "get_timestamp_us",
    "get_version",
    "get_features",
    "get_max_threads",
    "get_optimal_num_threads",
    "is_available",
]
