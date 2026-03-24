"""
Pipeline Parallel Layers Wrapper - Python Interface

Wrapper Python para pipeline_parallel_layers.dll
Funcionalidades:
- Token-level GPU/CPU parallelism
- Overlapped execution
- Recommended layer split

Usage:
    from inference_pio.plugins.common.pipeline_parallel_wrapper import (
        pipeline_parallel_forward,
        get_recommended_layer_split
    )

    # Get recommended split
    gpu_layers, cpu_layers = get_recommended_layer_split(28)

    # Process with pipeline parallelism
    pipeline_parallel_forward(hidden, gpu_weights, cpu_weights, ...)
"""

import ctypes
from pathlib import Path

# Get the directory of this file
_lib_dir = Path(__file__).parent

# Load pipeline_parallel_layers.dll
_pipeline_parallel = None


def _load_library():
    """Load pipeline_parallel_layers.dll if it exists."""
    global _pipeline_parallel
    lib_path = _lib_dir / "pipeline_parallel_layers.dll"
    if lib_path.exists():
        try:
            _pipeline_parallel = ctypes.CDLL(str(lib_path))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load pipeline_parallel_layers.dll: {e}")
            return False
    return False


# Try to load on import
_load_library()


def pipeline_parallel_forward(
    hidden,
    weights_gpu,
    weights_cpu,
    num_gpu_layers,
    num_cpu_layers,
    hidden_dim,
    batch_size,
    seq_len,
):
    """
    Process layers with token-level parallelism.

    Token N on GPU, Token N+1 on CPU (parallel!)

    Args:
        hidden: Hidden states [batch*seq_len, hidden_dim] as flat list
        weights_gpu: GPU layer weights [num_gpu_layers, hidden_dim, hidden_dim]
        weights_cpu: CPU layer weights [num_cpu_layers, hidden_dim, hidden_dim]
        num_gpu_layers: Number of GPU layers
        num_cpu_layers: Number of CPU layers
        hidden_dim: Hidden dimension
        batch_size: Batch size
        seq_len: Sequence length

    Returns:
        Processed hidden states (modified in place)
    """
    if not _pipeline_parallel or not hidden:
        return hidden

    # Convert to ctypes arrays
    hidden_arr = (ctypes.c_float * len(hidden))(*hidden)
    gpu_arr = (ctypes.c_float * len(weights_gpu))(*weights_gpu) if weights_gpu else None
    cpu_arr = (ctypes.c_float * len(weights_cpu))(*weights_cpu) if weights_cpu else None

    _pipeline_parallel.pipeline_parallel_forward.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]

    _pipeline_parallel.pipeline_parallel_forward(
        hidden_arr,
        gpu_arr,
        cpu_arr,
        num_gpu_layers,
        num_cpu_layers,
        hidden_dim,
        batch_size,
        seq_len,
    )

    return list(hidden_arr)


def pipeline_parallel_overlapped(
    hidden, num_tokens, hidden_dim, gpu_layers, cpu_layers, num_gpu, num_cpu
):
    """
    Process with pipeline parallelism (overlapped execution).

    Args:
        hidden: Hidden states
        num_tokens: Number of tokens
        hidden_dim: Hidden dimension
        gpu_layers: GPU layer weights
        cpu_layers: CPU layer weights
        num_gpu: Number of GPU layers
        num_cpu: Number of CPU layers

    Returns:
        Processed hidden states
    """
    if not _pipeline_parallel or not hidden:
        return hidden

    # Convert to ctypes arrays
    hidden_arr = (ctypes.c_float * len(hidden))(*hidden)
    gpu_arr = (ctypes.c_float * len(gpu_layers))(*gpu_layers) if gpu_layers else None
    cpu_arr = (ctypes.c_float * len(cpu_layers))(*cpu_layers) if cpu_layers else None

    _pipeline_parallel.pipeline_parallel_overlapped.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
    ]

    _pipeline_parallel.pipeline_parallel_overlapped(
        hidden_arr, num_tokens, hidden_dim, gpu_arr, cpu_arr, num_gpu, num_cpu
    )

    return list(hidden_arr)


def get_recommended_layer_split(total_layers):
    """
    Get recommended layer split based on hardware.

    Args:
        total_layers: Total number of layers

    Returns:
        Tuple (gpu_layers, cpu_layers)
    """
    if not _pipeline_parallel:
        return total_layers // 2, total_layers - total_layers // 2

    gpu_layers = ctypes.c_int()
    cpu_layers = ctypes.c_int()

    _pipeline_parallel.get_recommended_layer_split.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]

    _pipeline_parallel.get_recommended_layer_split(
        total_layers, ctypes.byref(gpu_layers), ctypes.byref(cpu_layers)
    )

    return gpu_layers.value, cpu_layers.value


def version():
    """Get version string."""
    if _pipeline_parallel:
        _pipeline_parallel.pipeline_parallel_version.restype = ctypes.c_char_p
        return _pipeline_parallel.pipeline_parallel_version().decode("utf-8")
    return "N/A"


# Export all functions
__all__ = [
    "pipeline_parallel_forward",
    "pipeline_parallel_overlapped",
    "get_recommended_layer_split",
    "version",
]
