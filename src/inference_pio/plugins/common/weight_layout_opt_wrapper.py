"""
Weight Layout Optimization Wrapper - Python Interface

Wrapper Python para weight_layout_opt.dll
Funcionalidades:
- Weight transposition for contiguous access
- Blocked transpose for cache efficiency
- Optimized matrix multiplication

Usage:
    from inference_pio.plugins.common.weight_layout_opt_wrapper import (
        transpose_weights,
        matmul_transposed,
        verify_transposition
    )

    # Transpose weights once (offline or at load time)
    transposed = transpose_weights(weights, output_dim, input_dim)

    # Use transposed weights for faster inference
    output = matmul_transposed(input, transposed, output_dim, input_dim)
"""

import ctypes
from pathlib import Path

# Get the directory of this file
_lib_dir = Path(__file__).parent

# Load weight_layout_opt.dll
_weight_layout = None


def _load_library():
    """Load weight_layout_opt.dll if it exists."""
    global _weight_layout
    lib_path = _lib_dir / "weight_layout_opt.dll"
    if lib_path.exists():
        try:
            _weight_layout = ctypes.CDLL(str(lib_path))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load weight_layout_opt.dll: {e}")
            return False
    return False


# Try to load on import
_load_library()


def transpose_weights(weights, output_dim, input_dim):
    """
    Transpose weights from [output, input] to [input, output].

    Original layout: weights[output_dim][input_dim]
    Transposed layout: weights[input_dim][output_dim]

    Args:
        weights: Input weights [output_dim, input_dim] as flat list
        output_dim: Output dimension
        input_dim: Input dimension

    Returns:
        Transposed weights [input_dim, output_dim] as flat list
    """
    if not _weight_layout or not weights:
        return None

    # Convert to ctypes array
    arr = (ctypes.c_float * len(weights))(*weights)
    output_size = input_dim * output_dim
    output = (ctypes.c_float * output_size)()

    _weight_layout.transpose_weights.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]

    _weight_layout.transpose_weights(arr, output_dim, input_dim, output)

    return list(output)


def transpose_weights_inplace(weights, dim):
    """
    Transpose weights in-place (for square matrices).

    Args:
        weights: Input/output weights [dim, dim] as flat list
        dim: Matrix dimension

    Returns:
        Transposed weights (modified in place)
    """
    if not _weight_layout or not weights:
        return None

    # Convert to ctypes array
    arr = (ctypes.c_float * len(weights))(*weights)

    _weight_layout.transpose_weights_inplace.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]

    _weight_layout.transpose_weights_inplace(arr, dim)

    return list(arr)


def transpose_weights_blocked(weights, output_dim, input_dim, block_size=32):
    """
    Transpose weights with blocking for better cache utilization.

    Args:
        weights: Input weights [output_dim, input_dim] as flat list
        output_dim: Output dimension
        input_dim: Input dimension
        block_size: Block size for tiling (default: 32)

    Returns:
        Transposed weights [input_dim, output_dim] as flat list
    """
    if not _weight_layout or not weights:
        return None

    # Convert to ctypes array
    arr = (ctypes.c_float * len(weights))(*weights)
    output_size = input_dim * output_dim
    output = (ctypes.c_float * output_size)()

    _weight_layout.transpose_weights_blocked.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]

    _weight_layout.transpose_weights_blocked(arr, output_dim, input_dim, output, block_size)

    return list(output)


def matmul_transposed(input_vec, weights, output_dim, input_dim):
    """
    Matrix multiplication with transposed weights.

    output = input × weights^T

    Args:
        input_vec: Input vector [input_dim]
        weights: Transposed weights [input_dim, output_dim]
        output_dim: Output dimension
        input_dim: Input dimension

    Returns:
        Output vector [output_dim]
    """
    if not _weight_layout or not input_vec or not weights:
        return None

    # Convert to ctypes arrays
    input_arr = (ctypes.c_float * len(input_vec))(*input_vec)
    weights_arr = (ctypes.c_float * len(weights))(*weights)
    output = (ctypes.c_float * output_dim)()

    _weight_layout.matmul_transposed.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]

    _weight_layout.matmul_transposed(input_arr, weights_arr, output_dim, input_dim, output)

    return list(output)


def matmul_transposed_batch(inputs, weights, batch, output_dim, input_dim):
    """
    Batch matrix multiplication with transposed weights.

    Args:
        inputs: Input vectors [batch, input_dim] as flat list
        weights: Transposed weights [input_dim, output_dim]
        batch: Batch size
        output_dim: Output dimension
        input_dim: Input dimension

    Returns:
        Output vectors [batch, output_dim] as flat list
    """
    if not _weight_layout or not inputs or not weights:
        return None

    # Convert to ctypes arrays
    inputs_arr = (ctypes.c_float * len(inputs))(*inputs)
    weights_arr = (ctypes.c_float * len(weights))(*weights)
    output_size = batch * output_dim
    output = (ctypes.c_float * output_size)()

    _weight_layout.matmul_transposed_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]

    _weight_layout.matmul_transposed_batch(
        inputs_arr, weights_arr, batch, output_dim, input_dim, output
    )

    return list(output)


def verify_transposition(original, transposed, output_dim, input_dim):
    """
    Verify transposition is correct.

    Args:
        original: Original weights
        transposed: Transposed weights
        output_dim: Output dimension
        input_dim: Input dimension

    Returns:
        1 if correct, 0 otherwise
    """
    if not _weight_layout or not original or not transposed:
        return 0

    # Convert to ctypes arrays
    orig_arr = (ctypes.c_float * len(original))(*original)
    trans_arr = (ctypes.c_float * len(transposed))(*transposed)

    _weight_layout.verify_transposition.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
    ]
    _weight_layout.verify_transposition.restype = ctypes.c_int

    return _weight_layout.verify_transposition(orig_arr, trans_arr, output_dim, input_dim)


def get_transposed_weight_size(output_dim, input_dim):
    """
    Get memory size for transposed weights.

    Args:
        output_dim: Output dimension
        input_dim: Input dimension

    Returns:
        Size in bytes
    """
    if not _weight_layout:
        return output_dim * input_dim * 4  # sizeof(float) = 4

    _weight_layout.get_transposed_weight_size.argtypes = [ctypes.c_int, ctypes.c_int]
    _weight_layout.get_transposed_weight_size.restype = ctypes.c_size_t

    return _weight_layout.get_transposed_weight_size(output_dim, input_dim)


def version():
    """Get version string."""
    if _weight_layout:
        _weight_layout.weight_layout_version.restype = ctypes.c_char_p
        return _weight_layout.weight_layout_version().decode("utf-8")
    return "N/A"


# Export all functions
__all__ = [
    "transpose_weights",
    "transpose_weights_inplace",
    "transpose_weights_blocked",
    "matmul_transposed",
    "matmul_transposed_batch",
    "verify_transposition",
    "get_transposed_weight_size",
    "version",
]
