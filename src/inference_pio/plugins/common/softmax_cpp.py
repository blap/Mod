"""
Softmax - Python Wrapper

Provides efficient softmax computation for logits normalization.
Softmax converts logits to probabilities that sum to 1.

Usage:
    from inference_pio.plugins.common import softmax_cpp

    # Softmax in-place
    softmax_cpp.softmax_inplace(logits, size)

    # Softmax with copy
    probs = softmax_cpp.softmax_copy(logits, size)

    # Batched softmax
    softmax_cpp.softmax_batched(logits, batch, size_per_batch)

    # Log-softmax for loss computation
    softmax_cpp.log_softmax(logits, size)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ softmax_cpp library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libsoftmax_cpp.dll",
        "libsoftmax_cpp.so",
        "softmax_cpp.dll",
        "softmax_cpp.so",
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
    """Setup C++ function signatures for ctypes."""
    # softmax_inplace
    lib.softmax_inplace.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.softmax_inplace.restype = None

    # softmax_copy
    lib.softmax_copy.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.softmax_copy.restype = None

    # softmax_batched
    lib.softmax_batched.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
    lib.softmax_batched.restype = None

    # log_softmax
    lib.log_softmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.log_softmax.restype = None

    # log_softmax_copy
    lib.log_softmax_copy.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.log_softmax_copy.restype = None

    # softmax_with_temperature
    lib.softmax_with_temperature.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.softmax_with_temperature.restype = None

    # log_softmax_batched
    lib.log_softmax_batched.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
    lib.log_softmax_batched.restype = None

    # Version
    lib.get_softmax_cpp_version.argtypes = []
    lib.get_softmax_cpp_version.restype = ctypes.c_char_p

    # get_parallel_threshold
    lib.get_parallel_threshold.argtypes = []
    lib.get_parallel_threshold.restype = ctypes.c_int

    # get_min_exp
    lib.get_min_exp.argtypes = []
    lib.get_min_exp.restype = ctypes.c_float

    # get_max_exp
    lib.get_max_exp.argtypes = []
    lib.get_max_exp.restype = ctypes.c_float


def softmax_inplace(logits: List[float]) -> List[float]:
    """
    Softmax in-place with numerical stability.

    Computes: output[i] = exp(logits[i] - max) / sum(exp(logits - max))

    Args:
        logits: Input/output array (becomes probabilities)

    Returns:
        Probabilities (same list, modified in-place)
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        logits_array = (ctypes.c_float * size)(*logits)
        lib.softmax_inplace(logits_array, size)
        return list(logits_array)
    else:
        return _softmax_python(logits)


def softmax_copy(logits: List[float]) -> List[float]:
    """
    Softmax with copy (preserves input).

    Args:
        logits: Input logits array

    Returns:
        Probabilities (new list)
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        input_array = (ctypes.c_float * size)(*logits)
        output_array = (ctypes.c_float * size)()
        lib.softmax_copy(input_array, output_array, size)
        return list(output_array)
    else:
        return _softmax_python(logits)


def softmax_batched(logits: List[float], batch: int, size_per_batch: int) -> List[float]:
    """
    Softmax along last dimension (batched).

    Args:
        logits: Input/output array [batch, size_per_batch]
        batch: Number of batches
        size_per_batch: Size of each batch

    Returns:
        Probabilities
    """
    lib = _get_library()
    total_size = batch * size_per_batch

    if lib is not None:
        logits_array = (ctypes.c_float * total_size)(*logits)
        lib.softmax_batched(logits_array, batch, size_per_batch)
        return list(logits_array)
    else:
        return _softmax_python(logits)


def log_softmax(logits: List[float]) -> List[float]:
    """
    Log-softmax for loss computation.

    Computes: log(softmax(x)) = x - max - log(sum(exp(x - max)))

    More numerically stable than computing softmax then log separately.

    Args:
        logits: Input/output array (becomes log-probabilities)

    Returns:
        Log-probabilities
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        logits_array = (ctypes.c_float * size)(*logits)
        lib.log_softmax(logits_array, size)
        return list(logits_array)
    else:
        return _log_softmax_python(logits)


def log_softmax_copy(logits: List[float]) -> List[float]:
    """
    Log-softmax with copy (preserves input).

    Args:
        logits: Input logits array

    Returns:
        Log-probabilities (new list)
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        input_array = (ctypes.c_float * size)(*logits)
        output_array = (ctypes.c_float * size)()
        lib.log_softmax_copy(input_array, output_array, size)
        return list(output_array)
    else:
        return _log_softmax_python(logits)


def softmax_with_temperature(logits: List[float], temperature: float = 1.0) -> List[float]:
    """
    Softmax with temperature scaling.

    Computes: softmax(logits / temperature)

    Args:
        logits: Input/output array
        temperature: Temperature value

    Returns:
        Probabilities
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        logits_array = (ctypes.c_float * size)(*logits)
        lib.softmax_with_temperature(logits_array, size, temperature)
        return list(logits_array)
    else:
        return _softmax_with_temperature_python(logits, temperature)


def log_softmax_batched(logits: List[float], batch: int, size_per_batch: int) -> List[float]:
    """
    Batched log-softmax.

    Args:
        logits: Input/output array [batch, size_per_batch]
        batch: Number of batches
        size_per_batch: Size of each batch

    Returns:
        Log-probabilities
    """
    lib = _get_library()
    total_size = batch * size_per_batch

    if lib is not None:
        logits_array = (ctypes.c_float * total_size)(*logits)
        lib.log_softmax_batched(logits_array, batch, size_per_batch)
        return list(logits_array)
    else:
        return _log_softmax_python(logits)


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _softmax_python(logits: List[float]) -> List[float]:
    """Pure Python softmax."""
    import math

    if not logits:
        return []

    # Find max for numerical stability
    max_val = max(logits)

    # Compute exp and sum
    exp_vals = [math.exp(x - max_val) for x in logits]
    sum_exp = sum(exp_vals)

    # Normalize
    if sum_exp > 0:
        inv_sum = 1.0 / sum_exp
        return [x * inv_sum for x in exp_vals]

    return exp_vals


def _log_softmax_python(logits: List[float]) -> List[float]:
    """Pure Python log-softmax."""
    import math

    if not logits:
        return []

    # Find max for numerical stability
    max_val = max(logits)

    # Compute exp and sum
    exp_vals = [math.exp(x - max_val) for x in logits]
    sum_exp = sum(exp_vals)

    # Compute log-softmax
    log_sum_exp = math.log(sum_exp) if sum_exp > 0 else 0.0
    return [math.log(x) - log_sum_exp if x > 0 else -1000.0 for x in exp_vals]


def _softmax_with_temperature_python(logits: List[float], temperature: float) -> List[float]:
    """Pure Python softmax with temperature."""
    import math

    # Clamp temperature
    if temperature < 0.01:
        temperature = 0.01
    elif temperature > 100.0:
        temperature = 100.0

    inv_temp = 1.0 / temperature

    # Apply temperature
    scaled = [x * inv_temp for x in logits]

    # Find max for numerical stability
    max_val = max(scaled)

    # Compute exp and sum
    exp_vals = [math.exp(x - max_val) for x in scaled]
    sum_exp = sum(exp_vals)

    # Normalize
    if sum_exp > 0:
        inv_sum = 1.0 / sum_exp
        return [x * inv_sum for x in exp_vals]

    return exp_vals


def get_version() -> str:
    """Get softmax_cpp library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_softmax_cpp_version()
    return version.decode("utf-8") if version else "Unknown"


def get_parallel_threshold() -> int:
    """Get parallel threshold."""
    lib = _get_library()
    if lib is not None:
        return lib.get_parallel_threshold()
    return 4096


def get_min_exp() -> float:
    """Get minimum exp input value."""
    lib = _get_library()
    if lib is not None:
        return lib.get_min_exp()
    return -50.0


def get_max_exp() -> float:
    """Get maximum exp input value."""
    lib = _get_library()
    if lib is not None:
        return lib.get_max_exp()
    return 50.0


__all__ = [
    "softmax_inplace",
    "softmax_copy",
    "softmax_batched",
    "log_softmax",
    "log_softmax_copy",
    "softmax_with_temperature",
    "log_softmax_batched",
    "get_version",
    "get_parallel_threshold",
    "get_min_exp",
    "get_max_exp",
]
