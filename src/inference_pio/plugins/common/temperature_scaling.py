"""
Temperature Scaling - Python Wrapper

Provides temperature scaling for logits during sampling.
Temperature controls the randomness of predictions:
- temperature < 1.0: More confident/deterministic
- temperature = 1.0: Original distribution (no change)
- temperature > 1.0: More random/diverse

Usage:
    from inference_pio.plugins.common import temperature_scaling

    # Apply temperature in-place
    temperature_scaling.apply_temperature(logits, size, temperature)

    # Apply temperature with copy
    scaled_logits = temperature_scaling.apply_temperature_copy(logits, size, temperature)

    # Fused temperature + softmax
    temperature_scaling.apply_temperature_softmax(logits, size, temperature)
"""

import ctypes
from pathlib import Path
from typing import List, Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    """Load the C++ temperature_scaling library."""
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libtemperature_scaling.dll",
        "libtemperature_scaling.so",
        "temperature_scaling.dll",
        "temperature_scaling.so",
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
    # apply_temperature
    lib.apply_temperature.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float]
    lib.apply_temperature.restype = None

    # apply_temperature_copy
    lib.apply_temperature_copy.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.apply_temperature_copy.restype = None

    # apply_temperature_softmax
    lib.apply_temperature_softmax.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.apply_temperature_softmax.restype = None

    # apply_temperature_batched
    lib.apply_temperature_batched.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.apply_temperature_batched.restype = None

    # get_clamped_temperature
    lib.get_clamped_temperature.argtypes = [ctypes.c_float]
    lib.get_clamped_temperature.restype = ctypes.c_float

    # Version
    lib.get_temperature_scaling_version.argtypes = []
    lib.get_temperature_scaling_version.restype = ctypes.c_char_p

    # get_parallel_threshold
    lib.get_parallel_threshold.argtypes = []
    lib.get_parallel_threshold.restype = ctypes.c_int

    # get_min_temperature
    lib.get_min_temperature.argtypes = []
    lib.get_min_temperature.restype = ctypes.c_float

    # get_max_temperature
    lib.get_max_temperature.argtypes = []
    lib.get_max_temperature.restype = ctypes.c_float


def apply_temperature(logits: List[float], temperature: float = 1.0) -> List[float]:
    """
    Apply temperature scaling to logits in-place.

    Computes: logits[i] = logits[i] / temperature

    Args:
        logits: Input/output logits array
        temperature: Temperature value (clamped to [0.01, 100.0])

    Returns:
        Scaled logits (same list, modified in-place)
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        logits_array = (ctypes.c_float * size)(*logits)
        lib.apply_temperature(logits_array, size, temperature)
        return list(logits_array)
    else:
        return _apply_temperature_python(logits, temperature)


def apply_temperature_copy(logits: List[float], temperature: float = 1.0) -> List[float]:
    """
    Apply temperature scaling and return scaled copy.

    Computes: output[i] = input[i] / temperature

    Args:
        logits: Input logits array
        temperature: Temperature value

    Returns:
        Scaled logits (new list)
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        input_array = (ctypes.c_float * size)(*logits)
        output_array = (ctypes.c_float * size)()
        lib.apply_temperature_copy(input_array, output_array, size, temperature)
        return list(output_array)
    else:
        return _apply_temperature_python(logits, temperature)


def apply_temperature_softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    """
    Fused temperature + softmax operation.

    Applies temperature scaling followed by softmax in a single pass.

    Args:
        logits: Input/output logits array (becomes probabilities)
        temperature: Temperature value

    Returns:
        Probabilities (sum to 1.0)
    """
    lib = _get_library()
    size = len(logits)

    if lib is not None:
        logits_array = (ctypes.c_float * size)(*logits)
        lib.apply_temperature_softmax(logits_array, size, temperature)
        return list(logits_array)
    else:
        return _apply_temperature_softmax_python(logits, temperature)


def apply_temperature_batched(
    logits: List[float], batch: int, size_per_batch: int, temperature: float = 1.0
) -> List[float]:
    """
    Apply temperature scaling to batched logits.

    Args:
        logits: Input/output logits array [batch, size_per_batch]
        batch: Number of batches
        size_per_batch: Size of each batch
        temperature: Temperature value

    Returns:
        Scaled logits
    """
    lib = _get_library()
    total_size = batch * size_per_batch

    if lib is not None:
        logits_array = (ctypes.c_float * total_size)(*logits)
        lib.apply_temperature_batched(logits_array, batch, size_per_batch, temperature)
        return list(logits_array)
    else:
        return _apply_temperature_python(logits, temperature)


def get_clamped_temperature(temperature: float) -> float:
    """
    Get the effective temperature after clamping.

    Args:
        temperature: Input temperature

    Returns:
        Clamped temperature value
    """
    lib = _get_library()
    if lib is not None:
        return lib.get_clamped_temperature(temperature)
    return max(0.01, min(100.0, temperature))


# ============================================================================
# Python Fallback Implementations
# ============================================================================


def _apply_temperature_python(logits: List[float], temperature: float) -> List[float]:
    """Pure Python temperature scaling."""
    # Clamp temperature
    if temperature < 0.01:
        temperature = 0.01
    elif temperature > 100.0:
        temperature = 100.0

    if temperature == 1.0:
        return list(logits)

    inv_temp = 1.0 / temperature
    return [x * inv_temp for x in logits]


def _apply_temperature_softmax_python(logits: List[float], temperature: float) -> List[float]:
    """Pure Python fused temperature + softmax."""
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
    """Get temperature_scaling library version."""
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_temperature_scaling_version()
    return version.decode("utf-8") if version else "Unknown"


def get_parallel_threshold() -> int:
    """Get parallel threshold."""
    lib = _get_library()
    if lib is not None:
        return lib.get_parallel_threshold()
    return 4096


def get_min_temperature() -> float:
    """Get minimum allowed temperature."""
    lib = _get_library()
    if lib is not None:
        return lib.get_min_temperature()
    return 0.01


def get_max_temperature() -> float:
    """Get maximum allowed temperature."""
    lib = _get_library()
    if lib is not None:
        return lib.get_max_temperature()
    return 100.0


__all__ = [
    "apply_temperature",
    "apply_temperature_copy",
    "apply_temperature_softmax",
    "apply_temperature_batched",
    "get_clamped_temperature",
    "get_version",
    "get_parallel_threshold",
    "get_min_temperature",
    "get_max_temperature",
]
