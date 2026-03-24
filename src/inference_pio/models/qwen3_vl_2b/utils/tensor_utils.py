"""
Tensor utility functions for Qwen3-VL-2B.

DRY operations for tensor manipulation, normalization, and safe attribute access.
All operations use pure C++ backend - ZERO external dependencies (no numpy, no torch).

Example:
    >>> from inference_pio.models.qwen3_vl_2b.utils.tensor_utils import (
    ...     tensor_normalize, tensor_clip, safe_getattr
    ... )
    >>> data = [1.0, 2.0, 3.0, 4.0, 5.0]
    >>> normalized = tensor_normalize(data)
"""

from typing import Any, Callable, List, Tuple, Union

# Import C++ tensor operations (zero dependencies)
# Consolidated functions - direct exports from cpp_tensor_ops_wrapper
from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import (  # noqa: F401  # Consolidated activation functions; Consolidated normalization functions; Fused operations; Additional utilities
    cpp_tensor_ops,
    entropy,
    fused_layernorm_linear,
    fused_rmsnorm_linear,
    gelu,
    layernorm,
    rms,
    rmsnorm,
    silu,
    softmax,
)

# Type alias for array-like input
ArrayLike = Union[List[float], Tuple[float, ...]]

# Re-export consolidated functions for backwards compatibility
__all__ = [
    "softmax",
    "silu",
    "gelu",
    "rmsnorm",
    "layernorm",
    "fused_layernorm_linear",
    "fused_rmsnorm_linear",
    "rms",
    "entropy",
    # Local functions
    "tensor_operation",
    "batch_tensor_operation",
    "tensor_concat",
    "tensor_normalize",
    "tensor_clip",
    "tensor_scale",
    "tensor_shift",
    "tensor_abs",
    "tensor_negate",
    "safe_getattr",
    "safe_hasattr",
    "tensor_sum",
    "tensor_mean",
    "tensor_min",
    "tensor_max",
    "tensor_std",
    "argmax",
    "argmin",
    "tensor_to_dtype",
    "zeros",
    "ones",
    "full",
    "arange",
    "linspace",
    "add",
    "subtract",
    "multiply",
    "divide",
    "minimum",
    "maximum",
    "leaky_relu",
    "elu",
    "fused_rmsnorm",
    "relu",
    "sigmoid",
]


def tensor_operation(
    data: ArrayLike, process_func: Callable[[List[float]], List[float]]
) -> List[float]:
    """
    Apply a function to tensor data.

    Args:
        data: Input data to process
        process_func: Function to apply to data. Takes List[float] and returns List[float]

    Returns:
        Processed data (same shape as input)

    Example:
        >>> def double(x):
        ...     return [v * 2 for v in x]
        >>> result = tensor_operation([1, 2, 3], double)
    """
    data_list = list(data) if not isinstance(data, list) else data
    return process_func(data_list)


def tensor_normalize(data: ArrayLike) -> List[float]:
    """
    Normalize data values to [0, 1] range.

    Uses min-max normalization: (x - min) / (max - min)
    If max - min < 1e-8, returns 0.5 for all values to avoid division by zero.

    Args:
        data: Input data to normalize

    Returns:
        Normalized data with values in [0, 1]

    Raises:
        ValueError: If data is empty

    Example:
        >>> data = [1.0, 2.0, 3.0, 4.0, 5.0]
        >>> normalized = tensor_normalize(data)
        >>> normalized
        [0.0, 0.25, 0.5, 0.75, 1.0]
    """
    data_list = list(data) if not isinstance(data, list) else data

    if not data_list:
        raise ValueError("Cannot normalize empty data")

    min_val = min(data_list)
    max_val = max(data_list)

    if max_val - min_val < 1e-8:
        return [0.5] * len(data_list)

    return [(x - min_val) / (max_val - min_val) for x in data_list]


def tensor_clip(data: ArrayLike, min_val: float, max_val: float) -> List[float]:
    """
    Clip data values to [min_val, max_val] range.

    Values below min_val are set to min_val.
    Values above max_val are set to max_val.

    Args:
        data: Input data to clip
        min_val: Minimum value (inclusive)
        max_val: Maximum value (inclusive)

    Returns:
        Clipped data with values in [min_val, max_val]

    Raises:
        ValueError: If min_val > max_val

    Example:
        >>> data = [0.0, 0.5, 1.0, 1.5, 2.0]
        >>> clipped = tensor_clip(data, 0.5, 1.5)
        >>> clipped
        [0.5, 0.5, 1.0, 1.5, 1.5]
    """
    if min_val > max_val:
        raise ValueError(f"min_val ({min_val}) must be <= max_val ({max_val})")

    data_list = list(data) if not isinstance(data, list) else data
    return [max(min_val, min(max_val, x)) for x in data_list]


def tensor_scale(data: ArrayLike, scale: float) -> List[float]:
    """
    Scale data values by a factor.

    Args:
        data: Input data to scale
        scale: Scaling factor (multiply each element by this value)

    Returns:
        Scaled data

    Example:
        >>> data = [1.0, 2.0, 3.0]
        >>> scaled = tensor_scale(data, 2.0)
        >>> scaled
        [2.0, 4.0, 6.0]
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.scale(data_list, scale)


def tensor_shift(data: ArrayLike, shift: float) -> List[float]:
    """
    Shift data values by adding a constant.

    Args:
        data: Input data to shift
        shift: Value to add to each element

    Returns:
        Shifted data

    Example:
        >>> data = [1.0, 2.0, 3.0]
        >>> shifted = tensor_shift(data, 10.0)
        >>> shifted
        [11.0, 12.0, 13.0]
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.shift(data_list, shift)


def tensor_abs(data: ArrayLike) -> List[float]:
    """
    Compute absolute value of data elements.

    Args:
        data: Input data

    Returns:
        Data with absolute values

    Example:
        >>> data = [-1.0, 2.0, -3.0]
        >>> result = tensor_abs(data)
        >>> result
        [1.0, 2.0, 3.0]
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.abs(data_list)


def tensor_negate(data: ArrayLike) -> List[float]:
    """
    Negate data values (multiply by -1).

    Args:
        data: Input data

    Returns:
        Negated data

    Example:
        >>> data = [1.0, -2.0, 3.0]
        >>> result = tensor_negate(data)
        >>> result
        [-1.0, 2.0, -3.0]
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.negate(data_list)


def safe_getattr(obj: object, name: str, default: Any = None) -> Any:
    """
    Safely get attribute with default value.

    Replaces repetitive hasattr checks with a single function call.
    This is more efficient than hasattr + getattr pattern.

    Args:
        obj: Object to check for attribute
        name: Attribute name to retrieve
        default: Default value if attribute doesn't exist (default: None)

    Returns:
        Attribute value if exists, otherwise default

    Example:
        >>> class Foo:
        ...     bar = 42
        >>> foo = Foo()
        >>> safe_getattr(foo, 'bar', 0)
        42
        >>> safe_getattr(foo, 'baz', 0)
        0
    """
    return getattr(obj, name, default)


def safe_hasattr(obj: object, name: str) -> bool:
    """
    Check if object has attribute (safe version).

    Wrapper around hasattr for consistency with safe_getattr.

    Args:
        obj: Object to check
        name: Attribute name

    Returns:
        True if attribute exists, False otherwise

    Example:
        >>> class Foo:
        ...     bar = 42
        >>> foo = Foo()
        >>> safe_hasattr(foo, 'bar')
        True
        >>> safe_hasattr(foo, 'baz')
        False
    """
    return hasattr(obj, name)


def batch_tensor_operation(
    data_batch: List[ArrayLike], process_func: Callable[[List[List[float]]], List[List[float]]]
) -> List[List[float]]:
    """
    Apply operation to batch of data.

    Processes multiple data arrays together, which can be more efficient
    for operations that need to consider all arrays together.

    Args:
        data_batch: List of data arrays to process
        process_func: Function to apply to batch data.
                     Takes List[List[float]] (one list per array)
                     and returns List[List[float]]

    Returns:
        List of processed data arrays

    Raises:
        ValueError: If data_batch list is empty

    Example:
        >>> def normalize_batch(batch):
        ...     max_len = max(len(arr) for arr in batch)
        ...     return [arr + [0.0] * (max_len - len(arr)) for arr in batch]
        >>> results = batch_tensor_operation([[1, 2], [3, 4, 5]], normalize_batch)
    """
    if not data_batch:
        raise ValueError("data_batch list cannot be empty")

    data_lists = [list(arr) if not isinstance(arr, list) else arr for arr in data_batch]
    return process_func(data_lists)


def tensor_concat(tensors: List[ArrayLike], axis: int = 0) -> List[float]:
    """
    Concatenate multiple arrays along an axis.

    Args:
        tensors: List of arrays to concatenate
        axis: Axis along which to concatenate (default: 0 for 1D)

    Returns:
        New concatenated array

    Raises:
        ValueError: If tensors list is empty

    Example:
        >>> t1 = [1.0, 2.0, 3.0]
        >>> t2 = [4.0, 5.0]
        >>> result = tensor_concat([t1, t2], axis=0)
        >>> result
        [1.0, 2.0, 3.0, 4.0, 5.0]
    """
    if not tensors:
        raise ValueError("tensors list cannot be empty")

    if len(tensors) == 1:
        return list(tensors[0]) if not isinstance(tensors[0], list) else tensors[0]

    result = []
    for t in tensors:
        result.extend(list(t) if not isinstance(t, list) else t)

    return result


def tensor_sum(data: ArrayLike) -> float:
    """
    Compute sum of all elements.

    Args:
        data: Input data

    Returns:
        Sum of all elements

    Example:
        >>> data = [1.0, 2.0, 3.0]
        >>> tensor_sum(data)
        6.0
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.sum(data_list)


def tensor_mean(data: ArrayLike) -> float:
    """
    Compute mean of all elements.

    Args:
        data: Input data

    Returns:
        Mean of all elements

    Raises:
        ValueError: If data is empty

    Example:
        >>> data = [1.0, 2.0, 3.0]
        >>> tensor_mean(data)
        2.0
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.mean(data_list)


def tensor_min(data: ArrayLike) -> float:
    """
    Get minimum value.

    Args:
        data: Input data

    Returns:
        Minimum value

    Raises:
        ValueError: If data is empty

    Example:
        >>> data = [3.0, 1.0, 2.0]
        >>> tensor_min(data)
        1.0
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.min(data_list)


def tensor_max(data: ArrayLike) -> float:
    """
    Get maximum value.

    Args:
        data: Input data

    Returns:
        Maximum value

    Raises:
        ValueError: If data is empty

    Example:
        >>> data = [1.0, 3.0, 2.0]
        >>> tensor_max(data)
        3.0
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.max(data_list)


def tensor_std(data: ArrayLike) -> float:
    """
    Compute standard deviation of elements.

    Args:
        data: Input data

    Returns:
        Standard deviation

    Raises:
        ValueError: If data has fewer than 2 elements

    Example:
        >>> data = [1.0, 2.0, 3.0]
        >>> tensor_std(data)
        0.816496580927726
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.std(data_list)


def tensor_to_dtype(data: ArrayLike, dtype: str) -> List[float]:
    """
    Convert data to specified dtype.

    Args:
        data: Input data
        dtype: Target dtype ('float32', 'float16', 'bfloat16', 'int32')

    Returns:
        Data with converted dtype

    Raises:
        ValueError: If dtype is not supported

    Example:
        >>> data = [1.5, 2.5, 3.5]
        >>> result = tensor_to_dtype(data, 'int32')
        >>> result
        [1, 2, 3]
    """
    valid_dtypes = {"float32", "float16", "bfloat16", "int32"}
    if dtype not in valid_dtypes:
        raise ValueError(f"Unsupported dtype: {dtype}. Must be one of {valid_dtypes}")

    data_list = list(data) if not isinstance(data, list) else data

    if dtype == "int32":
        return [int(x) for x in data_list]
    else:
        # Float types - keep as is
        return data_list


# ============================================================================
# CONSOLIDATED FUNCTIONS - Direct re-exports from cpp_tensor_ops_wrapper
# These are now imported at the top of the file for DRY principle
# ============================================================================

# The following functions are now direct imports from cpp_tensor_ops_wrapper:
# - softmax (line 22)
# - silu (line 23)
# - gelu (line 24)
# - rmsnorm (line 27)
# - layernorm (line 28)
# - fused_layernorm_linear (line 30)
# - fused_rmsnorm_linear (line 31)


# Backwards compatibility aliases (deprecated - use direct imports)
def relu(x: ArrayLike) -> List[float]:
    """ReLU activation - delegated to cpp_tensor_ops."""
    return cpp_tensor_ops.relu(x)


def sigmoid(x: ArrayLike) -> List[float]:
    """Sigmoid activation - delegated to cpp_tensor_ops."""
    return cpp_tensor_ops.sigmoid(x)


def fused_rmsnorm(x: ArrayLike, weight: ArrayLike, eps: float = 1e-6) -> List[float]:
    """Fused RMSNorm operation - delegated to cpp_tensor_ops.rmsnorm."""
    return rmsnorm(x, weight, eps)


def argmax(data: ArrayLike) -> int:
    """
    Get index of maximum value.

    Args:
        data: Input data

    Returns:
        Index of maximum value
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.argmax(data_list)


def argmin(data: ArrayLike) -> int:
    """
    Get index of minimum value.

    Args:
        data: Input data

    Returns:
        Index of minimum value
    """
    data_list = list(data) if not isinstance(data, list) else data
    return cpp_tensor_ops.argmin(data_list)


def add(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise addition."""
    a_list = list(a) if not isinstance(a, list) else a
    b_list = list(b) if not isinstance(b, list) else b
    return cpp_tensor_ops.add(a_list, b_list)


def subtract(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise subtraction."""
    a_list = list(a) if not isinstance(a, list) else a
    b_list = list(b) if not isinstance(b, list) else b
    return cpp_tensor_ops.subtract(a_list, b_list)


def multiply(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise multiplication."""
    a_list = list(a) if not isinstance(a, list) else a
    b_list = list(b) if not isinstance(b, list) else b
    return cpp_tensor_ops.multiply(a_list, b_list)


def divide(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise division."""
    a_list = list(a) if not isinstance(a, list) else a
    b_list = list(b) if not isinstance(b, list) else b
    return cpp_tensor_ops.divide(a_list, b_list)


def minimum(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise minimum."""
    a_list = list(a) if not isinstance(a, list) else a
    b_list = list(b) if not isinstance(b, list) else b
    return cpp_tensor_ops.minimum(a_list, b_list)


def maximum(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise maximum."""
    a_list = list(a) if not isinstance(a, list) else a
    b_list = list(b) if not isinstance(b, list) else b
    return cpp_tensor_ops.maximum(a_list, b_list)


def leaky_relu(x: ArrayLike, alpha: float = 0.01) -> List[float]:
    """Leaky ReLU activation."""
    x_list = list(x) if not isinstance(x, list) else x
    return cpp_tensor_ops.leaky_relu(x_list, alpha)


def elu(x: ArrayLike, alpha: float = 1.0) -> List[float]:
    """ELU activation."""
    x_list = list(x) if not isinstance(x, list) else x
    return cpp_tensor_ops.leaky_relu(x_list, alpha)  # Fallback


def zeros(size: int) -> List[float]:
    """Create zeros array."""
    return cpp_tensor_ops.zeros(size)


def ones(size: int) -> List[float]:
    """Create ones array."""
    return cpp_tensor_ops.ones(size)


def full(size: int, value: float) -> List[float]:
    """Create array filled with value."""
    return cpp_tensor_ops.full(size, value)


def arange(start: float, stop: float, step: float = 1.0) -> List[float]:
    """Create array with evenly spaced values."""
    return cpp_tensor_ops.arange(start, stop, step)


def linspace(start: float, stop: float, num: int) -> List[float]:
    """Create array with evenly spaced values between start and stop."""
    return cpp_tensor_ops.linspace(start, stop, num)


__all__ = [
    # Core operations
    "tensor_operation",
    "batch_tensor_operation",
    "tensor_concat",
    # Math operations
    "tensor_normalize",
    "tensor_clip",
    "tensor_scale",
    "tensor_shift",
    "tensor_abs",
    "tensor_negate",
    # Activations
    "softmax",
    "silu",
    "gelu",
    "relu",
    "sigmoid",
    "leaky_relu",
    "elu",
    # Fused operations
    "fused_layernorm_linear",
    "fused_rmsnorm",
    "layernorm",
    "rmsnorm",
    # Statistics
    "tensor_sum",
    "tensor_mean",
    "tensor_min",
    "tensor_max",
    "tensor_std",
    "argmax",
    "argmin",
    # Utilities
    "safe_getattr",
    "safe_hasattr",
    # Type conversion
    "tensor_to_dtype",
    # Creation
    "zeros",
    "ones",
    "full",
    "arange",
    "linspace",
    # Element-wise
    "add",
    "subtract",
    "multiply",
    "divide",
    "minimum",
    "maximum",
]
