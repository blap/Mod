"""
Test utilities - zero external dependencies.

This module provides helper functions for tests without requiring numpy or torch.
All functions use only Python standard library.
"""

import random
import math
import array
import subprocess
from typing import List, Union, Tuple, Optional, Any


# =============================================================================
# Type aliases
# =============================================================================
TensorLike = Union[List[float], List[List[float]], List[List[List[float]]], array.array]


# =============================================================================
# Random tensor generation
# =============================================================================

def random_tensor(
    shape: Tuple[int, ...],
    mean: float = 0.0,
    std: float = 1.0,
    dtype: str = 'float32'
) -> TensorLike:
    """
    Generate random tensor without numpy.
    
    Args:
        shape: Tensor shape (e.g., (3, 4) for 2D, (2, 3, 4) for 3D)
        mean: Mean of normal distribution
        std: Standard deviation of normal distribution
        dtype: Data type ('float32' or 'float64')
    
    Returns:
        Nested list or array.array with random values
    
    Examples:
        >>> random_tensor((3,))  # 1D: [0.5, -0.2, 1.1]
        >>> random_tensor((2, 3))  # 2D: [[0.1, -0.5, 0.8], ...]
        >>> random_tensor((2, 2, 3))  # 3D: [[[...], [...]], [[...], [...]]]
    """
    if len(shape) == 0:
        return _gauss(mean, std)
    elif len(shape) == 1:
        if dtype == 'float32':
            return array.array('f', [_gauss(mean, std) for _ in range(shape[0])])
        else:
            return array.array('d', [_gauss(mean, std) for _ in range(shape[0])])
    elif len(shape) == 2:
        return [[_gauss(mean, std) for _ in range(shape[1])] for _ in range(shape[0])]
    elif len(shape) == 3:
        return [
            [[_gauss(mean, std) for _ in range(shape[2])] 
             for _ in range(shape[1])] 
            for _ in range(shape[0])
        ]
    elif len(shape) == 4:
        return [
            [[[random.gauss(mean, std) for _ in range(shape[3])] 
              for _ in range(shape[2])] 
             for _ in range(shape[1])] 
            for _ in range(shape[0])
        ]
    else:
        raise ValueError(f"Unsupported shape: {shape} (max 4D)")


def _gauss(mean: float, std: float) -> float:
    """Generate single gaussian random number using Box-Muller transform."""
    u1 = random.random()
    u2 = random.random()
    # Avoid log(0)
    if u1 < 1e-10:
        u1 = 1e-10
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mean + std * z


def zeros(shape: Tuple[int, ...], dtype: str = 'float32') -> TensorLike:
    """
    Create tensor filled with zeros.
    
    Args:
        shape: Tensor shape
        dtype: Data type ('float32' or 'float64')
    
    Returns:
        Tensor filled with zeros
    """
    if len(shape) == 1:
        if dtype == 'float32':
            return array.array('f', [0.0] * shape[0])
        else:
            return array.array('d', [0.0] * shape[0])
    elif len(shape) == 2:
        return [[0.0 for _ in range(shape[1])] for _ in range(shape[0])]
    elif len(shape) == 3:
        return [[[0.0 for _ in range(shape[2])] 
                 for _ in range(shape[1])] 
                for _ in range(shape[0])]
    elif len(shape) == 4:
        return [[[[0.0 for _ in range(shape[3])] 
                  for _ in range(shape[2])] 
                 for _ in range(shape[1])] 
                for _ in range(shape[0])]
    else:
        raise ValueError(f"Unsupported shape: {shape}")


def ones(shape: Tuple[int, ...], dtype: str = 'float32') -> TensorLike:
    """
    Create tensor filled with ones.
    
    Args:
        shape: Tensor shape
        dtype: Data type ('float32' or 'float64')
    
    Returns:
        Tensor filled with ones
    """
    if len(shape) == 1:
        if dtype == 'float32':
            return array.array('f', [1.0] * shape[0])
        else:
            return array.array('d', [1.0] * shape[0])
    elif len(shape) == 2:
        return [[1.0 for _ in range(shape[1])] for _ in range(shape[0])]
    elif len(shape) == 3:
        return [[[1.0 for _ in range(shape[2])] 
                 for _ in range(shape[1])] 
                for _ in range(shape[0])]
    elif len(shape) == 4:
        return [[[[1.0 for _ in range(shape[3])] 
                  for _ in range(shape[2])] 
                 for _ in range(shape[1])] 
                for _ in range(shape[0])]
    else:
        raise ValueError(f"Unsupported shape: {shape}")


# =============================================================================
# Tensor operations
# =============================================================================

def tensor_eq(a: Any, b: Any, tol: float = 1e-5) -> bool:
    """
    Compare two tensors for equality within tolerance.
    
    Args:
        a: First tensor (list, array, or scalar)
        b: Second tensor (list, array, or scalar)
        tol: Tolerance for floating point comparison
    
    Returns:
        True if tensors are equal within tolerance
    """
    # Handle scalars
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < tol
    
    # Handle array.array
    if isinstance(a, array.array) and isinstance(b, array.array):
        if len(a) != len(b):
            return False
        return all(abs(x - y) < tol for x, y in zip(a, b))
    
    # Handle lists
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(tensor_eq(x, y, tol) for x, y in zip(a, b))
    
    # Type mismatch
    return False


def tensor_shape(tensor: Any) -> Tuple[int, ...]:
    """
    Get shape of tensor.
    
    Args:
        tensor: Tensor (list, array, or scalar)
    
    Returns:
        Shape as tuple of integers
    """
    if isinstance(tensor, (int, float)):
        return ()
    elif isinstance(tensor, array.array):
        return (len(tensor),)
    elif isinstance(tensor, list):
        if len(tensor) == 0:
            return (0,)
        # Handle nested lists
        if isinstance(tensor[0], list):
            first_dim = len(tensor)
            rest_shape = tensor_shape(tensor[0])
            return (first_dim,) + rest_shape
        else:
            return (len(tensor),)
    else:
        raise ValueError(f"Unsupported tensor type: {type(tensor)}")


def tensor_sum(tensor: TensorLike, axis: Optional[int] = None) -> Any:
    """
    Sum elements of tensor.
    
    Args:
        tensor: Input tensor
        axis: Axis to sum along (None for total sum)
    
    Returns:
        Sum of elements
    """
    if axis is None:
        # Total sum
        if isinstance(tensor, array.array):
            return sum(tensor)
        elif isinstance(tensor, list):
            if len(tensor) == 0:
                return 0.0
            if isinstance(tensor[0], list):
                return sum(tensor_sum(row) for row in tensor)
            else:
                return sum(tensor)
    else:
        raise NotImplementedError("Sum with axis not yet implemented")
    
    return 0.0


def tensor_mean(tensor: TensorLike) -> float:
    """
    Calculate mean of tensor elements.
    
    Args:
        tensor: Input tensor
    
    Returns:
        Mean value
    """
    def count_elements(t):
        if isinstance(t, array.array):
            return len(t)
        elif isinstance(t, list):
            if len(t) == 0:
                return 0
            if isinstance(t[0], list):
                return sum(count_elements(row) for row in t)
            else:
                return len(t)
        return 1
    
    def sum_elements(t):
        if isinstance(t, array.array):
            return sum(t)
        elif isinstance(t, list):
            if len(t) == 0:
                return 0.0
            if isinstance(t[0], list):
                return sum(sum_elements(row) for row in t)
            else:
                return sum(t)
        return t
    
    total = sum_elements(tensor)
    count = count_elements(tensor)
    
    if count == 0:
        return 0.0
    return total / count


def tensor_max(tensor: TensorLike) -> float:
    """
    Get maximum value in tensor.
    
    Args:
        tensor: Input tensor
    
    Returns:
        Maximum value
    """
    if isinstance(tensor, array.array):
        return max(tensor)
    elif isinstance(tensor, list):
        if len(tensor) == 0:
            return float('-inf')
        if isinstance(tensor[0], list):
            return max(tensor_max(row) for row in tensor)
        else:
            return max(tensor)
    else:
        return tensor


def tensor_min(tensor: TensorLike) -> float:
    """
    Get minimum value in tensor.
    
    Args:
        tensor: Input tensor
    
    Returns:
        Minimum value
    """
    if isinstance(tensor, array.array):
        return min(tensor)
    elif isinstance(tensor, list):
        if len(tensor) == 0:
            return float('inf')
        if isinstance(tensor[0], list):
            return min(tensor_min(row) for row in tensor)
        else:
            return min(tensor)
    else:
        return tensor


def tensor_std(tensor: TensorLike) -> float:
    """
    Calculate standard deviation of tensor.
    
    Args:
        tensor: Input tensor
    
    Returns:
        Standard deviation
    """
    mean = tensor_mean(tensor)
    
    def sum_sq_diff(t):
        if isinstance(t, array.array):
            return sum((x - mean) ** 2 for x in t)
        elif isinstance(t, list):
            if len(t) == 0:
                return 0.0
            if isinstance(t[0], list):
                return sum(sum_sq_diff(row) for row in t)
            else:
                return sum((x - mean) ** 2 for x in t)
        return (t - mean) ** 2
    
    total_sq_diff = sum_sq_diff(tensor)
    count = 1
    shape = tensor_shape(tensor)
    for dim in shape:
        count *= dim
    
    if count <= 1:
        return 0.0
    
    variance = total_sq_diff / (count - 1)
    return math.sqrt(variance)


# =============================================================================
# Matrix operations
# =============================================================================

def matmul_2d(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """
    Matrix multiplication for 2D matrices.
    
    Args:
        a: First matrix (M x K)
        b: Second matrix (K x N)
    
    Returns:
        Result matrix (M x N)
    """
    M = len(a)
    K = len(a[0]) if M > 0 else 0
    N = len(b[0]) if len(b) > 0 else 0
    
    # Validate dimensions
    if len(b) != K:
        raise ValueError(f"Dimension mismatch: a has {K} cols, b has {len(b)} rows")
    
    # Result: M x N
    result = [[0.0] * N for _ in range(M)]
    
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                acc += a[i][k] * b[k][j]
            result[i][j] = acc
    
    return result


def transpose_2d(a: List[List[float]]) -> List[List[float]]:
    """
    Transpose a 2D matrix.
    
    Args:
        a: Input matrix (M x N)
    
    Returns:
        Transposed matrix (N x M)
    """
    if len(a) == 0:
        return []
    
    M = len(a)
    N = len(a[0])
    
    return [[a[i][j] for i in range(M)] for j in range(N)]


def flatten(tensor: TensorLike) -> List[float]:
    """
    Flatten tensor to 1D list.
    
    Args:
        tensor: Input tensor (any dimension)
    
    Returns:
        Flattened list
    """
    if isinstance(tensor, array.array):
        return list(tensor)
    elif isinstance(tensor, list):
        if len(tensor) == 0:
            return []
        if isinstance(tensor[0], list):
            result = []
            for item in tensor:
                result.extend(flatten(item))
            return result
        else:
            return list(tensor)
    else:
        return [tensor]


def reshape_2d(flat: List[float], rows: int, cols: int) -> List[List[float]]:
    """
    Reshape 1D list to 2D matrix.
    
    Args:
        flat: Input list
        rows: Number of rows
        cols: Number of columns
    
    Returns:
        2D matrix (rows x cols)
    """
    if len(flat) != rows * cols:
        raise ValueError(f"Cannot reshape {len(flat)} elements to {rows}x{cols}")
    
    return [[flat[i * cols + j] for j in range(cols)] for i in range(rows)]


# =============================================================================
# GPU detection (without torch)
# =============================================================================

def has_cuda() -> bool:
    """
    Check if CUDA is available without using torch.
    
    Uses nvidia-smi to detect NVIDIA GPUs.
    
    Returns:
        True if NVIDIA GPU detected
    """
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            timeout=5
        )
        return result.returncode == 0
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return False


def get_gpu_info() -> Optional[dict]:
    """
    Get GPU information without using torch.
    
    Returns:
        Dict with GPU info or None if not available
    """
    if not has_cuda():
        return None
    
    try:
        # Try nvidia-smi
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if lines:
                parts = lines[0].split(', ')
                return {
                    'name': parts[0] if len(parts) > 0 else 'Unknown',
                    'memory_gb': float(parts[1].replace(' MiB', '')) / 1024 if len(parts) > 1 else 0.0
                }
    except Exception:
        pass
    
    return {'name': 'NVIDIA GPU', 'memory_gb': 0.0}


# =============================================================================
# Statistics for benchmarking
# =============================================================================

def median(values: List[float]) -> float:
    """
    Calculate median of list of values.
    
    Args:
        values: List of numeric values
    
    Returns:
        Median value
    """
    if not values:
        return 0.0
    
    sorted_values = sorted(values)
    n = len(sorted_values)
    mid = n // 2
    
    if n % 2 == 0:
        return (sorted_values[mid - 1] + sorted_values[mid]) / 2
    else:
        return sorted_values[mid]


def std_dev(values: List[float]) -> float:
    """
    Calculate standard deviation of list of values.
    
    Args:
        values: List of numeric values
    
    Returns:
        Standard deviation
    """
    if len(values) <= 1:
        return 0.0
    
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(variance)


# =============================================================================
# =============================================================================
# Note: No external dependencies required
# =============================================================================
# This module uses only Python standard library.
# numpy/torch imports were removed to ensure tests can run without
# external dependencies.


# =============================================================================
# Test assertion helpers
# =============================================================================

def assert_close(
    a: Any,
    b: Any,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    msg: str = ""
) -> None:
    """
    Assert that two tensors are close within tolerance.
    
    Args:
        a: First tensor
        b: Second tensor
        rtol: Relative tolerance
        atol: Absolute tolerance
        msg: Error message
    
    Raises:
        AssertionError: If tensors are not close
    """
    def check_close(x, y):
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return abs(x - y) <= atol + rtol * abs(y)
        elif isinstance(x, array.array) and isinstance(y, array.array):
            if len(x) != len(y):
                return False
            return all(abs(xi - yi) <= atol + rtol * abs(yi) for xi, yi in zip(x, y))
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                return False
            return all(check_close(xi, yi) for xi, yi in zip(x, y))
        else:
            return False
    
    if not check_close(a, b):
        raise AssertionError(msg or f"Tensors not close: max diff not within tolerance")


def assert_shape(tensor: Any, expected_shape: Tuple[int, ...], msg: str = "") -> None:
    """
    Assert that tensor has expected shape.
    
    Args:
        tensor: Input tensor
        expected_shape: Expected shape
        msg: Error message
    
    Raises:
        AssertionError: If shape doesn't match
    """
    actual_shape = tensor_shape(tensor)
    if actual_shape != expected_shape:
        raise AssertionError(
            msg or f"Shape mismatch: expected {expected_shape}, got {actual_shape}"
        )
