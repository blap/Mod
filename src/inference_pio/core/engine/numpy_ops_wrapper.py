"""
NumpyOps - Python Wrapper for C++ Numpy Operations

Provides numpy-like operations using optimized C++ backend with:
- AVX2/AVX512 SIMD instructions
- OpenMP parallelization
- Cache-friendly memory access

Usage:
    from inference_pio.core.engine.numpy_ops_wrapper import NumpyOps

    ops = NumpyOps()

    # Create arrays
    a = ops.array([1.0, 2.0, 3.0])
    b = ops.zeros(1000)

    # Operations
    c = ops.add(a, b[:3])
    d = ops.matmul(A, B)
"""

import ctypes
import logging
import os
from typing import List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class NumpyOps:
    """
    Python wrapper for C++ numpy operations.

    Provides numpy-like API with optimized C++ backend.
    """

    _instance = None
    _lib = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._lib = self._load_library()
        self._setup_signatures()
        self._initialized = True

        logger.info(f"NumpyOps initialized: library={'loaded' if self._lib else 'not available'}")

    def _load_library(self):
        """Load the C++ library."""
        lib_names = [
            "libnumpy_ops.dll",
            "numpy_ops.dll",
            "libpatch_embed.dll",  # Fallback para patch_embed
            "libnumpy_ops.so",
        ]

        search_paths = [
            os.path.dirname(__file__),
            os.path.join(os.path.dirname(__file__), "..", "plugins", "common"),
            os.path.join(os.path.dirname(__file__), "..", "..", "plugins", "common"),
            os.path.join(os.path.dirname(__file__), "..", "..", "plugins", "cpu", "native_src"),
            os.getcwd(),
        ]

        for lib_name in lib_names:
            for search_path in search_paths:
                lib_path = os.path.join(search_path, lib_name)
                if os.path.exists(lib_path):
                    try:
                        lib = ctypes.CDLL(lib_path)
                        logger.info(f"Loaded numpy_ops library: {lib_path}")
                        return lib
                    except Exception as e:
                        logger.warning(f"Failed to load {lib_path}: {e}")

        logger.warning("NumpyOps library not found, using Python fallback")
        return None

    def _setup_signatures(self):
        """Setup ctypes function signatures."""
        if not self._lib:
            return

        # Array creation
        self._lib.numpy_array_create.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_array_create.restype = None

        self._lib.numpy_empty.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_empty.restype = None

        self._lib.numpy_zeros.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_zeros.restype = None

        self._lib.numpy_ones.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_ones.restype = None

        self._lib.numpy_fill.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int,
        ]
        self._lib.numpy_fill.restype = None

        self._lib.numpy_arange.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        self._lib.numpy_arange.restype = None

        # Operations
        self._lib.numpy_outer.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._lib.numpy_outer.restype = None

        self._lib.numpy_matmul.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._lib.numpy_matmul.restype = None

        self._lib.numpy_add.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_add.restype = None

        self._lib.numpy_multiply.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_multiply.restype = None

        self._lib.numpy_cos.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_cos.restype = None

        self._lib.numpy_sin.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_sin.restype = None

        self._lib.numpy_scale.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int,
        ]
        self._lib.numpy_scale.restype = None

        # Reductions
        self._lib.numpy_sum.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_sum.restype = ctypes.c_float

        self._lib.numpy_mean.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_mean.restype = ctypes.c_float

        self._lib.numpy_max.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_max.restype = ctypes.c_float

        self._lib.numpy_min.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_min.restype = ctypes.c_float

        self._lib.numpy_argmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_argmax.restype = ctypes.c_int

        self._lib.numpy_argmin.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.numpy_argmin.restype = ctypes.c_int

        # Activations
        self._lib.numpy_softmax.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_softmax.restype = None

        self._lib.numpy_relu.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_relu.restype = None

        self._lib.numpy_silu.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_silu.restype = None

        self._lib.numpy_gelu.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._lib.numpy_gelu.restype = None

    # =========================================================================
    # Array Creation
    # =========================================================================

    def array(self, data: Union[List[float], Tuple[float, ...]], dtype=None) -> List[float]:
        """Create array from data."""
        if isinstance(data, list):
            return data
        return list(data)

    def empty(self, size: int, dtype=None) -> List[float]:
        """Create empty array."""
        if self._lib:
            arr = (ctypes.c_float * size)()
            self._lib.numpy_empty(arr, size)
            return list(arr)
        return [0.0] * size

    def zeros(self, size: int, dtype=None) -> List[float]:
        """Create zeros array."""
        if self._lib:
            arr = (ctypes.c_float * size)()
            self._lib.numpy_zeros(arr, size)
            return list(arr)
        return [0.0] * size

    def ones(self, size: int, dtype=None) -> List[float]:
        """Create ones array."""
        if self._lib:
            arr = (ctypes.c_float * size)()
            self._lib.numpy_ones(arr, size)
            return list(arr)
        return [1.0] * size

    def full(self, size: int, value: float, dtype=None) -> List[float]:
        """Create array filled with value."""
        if self._lib:
            arr = (ctypes.c_float * size)()
            self._lib.numpy_fill(arr, value, size)
            return list(arr)
        return [value] * size

    def arange(self, start: float, stop: float, step: float = 1.0) -> List[float]:
        """Create arange array."""
        n = int((stop - start) / step)
        if self._lib:
            arr = (ctypes.c_float * n)()
            self._lib.numpy_arange(arr, start, stop, step)
            return list(arr)
        return [start + i * step for i in range(n)]

    # =========================================================================
    # Operations
    # =========================================================================

    def outer(self, a: List[float], b: List[float]) -> List[float]:
        """Compute outer product."""
        n, m = len(a), len(b)
        out = (ctypes.c_float * (n * m))()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            b_arr = (ctypes.c_float * m)(*b)
            self._lib.numpy_outer(out, a_arr, b_arr, n, m)
        else:
            # Python fallback
            for i in range(n):
                for j in range(m):
                    out[i * m + j] = a[i] * b[j]

        return list(out)

    def matmul(
        self, A: List[float], B: List[float], shape_a: Tuple[int, int], shape_b: Tuple[int, int]
    ) -> List[float]:
        """
        Matrix multiplication C = A × B.

        Args:
            A: Matrix A (flattened)
            B: Matrix B (flattened)
            shape_a: Shape of A (m, n)
            shape_b: Shape of B (n, k)

        Returns:
            Matrix C (flattened), shape (m, k)
        """
        m, n = shape_a
        n2, k = shape_b

        if n != n2:
            raise ValueError(f"Shape mismatch: A has {n} cols, B has {n2} rows")

        out = (ctypes.c_float * (m * k))()

        if self._lib:
            a_arr = (ctypes.c_float * (m * n))(*A)
            b_arr = (ctypes.c_float * (n * k))(*B)
            self._lib.numpy_matmul(out, a_arr, b_arr, m, n, k)
        else:
            # Python fallback
            for i in range(m):
                for j in range(k):
                    sum_val = 0.0
                    for l_idx in range(n):
                        sum_val += A[i * n + l_idx] * B[l_idx * k + j]
                    out[i * k + j] = sum_val

        return list(out)

    def add(self, a: List[float], b: List[float]) -> List[float]:
        """Element-wise addition."""
        n = len(a)
        if len(b) != n:
            raise ValueError(f"Shape mismatch: {len(a)} vs {len(b)}")

        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            b_arr = (ctypes.c_float * n)(*b)
            self._lib.numpy_add(out, a_arr, b_arr, n)
        else:
            for i in range(n):
                out[i] = a[i] + b[i]

        return list(out)

    def multiply(self, a: List[float], b: List[float]) -> List[float]:
        """Element-wise multiplication."""
        n = len(a)
        if len(b) != n:
            raise ValueError(f"Shape mismatch: {len(a)} vs {len(b)}")

        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            b_arr = (ctypes.c_float * n)(*b)
            self._lib.numpy_multiply(out, a_arr, b_arr, n)
        else:
            for i in range(n):
                out[i] = a[i] * b[i]

        return list(out)

    def cos(self, a: List[float]) -> List[float]:
        """Element-wise cosine."""
        n = len(a)
        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            self._lib.numpy_cos(out, a_arr, n)
        else:
            import math

            for i in range(n):
                out[i] = math.cos(a[i])

        return list(out)

    def sin(self, a: List[float]) -> List[float]:
        """Element-wise sine."""
        n = len(a)
        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            self._lib.numpy_sin(out, a_arr, n)
        else:
            import math

            for i in range(n):
                out[i] = math.sin(a[i])

        return list(out)

    def scale(self, a: List[float], scalar: float) -> List[float]:
        """Scale array by scalar."""
        n = len(a)
        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            self._lib.numpy_scale(out, a_arr, scalar, n)
        else:
            for i in range(n):
                out[i] = a[i] * scalar

        return list(out)

    # =========================================================================
    # Reductions
    # =========================================================================

    def sum(self, a: List[float]) -> float:
        """Sum of all elements."""
        n = len(a)
        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            return self._lib.numpy_sum(a_arr, n)
        return sum(a)

    def mean(self, a: List[float]) -> float:
        """Mean of all elements."""
        n = len(a)
        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            return self._lib.numpy_mean(a_arr, n)
        return sum(a) / n

    def max(self, a: List[float]) -> float:
        """Maximum element."""
        n = len(a)
        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            return self._lib.numpy_max(a_arr, n)
        return max(a)

    def min(self, a: List[float]) -> float:
        """Minimum element."""
        n = len(a)
        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            return self._lib.numpy_min(a_arr, n)
        return min(a)

    def argmax(self, a: List[float]) -> int:
        """Index of maximum element."""
        n = len(a)
        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            return self._lib.numpy_argmax(a_arr, n)
        return a.index(max(a))

    def argmin(self, a: List[float]) -> int:
        """Index of minimum element."""
        n = len(a)
        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            return self._lib.numpy_argmin(a_arr, n)
        return a.index(min(a))

    # =========================================================================
    # Activations
    # =========================================================================

    def softmax(self, a: List[float]) -> List[float]:
        """Softmax activation."""
        n = len(a)
        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            self._lib.numpy_softmax(out, a_arr, n)
        else:
            import math

            max_val = max(a)
            exp_a = [math.exp(x - max_val) for x in a]
            sum_exp = sum(exp_a)
            for i in range(n):
                out[i] = exp_a[i] / sum_exp

        return list(out)

    def relu(self, a: List[float]) -> List[float]:
        """ReLU activation."""
        n = len(a)
        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            self._lib.numpy_relu(out, a_arr, n)
        else:
            for i in range(n):
                out[i] = max(0.0, a[i])

        return list(out)

    def silu(self, a: List[float]) -> List[float]:
        """SiLU/Swish activation."""
        n = len(a)
        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            self._lib.numpy_silu(out, a_arr, n)
        else:
            import math

            for i in range(n):
                sig = 1.0 / (1.0 + math.exp(-a[i]))
                out[i] = a[i] * sig

        return list(out)

    def gelu(self, a: List[float]) -> List[float]:
        """GELU activation."""
        n = len(a)
        out = (ctypes.c_float * n)()

        if self._lib:
            a_arr = (ctypes.c_float * n)(*a)
            self._lib.numpy_gelu(out, a_arr, n)
        else:
            import math

            sqrt2inv = 0.7071067811865475
            for i in range(n):
                out[i] = 0.5 * a[i] * (1 + math.erf(a[i] * sqrt2inv))

        return list(out)


# Global instance
_numpy_ops: Optional[NumpyOps] = None


def get_numpy_ops() -> NumpyOps:
    """Get global NumpyOps instance."""
    global _numpy_ops
    if _numpy_ops is None:
        _numpy_ops = NumpyOps()
    return _numpy_ops


# Convenience functions with different names to avoid recursion
def np_array(data):
    return get_numpy_ops().array(data)


def np_empty(size):
    return get_numpy_ops().empty(size)


def np_zeros(size):
    return get_numpy_ops().zeros(size)


def np_ones(size):
    return get_numpy_ops().ones(size)


def np_full(size, value):
    return get_numpy_ops().full(size, value)


def np_arange(start, stop=0, step=1):
    return get_numpy_ops().arange(start, stop, step)


def np_outer(a, b):
    return get_numpy_ops().outer(a, b)


def np_matmul(A, B, shape_a, shape_b):
    return get_numpy_ops().matmul(A, B, shape_a, shape_b)


def np_add(a, b):
    return get_numpy_ops().add(a, b)


def np_multiply(a, b):
    return get_numpy_ops().multiply(a, b)


def np_cos(a):
    return get_numpy_ops().cos(a)


def np_sin(a):
    return get_numpy_ops().sin(a)


def np_scale(a, scalar):
    return get_numpy_ops().scale(a, scalar)


def np_sum(a):
    return get_numpy_ops().sum(a)


def np_mean(a):
    return get_numpy_ops().mean(a)


def np_max(a):
    return get_numpy_ops().max(a)


def np_min(a):
    return get_numpy_ops().min(a)


def np_argmax(a):
    return get_numpy_ops().argmax(a)


def np_argmin(a):
    return get_numpy_ops().argmin(a)


def np_softmax(a):
    return get_numpy_ops().softmax(a)


def np_relu(a):
    return get_numpy_ops().relu(a)


def np_silu(a):
    return get_numpy_ops().silu(a)


def np_gelu(a):
    return get_numpy_ops().gelu(a)


__all__ = [
    "NumpyOps",
    "get_numpy_ops",
    "np_array",
    "np_empty",
    "np_zeros",
    "np_ones",
    "np_full",
    "np_arange",
    "np_outer",
    "np_matmul",
    "np_add",
    "np_multiply",
    "np_cos",
    "np_sin",
    "np_scale",
    "np_sum",
    "np_mean",
    "np_max",
    "np_min",
    "np_argmax",
    "np_argmin",
    "np_softmax",
    "np_relu",
    "np_silu",
    "np_gelu",
]
