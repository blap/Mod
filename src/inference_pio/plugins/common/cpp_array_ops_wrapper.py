"""
CppArrayOps - Python Wrapper for C++ Array Operations

Provides numpy-like array operations using optimized C++ backend with:
- AVX2/AVX512 SIMD instructions (when available)
- OpenMP parallelization
- Cache-friendly memory access

Usage:
    from inference_pio.plugins.common.cpp_array_ops_wrapper import cpp_array_ops

    # Create arrays
    arr = cpp_array_ops.zeros(100)
    arr = cpp_array_ops.ones(100)
    arr = cpp_array_ops.full(100, 5.0)
    arr = cpp_array_ops.arange(0, 10, 0.5)
    arr = cpp_array_ops.linspace(0, 1, 100)

    # Operations
    result = cpp_array_ops.add(a, b)
    result = cpp_array_ops.multiply(a, b)
    result = cpp_array_ops.scale(a, 2.0)

    # Reductions
    s = cpp_array_ops.sum(arr)
    m = cpp_array_ops.mean(arr)
    mx = cpp_array_ops.max(arr)
    mn = cpp_array_ops.min(arr)
    idx = cpp_array_ops.argmax(arr)

    # Activations
    result = cpp_array_ops.relu(arr)
    result = cpp_array_ops.sigmoid(arr)
    result = cpp_array_ops.softmax(arr)
"""

import ctypes
import logging
import os
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


class CppArrayOps:
    """
    Python wrapper for C++ array operations.

    Provides numpy-like API with optimized C++ backend.
    Falls back to pure Python if C++ library is not available.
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
        if self._lib:
            self._setup_signatures()
        self._initialized = True

        logger.info(
            f"CppArrayOps initialized: library={'loaded' if self._lib else 'not available (using Python fallback)'}"
        )

    def _load_library(self):
        """Load the C++ library."""
        lib_names = [
            "cpp_array_ops.dll",
            "libcpp_array_ops.dll",
            "libcpp_array_ops.so",
        ]

        search_paths = [
            os.path.dirname(__file__),
            os.path.join(os.path.dirname(__file__), "..", "common"),
            os.path.join(os.path.dirname(__file__), "..", "..", "common"),
            os.getcwd(),
        ]

        for lib_name in lib_names:
            for search_path in search_paths:
                lib_path = os.path.join(search_path, lib_name)
                if os.path.exists(lib_path):
                    try:
                        lib = ctypes.CDLL(lib_path)
                        logger.info(f"Loaded cpp_array_ops library: {lib_path}")
                        return lib
                    except Exception as e:
                        logger.warning(f"Failed to load {lib_path}: {e}")

        logger.warning("CppArrayOps library not found, using Python fallback")
        return None

    def _setup_signatures(self):
        """Setup ctypes function signatures."""
        if not self._lib:
            return

        # Reductions
        self._lib.sum.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.sum.restype = ctypes.c_double

        self._lib.mean.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.mean.restype = ctypes.c_double

        self._lib.std.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.std.restype = ctypes.c_double

        self._lib.variance.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.variance.restype = ctypes.c_double

        self._lib.max.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.max.restype = ctypes.c_double

        self._lib.min.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.min.restype = ctypes.c_double

        self._lib.argmax.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.argmax.restype = ctypes.c_size_t

        self._lib.argmin.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.argmin.restype = ctypes.c_size_t

        # Array creation
        self._lib.zeros.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.zeros.restype = None

        self._lib.ones.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self._lib.ones.restype = None

        self._lib.full.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_double,
        ]
        self._lib.full.restype = None

        self._lib.arange.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self._lib.arange.restype = ctypes.c_size_t

        self._lib.linspace.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
        ]
        self._lib.linspace.restype = None

        self._lib.random_uniform.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self._lib.random_uniform.restype = None

        self._lib.random_normal.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self._lib.random_normal.restype = None

        # Element-wise operations
        self._lib.add.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.add.restype = None

        self._lib.subtract.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.subtract.restype = None

        self._lib.multiply.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.multiply.restype = None

        self._lib.divide.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.divide.restype = None

        self._lib.scale.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_size_t,
        ]
        self._lib.scale.restype = None

        self._lib.abs.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.abs.restype = None

        self._lib.square.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.square.restype = None

        self._lib.sqrt_op.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.sqrt_op.restype = None

        self._lib.exp.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.exp.restype = None

        self._lib.log.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.log.restype = None

        self._lib.cos.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.cos.restype = None

        self._lib.sin.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.sin.restype = None

        self._lib.power.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_size_t,
        ]
        self._lib.power.restype = None

        self._lib.clamp.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
        ]
        self._lib.clamp.restype = None

        # Activations
        self._lib.relu.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.relu.restype = None

        self._lib.sigmoid.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.sigmoid.restype = None

        self._lib.silu.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.silu.restype = None

        self._lib.gelu.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.gelu.restype = None

        self._lib.softmax.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.softmax.restype = None

        self._lib.tanh_op.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.tanh_op.restype = None

        # Matrix operations
        self._lib.matmul.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        self._lib.matmul.restype = None

        self._lib.outer.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        self._lib.outer.restype = None

        self._lib.transpose.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        self._lib.transpose.restype = None

        self._lib.dot.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.dot.restype = ctypes.c_double

        # Copy and fill
        self._lib.copy.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self._lib.copy.restype = None

        self._lib.fill.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_size_t,
        ]
        self._lib.fill.restype = None

        self._lib.concatenate.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        self._lib.concatenate.restype = None

    # =========================================================================
    # Helper methods
    # =========================================================================

    def _to_c_array(self, data: List[float]) -> Tuple[ctypes.Array, int]:
        """Convert Python list to ctypes array."""
        arr = (ctypes.c_double * len(data))(*data)
        return arr, len(data)

    def _from_c_array(self, c_arr: ctypes.Array, size: int) -> List[float]:
        """Convert ctypes array to Python list."""
        return list(c_arr[:size])

    # =========================================================================
    # Array Creation
    # =========================================================================

    def zeros(self, size: int) -> List[float]:
        """Create array filled with zeros."""
        if self._lib:
            arr = (ctypes.c_double * size)()
            self._lib.zeros(arr, size)
            return list(arr)
        return [0.0] * size

    def ones(self, size: int) -> List[float]:
        """Create array filled with ones."""
        if self._lib:
            arr = (ctypes.c_double * size)()
            self._lib.ones(arr, size)
            return list(arr)
        return [1.0] * size

    def full(self, size: int, value: float) -> List[float]:
        """Create array filled with value."""
        if self._lib:
            arr = (ctypes.c_double * size)()
            self._lib.full(arr, size, value)
            return list(arr)
        return [value] * size

    def arange(self, start: float, stop: float, step: float = 1.0) -> List[float]:
        """Create arange array [start, stop) with step."""
        n = max(0, int((stop - start) / step))
        if self._lib:
            arr = (ctypes.c_double * n)()
            actual_n = self._lib.arange(arr, start, stop, step)
            return list(arr[:actual_n])
        return [start + i * step for i in range(n)]

    def linspace(self, start: float, stop: float, num: int) -> List[float]:
        """Create linspace array with num points from start to stop (inclusive)."""
        if self._lib:
            arr = (ctypes.c_double * num)()
            self._lib.linspace(arr, start, stop, num)
            return list(arr)
        if num == 0:
            return []
        if num == 1:
            return [start]
        step = (stop - start) / (num - 1)
        return [start + i * step for i in range(num)]

    def random_uniform(self, size: int, low: float = 0.0, high: float = 1.0) -> List[float]:
        """Create array with random values from uniform distribution."""
        import random

        if self._lib:
            arr = (ctypes.c_double * size)()
            self._lib.random_uniform(arr, size, low, high)
            return list(arr)
        return [random.uniform(low, high) for _ in range(size)]

    def random_normal(self, size: int, mean: float = 0.0, std: float = 1.0) -> List[float]:
        """Create array with random values from normal distribution."""
        import random

        if self._lib:
            arr = (ctypes.c_double * size)()
            self._lib.random_normal(arr, size, mean, std)
            return list(arr)
        return [random.gauss(mean, std) for _ in range(size)]

    # =========================================================================
    # Element-wise Operations
    # =========================================================================

    def add(self, a: List[float], b: List[float]) -> List[float]:
        """Element-wise addition: a + b."""
        n = len(a)
        if len(b) != n:
            raise ValueError(f"Shape mismatch: {len(a)} vs {len(b)}")

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            b_arr, _ = self._to_c_array(b)
            self._lib.add(out, a_arr, b_arr, n)
            return list(out)
        return [a[i] + b[i] for i in range(n)]

    def subtract(self, a: List[float], b: List[float]) -> List[float]:
        """Element-wise subtraction: a - b."""
        n = len(a)
        if len(b) != n:
            raise ValueError(f"Shape mismatch: {len(a)} vs {len(b)}")

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            b_arr, _ = self._to_c_array(b)
            self._lib.subtract(out, a_arr, b_arr, n)
            return list(out)
        return [a[i] - b[i] for i in range(n)]

    def multiply(self, a: List[float], b: List[float]) -> List[float]:
        """Element-wise multiplication: a * b."""
        n = len(a)
        if len(b) != n:
            raise ValueError(f"Shape mismatch: {len(a)} vs {len(b)}")

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            b_arr, _ = self._to_c_array(b)
            self._lib.multiply(out, a_arr, b_arr, n)
            return list(out)
        return [a[i] * b[i] for i in range(n)]

    def divide(self, a: List[float], b: List[float]) -> List[float]:
        """Element-wise division: a / b."""
        n = len(a)
        if len(b) != n:
            raise ValueError(f"Shape mismatch: {len(a)} vs {len(b)}")

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            b_arr, _ = self._to_c_array(b)
            self._lib.divide(out, a_arr, b_arr, n)
            return list(out)
        return [a[i] / b[i] for i in range(n)]

    def scale(self, a: List[float], scalar: float) -> List[float]:
        """Scale array by scalar: a * scalar."""
        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.scale(out, a_arr, scalar, n)
            return list(out)
        return [x * scalar for x in a]

    def abs(self, a: List[float]) -> List[float]:
        """Element-wise absolute value."""
        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.abs(out, a_arr, n)
            return list(out)
        return [abs(x) for x in a]

    def square(self, a: List[float]) -> List[float]:
        """Element-wise square."""
        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.square(out, a_arr, n)
            return list(out)
        return [x * x for x in a]

    def sqrt(self, a: List[float]) -> List[float]:
        """Element-wise square root."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.sqrt_op(out, a_arr, n)
            return list(out)
        return [math.sqrt(x) for x in a]

    def exp(self, a: List[float]) -> List[float]:
        """Element-wise exponential."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.exp(out, a_arr, n)
            return list(out)
        return [math.exp(x) for x in a]

    def log(self, a: List[float]) -> List[float]:
        """Element-wise natural log."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.log(out, a_arr, n)
            return list(out)
        return [math.log(x) for x in a]

    def cos(self, a: List[float]) -> List[float]:
        """Element-wise cosine."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.cos(out, a_arr, n)
            return list(out)
        return [math.cos(x) for x in a]

    def sin(self, a: List[float]) -> List[float]:
        """Element-wise sine."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.sin(out, a_arr, n)
            return list(out)
        return [math.sin(x) for x in a]

    def power(self, a: List[float], exponent: float) -> List[float]:
        """Element-wise power."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.power(out, a_arr, exponent, n)
            return list(out)
        return [math.pow(x, exponent) for x in a]

    def clamp(self, a: List[float], min_val: float, max_val: float) -> List[float]:
        """Element-wise clamp."""
        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.clamp(out, a_arr, min_val, max_val, n)
            return list(out)
        return [max(min_val, min(max_val, x)) for x in a]

    # =========================================================================
    # Activations
    # =========================================================================

    def relu(self, a: List[float]) -> List[float]:
        """ReLU activation: max(0, x)."""
        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.relu(out, a_arr, n)
            return list(out)
        return [max(0.0, x) for x in a]

    def sigmoid(self, a: List[float]) -> List[float]:
        """Sigmoid activation: 1 / (1 + exp(-x))."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.sigmoid(out, a_arr, n)
            return list(out)
        return [1.0 / (1.0 + math.exp(-x)) for x in a]

    def silu(self, a: List[float]) -> List[float]:
        """SiLU/Swish activation: x * sigmoid(x)."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.silu(out, a_arr, n)
            return list(out)
        return [x / (1.0 + math.exp(-x)) for x in a]

    def gelu(self, a: List[float]) -> List[float]:
        """GELU activation: 0.5 * x * (1 + erf(x / sqrt(2)))."""
        import math

        n = len(a)
        sqrt2inv = 0.7071067811865475

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.gelu(out, a_arr, n)
            return list(out)
        return [0.5 * x * (1.0 + math.erf(x * sqrt2inv)) for x in a]

    def softmax(self, a: List[float]) -> List[float]:
        """Softmax activation."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.softmax(out, a_arr, n)
            return list(out)

        # Python fallback with numerical stability
        max_val = max(a) if a else 0.0
        exp_a = [math.exp(x - max_val) for x in a]
        sum_exp = sum(exp_a)
        if sum_exp == 0:
            return [1.0 / n] * n if n > 0 else []
        return [e / sum_exp for e in exp_a]

    def tanh(self, a: List[float]) -> List[float]:
        """Tanh activation."""
        import math

        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.tanh_op(out, a_arr, n)
            return list(out)
        return [math.tanh(x) for x in a]

    # =========================================================================
    # Reductions
    # =========================================================================

    def sum(self, a: List[float]) -> float:
        """Sum of all elements."""
        n = len(a)
        if n == 0:
            return 0.0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.sum(a_arr, n)
        return sum(a)

    def mean(self, a: List[float]) -> float:
        """Mean of all elements."""
        n = len(a)
        if n == 0:
            return 0.0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.mean(a_arr, n)
        return sum(a) / n

    def std(self, a: List[float]) -> float:
        """Standard deviation."""
        n = len(a)
        if n == 0:
            return 0.0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.std(a_arr, n)

        m = self.mean(a)
        variance = sum((x - m) ** 2 for x in a) / n
        import math

        return math.sqrt(variance)

    def variance(self, a: List[float]) -> float:
        """Variance."""
        n = len(a)
        if n == 0:
            return 0.0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.variance(a_arr, n)

        m = self.mean(a)
        return sum((x - m) ** 2 for x in a) / n

    def max(self, a: List[float]) -> float:
        """Maximum element."""
        n = len(a)
        if n == 0:
            return 0.0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.max(a_arr, n)
        return max(a)

    def min(self, a: List[float]) -> float:
        """Minimum element."""
        n = len(a)
        if n == 0:
            return 0.0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.min(a_arr, n)
        return min(a)

    def argmax(self, a: List[float]) -> int:
        """Index of maximum element."""
        n = len(a)
        if n == 0:
            return 0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.argmax(a_arr, n)
        return a.index(max(a))

    def argmin(self, a: List[float]) -> int:
        """Index of minimum element."""
        n = len(a)
        if n == 0:
            return 0

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            return self._lib.argmin(a_arr, n)
        return a.index(min(a))

    # =========================================================================
    # Matrix Operations
    # =========================================================================

    def matmul(
        self, A: List[float], B: List[float], shape_a: Tuple[int, int], shape_b: Tuple[int, int]
    ) -> List[float]:
        """
        Matrix multiplication C = A × B.

        Args:
            A: Matrix A (flattened, row-major)
            B: Matrix B (flattened, row-major)
            shape_a: Shape of A (m, k)
            shape_b: Shape of B (k, n)

        Returns:
            Matrix C (flattened, row-major), shape (m, n)
        """
        m, k = shape_a
        k2, n = shape_b

        if k != k2:
            raise ValueError(f"Shape mismatch: A has {k} cols, B has {k2} rows")

        out_size = m * n

        if self._lib:
            out = (ctypes.c_double * out_size)()
            a_arr, _ = self._to_c_array(A)
            b_arr, _ = self._to_c_array(B)
            self._lib.matmul(out, a_arr, b_arr, m, k, n)
            return list(out)

        # Python fallback
        out = [0.0] * out_size
        for i in range(m):
            for j in range(n):
                s = 0.0
                for l_idx in range(k):
                    s += A[i * k + l_idx] * B[l_idx * n + j]
                out[i * n + j] = s
        return out

    def outer(self, a: List[float], b: List[float]) -> List[float]:
        """Outer product: out = a ⊗ b."""
        n, m = len(a), len(b)
        out_size = n * m

        if self._lib:
            out = (ctypes.c_double * out_size)()
            a_arr, _ = self._to_c_array(a)
            b_arr, _ = self._to_c_array(b)
            self._lib.outer(out, a_arr, b_arr, n, m)
            return list(out)

        # Python fallback
        out = [0.0] * out_size
        for i in range(n):
            for j in range(m):
                out[i * m + j] = a[i] * b[j]
        return out

    def transpose(self, a: List[float], shape: Tuple[int, int]) -> List[float]:
        """Transpose matrix."""
        rows, cols = shape
        out_size = rows * cols

        if self._lib:
            out = (ctypes.c_double * out_size)()
            a_arr, _ = self._to_c_array(a)
            self._lib.transpose(out, a_arr, rows, cols)
            return list(out)

        # Python fallback
        out = [0.0] * out_size
        for i in range(rows):
            for j in range(cols):
                out[j * rows + i] = a[i * cols + j]
        return out

    def dot(self, a: List[float], b: List[float]) -> float:
        """Dot product of two vectors."""
        n = len(a)
        if len(b) != n:
            raise ValueError(f"Shape mismatch: {len(a)} vs {len(b)}")

        if self._lib:
            a_arr, _ = self._to_c_array(a)
            b_arr, _ = self._to_c_array(b)
            return self._lib.dot(a_arr, b_arr, n)
        return sum(a[i] * b[i] for i in range(n))

    # =========================================================================
    # Copy and Fill
    # =========================================================================

    def copy(self, a: List[float]) -> List[float]:
        """Copy array."""
        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.copy(out, a_arr, n)
            return list(out)
        return a.copy()

    def fill(self, a: List[float], value: float) -> List[float]:
        """Fill array with value (in-place copy)."""
        n = len(a)

        if self._lib:
            out = (ctypes.c_double * n)()
            a_arr, _ = self._to_c_array(a)
            self._lib.fill(out, value, n)
            return list(out)
        return [value] * n

    def concatenate(self, a: List[float], b: List[float]) -> List[float]:
        """Concatenate two arrays."""
        n, m = len(a), len(b)
        out_size = n + m

        if self._lib:
            out = (ctypes.c_double * out_size)()
            a_arr, _ = self._to_c_array(a)
            b_arr, _ = self._to_c_array(b)
            self._lib.concatenate(out, a_arr, b_arr, n, m)
            return list(out)
        return a + b


# Global instance
_cpp_array_ops: Optional[CppArrayOps] = None


def get_cpp_array_ops() -> CppArrayOps:
    """Get global CppArrayOps instance."""
    global _cpp_array_ops
    if _cpp_array_ops is None:
        _cpp_array_ops = CppArrayOps()
    return _cpp_array_ops


# Convenience functions
cpp_array_ops = get_cpp_array_ops()

# Module-level convenience functions
zeros = cpp_array_ops.zeros
ones = cpp_array_ops.ones
full = cpp_array_ops.full
arange = cpp_array_ops.arange
linspace = cpp_array_ops.linspace
random_uniform = cpp_array_ops.random_uniform
random_normal = cpp_array_ops.random_normal

add = cpp_array_ops.add
subtract = cpp_array_ops.subtract
multiply = cpp_array_ops.multiply
divide = cpp_array_ops.divide
scale = cpp_array_ops.scale
abs_op = cpp_array_ops.abs
square = cpp_array_ops.square
sqrt = cpp_array_ops.sqrt
exp = cpp_array_ops.exp
log = cpp_array_ops.log
cos = cpp_array_ops.cos
sin = cpp_array_ops.sin
power = cpp_array_ops.power
clamp = cpp_array_ops.clamp

relu = cpp_array_ops.relu
sigmoid = cpp_array_ops.sigmoid
silu = cpp_array_ops.silu
gelu = cpp_array_ops.gelu
softmax = cpp_array_ops.softmax
tanh = cpp_array_ops.tanh

sum_op = cpp_array_ops.sum
mean = cpp_array_ops.mean
std = cpp_array_ops.std
variance = cpp_array_ops.variance
max_op = cpp_array_ops.max
min_op = cpp_array_ops.min
argmax = cpp_array_ops.argmax
argmin = cpp_array_ops.argmin

matmul = cpp_array_ops.matmul
outer = cpp_array_ops.outer
transpose = cpp_array_ops.transpose
dot = cpp_array_ops.dot

copy = cpp_array_ops.copy
fill = cpp_array_ops.fill
concatenate = cpp_array_ops.concatenate


__all__ = [
    "CppArrayOps",
    "get_cpp_array_ops",
    "cpp_array_ops",
    # Array creation
    "zeros",
    "ones",
    "full",
    "arange",
    "linspace",
    "random_uniform",
    "random_normal",
    # Element-wise operations
    "add",
    "subtract",
    "multiply",
    "divide",
    "scale",
    "abs_op",
    "square",
    "sqrt",
    "exp",
    "log",
    "cos",
    "sin",
    "power",
    "clamp",
    # Activations
    "relu",
    "sigmoid",
    "silu",
    "gelu",
    "softmax",
    "tanh",
    # Reductions
    "sum_op",
    "mean",
    "std",
    "variance",
    "max_op",
    "min_op",
    "argmax",
    "argmin",
    # Matrix operations
    "matmul",
    "outer",
    "transpose",
    "dot",
    # Copy and fill
    "copy",
    "fill",
    "concatenate",
]
