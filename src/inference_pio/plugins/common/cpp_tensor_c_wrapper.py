#!/usr/bin/env python
"""
Python Wrapper for C++ Tensor Operations (C-ABI Version).

This wrapper uses C-compatible ABI functions that properly allocate
and return memory that can be safely accessed from Python.
"""

import ctypes
import os
from typing import List, Optional

# Type alias
ArrayLike = List[float]


class CppTensorOpsCABI:
    """C-ABI compatible C++ tensor operations wrapper."""

    def __init__(self):
        """Initialize wrapper."""
        dll_path = os.path.join(os.path.dirname(__file__), "cpp_tensor_ops_c.dll")

        self.lib = None
        self.available = False

        if os.path.exists(dll_path):
            try:
                self.lib = ctypes.CDLL(dll_path)
                self._setup_signatures()
                self.available = True
                print(f"[CppTensorOpsCABI] DLL loaded successfully: {dll_path}")
            except Exception as e:
                print(f"[CppTensorOpsCABI] Failed to load DLL: {e}")
        else:
            print(f"[CppTensorOpsCABI] DLL not found: {dll_path}")

    def _setup_signatures(self):
        """Setup ctypes function signatures for C-ABI functions."""
        if self.lib is None:
            return

        # tensor_free
        self.lib.tensor_free.argtypes = [ctypes.c_void_p]
        self.lib.tensor_free.restype = None

        # cpp_tensor_zeros
        self.lib.cpp_tensor_zeros.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),  # double**
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_zeros.restype = ctypes.c_int

        # cpp_tensor_ones
        self.lib.cpp_tensor_ones.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cpp_tensor_ones.restype = ctypes.c_int

        # cpp_tensor_full
        self.lib.cpp_tensor_full.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_double,
        ]
        self.lib.cpp_tensor_full.restype = ctypes.c_int

        # cpp_tensor_softmax
        self.lib.cpp_tensor_softmax.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),  # double** result
            ctypes.POINTER(ctypes.c_double),  # const double* input
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_softmax.restype = ctypes.c_int

        # cpp_tensor_silu
        self.lib.cpp_tensor_silu.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_silu.restype = ctypes.c_int

        # cpp_tensor_gelu
        self.lib.cpp_tensor_gelu.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_gelu.restype = ctypes.c_int

        # cpp_tensor_relu
        self.lib.cpp_tensor_relu.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_relu.restype = ctypes.c_int

        # cpp_tensor_sigmoid
        self.lib.cpp_tensor_sigmoid.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_sigmoid.restype = ctypes.c_int

        # cpp_tensor_add
        self.lib.cpp_tensor_add.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_add.restype = ctypes.c_int

        # cpp_tensor_scale
        self.lib.cpp_tensor_scale.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_size_t,
        ]
        self.lib.cpp_tensor_scale.restype = ctypes.c_int

        # cpp_tensor_sum
        self.lib.cpp_tensor_sum.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self.lib.cpp_tensor_sum.restype = ctypes.c_double

        # cpp_tensor_mean
        self.lib.cpp_tensor_mean.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self.lib.cpp_tensor_mean.restype = ctypes.c_double

        # cpp_tensor_max
        self.lib.cpp_tensor_max.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self.lib.cpp_tensor_max.restype = ctypes.c_double

        # cpp_tensor_min
        self.lib.cpp_tensor_min.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self.lib.cpp_tensor_min.restype = ctypes.c_double

        # cpp_tensor_rmsnorm
        self.lib.cpp_tensor_rmsnorm.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),  # double** result
            ctypes.POINTER(ctypes.c_double),  # const double* input
            ctypes.POINTER(ctypes.c_double),  # const double* weight
            ctypes.c_size_t,
            ctypes.c_double,
        ]
        self.lib.cpp_tensor_rmsnorm.restype = ctypes.c_int

        # get_cpp_tensor_ops_version
        self.lib.get_cpp_tensor_ops_version.argtypes = []
        self.lib.get_cpp_tensor_ops_version.restype = ctypes.c_char_p

        # get_parallel_threshold
        self.lib.get_parallel_threshold.argtypes = []
        self.lib.get_parallel_threshold.restype = ctypes.c_int

    def _to_c_array(self, data: ArrayLike) -> ctypes.Array:
        """Convert Python list to ctypes array."""
        size = len(data)
        c_array = (ctypes.c_double * size)(*data)
        return c_array

    def _from_c_pointer(self, ptr: ctypes.c_void_p, size: int) -> List[float]:
        """Convert C pointer to Python list."""
        c_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_double))
        return [c_ptr[i] for i in range(size)]

    def _free_c_pointer(self, ptr: ctypes.c_void_p):
        """Free C allocated memory."""
        if ptr and self.lib:
            self.lib.tensor_free(ptr)

    def version(self) -> str:
        """Get library version."""
        if self.lib:
            return self.lib.get_cpp_tensor_ops_version().decode("utf-8")
        return "N/A"

    def zeros(self, size: int) -> List[float]:
        """Create tensor filled with zeros."""
        if not self.available or size <= 0:
            return [0.0] * size

        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_zeros(ctypes.byref(result_ptr), size)

        if ret != 0 or not result_ptr:
            return [0.0] * size

        result = self._from_c_pointer(result_ptr, size)
        self._free_c_pointer(result_ptr)
        return result

    def ones(self, size: int) -> List[float]:
        """Create tensor filled with ones."""
        if not self.available or size <= 0:
            return [1.0] * size

        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_ones(ctypes.byref(result_ptr), size)

        if ret != 0 or not result_ptr:
            return [1.0] * size

        result = self._from_c_pointer(result_ptr, size)
        self._free_c_pointer(result_ptr)
        return result

    def full(self, size: int, value: float) -> List[float]:
        """Create tensor filled with constant value."""
        if not self.available or size <= 0:
            return [value] * size

        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_full(ctypes.byref(result_ptr), size, value)

        if ret != 0 or not result_ptr:
            return [value] * size

        result = self._from_c_pointer(result_ptr, size)
        self._free_c_pointer(result_ptr)
        return result

    def softmax(self, x: ArrayLike) -> List[float]:
        """Numerically stable softmax."""
        if not self.available or not x:
            # Python fallback
            if not x:
                return []
            import math

            max_val = max(x)
            exp_x = [math.exp(v - max_val) for v in x]
            sum_exp = sum(exp_x)
            return [e / sum_exp for e in exp_x]

        c_input = self._to_c_array(x)
        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_softmax(ctypes.byref(result_ptr), c_input, len(x))

        if ret != 0 or not result_ptr:
            return x

        result = self._from_c_pointer(result_ptr, len(x))
        self._free_c_pointer(result_ptr)
        return result

    def silu(self, x: ArrayLike) -> List[float]:
        """SiLU (Swish) activation."""
        if not self.available or not x:
            return x

        c_input = self._to_c_array(x)
        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_silu(ctypes.byref(result_ptr), c_input, len(x))

        if ret != 0 or not result_ptr:
            return x

        result = self._from_c_pointer(result_ptr, len(x))
        self._free_c_pointer(result_ptr)
        return result

    def gelu(self, x: ArrayLike) -> List[float]:
        """GELU activation."""
        if not self.available or not x:
            return x

        c_input = self._to_c_array(x)
        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_gelu(ctypes.byref(result_ptr), c_input, len(x))

        if ret != 0 or not result_ptr:
            return x

        result = self._from_c_pointer(result_ptr, len(x))
        self._free_c_pointer(result_ptr)
        return result

    def relu(self, x: ArrayLike) -> List[float]:
        """ReLU activation."""
        if not self.available or not x:
            return [max(0.0, v) for v in x]

        c_input = self._to_c_array(x)
        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_relu(ctypes.byref(result_ptr), c_input, len(x))

        if ret != 0 or not result_ptr:
            return [max(0.0, v) for v in x]

        result = self._from_c_pointer(result_ptr, len(x))
        self._free_c_pointer(result_ptr)
        return result

    def sigmoid(self, x: ArrayLike) -> List[float]:
        """Sigmoid activation."""
        if not self.available or not x:
            import math

            return [1.0 / (1.0 + math.exp(-v)) for v in x]

        c_input = self._to_c_array(x)
        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_sigmoid(ctypes.byref(result_ptr), c_input, len(x))

        if ret != 0 or not result_ptr:
            import math

            return [1.0 / (1.0 + math.exp(-v)) for v in x]

        result = self._from_c_pointer(result_ptr, len(x))
        self._free_c_pointer(result_ptr)
        return result

    def add(self, a: ArrayLike, b: ArrayLike) -> List[float]:
        """Element-wise addition."""
        if not self.available or not a or not b or len(a) != len(b):
            return [x + y for x, y in zip(a, b)]

        c_a = self._to_c_array(a)
        c_b = self._to_c_array(b)
        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_add(ctypes.byref(result_ptr), c_a, c_b, len(a))

        if ret != 0 or not result_ptr:
            return [x + y for x, y in zip(a, b)]

        result = self._from_c_pointer(result_ptr, len(a))
        self._free_c_pointer(result_ptr)
        return result

    def scale(self, a: ArrayLike, scalar: float) -> List[float]:
        """Scalar multiplication."""
        if not self.available or not a:
            return [x * scalar for x in a]

        c_a = self._to_c_array(a)
        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_scale(ctypes.byref(result_ptr), c_a, scalar, len(a))

        if ret != 0 or not result_ptr:
            return [x * scalar for x in a]

        result = self._from_c_pointer(result_ptr, len(a))
        self._free_c_pointer(result_ptr)
        return result

    def sum(self, x: ArrayLike) -> float:
        """Sum of all elements."""
        if not self.available or not x:
            return sum(x)

        c_x = self._to_c_array(x)
        return self.lib.cpp_tensor_sum(c_x, len(x))

    def mean(self, x: ArrayLike) -> float:
        """Mean of all elements."""
        if not self.available or not x:
            return sum(x) / len(x) if x else 0.0

        c_x = self._to_c_array(x)
        return self.lib.cpp_tensor_mean(c_x, len(x))

    def max(self, x: ArrayLike) -> float:
        """Maximum value."""
        if not self.available or not x:
            return max(x) if x else 0.0

        c_x = self._to_c_array(x)
        return self.lib.cpp_tensor_max(c_x, len(x))

    def min(self, x: ArrayLike) -> float:
        """Minimum value."""
        if not self.available or not x:
            return min(x) if x else 0.0

        c_x = self._to_c_array(x)
        return self.lib.cpp_tensor_min(c_x, len(x))

    def rmsnorm(
        self, x: ArrayLike, weight: Optional[ArrayLike] = None, eps: float = 1e-6
    ) -> List[float]:
        """RMS Normalization."""
        if not self.available or not x:
            # Python fallback
            import math

            n = len(x)
            if n == 0:
                return []
            rms = math.sqrt(sum(v**2 for v in x) / n + eps)
            result = []
            for i, val in enumerate(x):
                w = weight[i] if weight and i < len(weight) else 1.0
                result.append(val / rms * w)
            return result

        c_x = self._to_c_array(x)

        if weight is None:
            weight_ptr = None
        else:
            c_weight = self._to_c_array(weight)
            weight_ptr = c_weight

        result_ptr = ctypes.c_void_p()
        ret = self.lib.cpp_tensor_rmsnorm(ctypes.byref(result_ptr), c_x, weight_ptr, len(x), eps)

        if ret != 0 or not result_ptr:
            import math

            n = len(x)
            rms = math.sqrt(sum(v**2 for v in x) / n + eps)
            result = []
            for i, val in enumerate(x):
                w = weight[i] if weight and i < len(weight) else 1.0
                result.append(val / rms * w)
            return result

        result = self._from_c_pointer(result_ptr, len(x))
        self._free_c_pointer(result_ptr)
        return result


# Singleton instance
cpp_tensor_ops_c = CppTensorOpsCABI()


# Module-level convenience functions
def zeros(size: int) -> List[float]:
    return cpp_tensor_ops_c.zeros(size)


def ones(size: int) -> List[float]:
    return cpp_tensor_ops_c.ones(size)


def full(size: int, value: float) -> List[float]:
    return cpp_tensor_ops_c.full(size, value)


def softmax(x: ArrayLike) -> List[float]:
    return cpp_tensor_ops_c.softmax(x)


def silu(x: ArrayLike) -> List[float]:
    return cpp_tensor_ops_c.silu(x)


def gelu(x: ArrayLike) -> List[float]:
    return cpp_tensor_ops_c.gelu(x)


def relu(x: ArrayLike) -> List[float]:
    return cpp_tensor_ops_c.relu(x)


def sigmoid(x: ArrayLike) -> List[float]:
    return cpp_tensor_ops_c.sigmoid(x)


def add(a: ArrayLike, b: ArrayLike) -> List[float]:
    return cpp_tensor_ops_c.add(a, b)


def scale(a: ArrayLike, scalar: float) -> List[float]:
    return cpp_tensor_ops_c.scale(a, scalar)


def sum(x: ArrayLike) -> float:
    return cpp_tensor_ops_c.sum(x)


def mean(x: ArrayLike) -> float:
    return cpp_tensor_ops_c.mean(x)


def max(x: ArrayLike) -> float:
    return cpp_tensor_ops_c.max(x)


def min(x: ArrayLike) -> float:
    return cpp_tensor_ops_c.min(x)


def rmsnorm(x: ArrayLike, weight: Optional[ArrayLike] = None, eps: float = 1e-6) -> List[float]:
    return cpp_tensor_ops_c.rmsnorm(x, weight, eps)


__all__ = [
    "CppTensorOpsCABI",
    "cpp_tensor_ops_c",
    "zeros",
    "ones",
    "full",
    "softmax",
    "silu",
    "gelu",
    "relu",
    "sigmoid",
    "add",
    "scale",
    "sum",
    "mean",
    "max",
    "min",
    "rmsnorm",
]
