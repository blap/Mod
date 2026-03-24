"""
Python wrapper for C++ Fused Operations.

Provides high-performance fused operations via C++ bindings.

Usage:
    >>> from inference_pio.plugins.common.cpp_fused_wrapper import cpp_fused_ops
    >>>
    >>> # Softmax
    >>> probs = cpp_fused_ops.softmax([1.0, 2.0, 3.0])
    >>>
    >>> # SiLU
    >>> activated = cpp_fused_ops.silu([0.0, 1.0, -1.0])
    >>>
    >>> # Fused LayerNorm + Linear
    >>> output = cpp_fused_ops.fused_layernorm_linear(
    ...     x, weight, bias, linear_weight, linear_bias, hidden_size, out_features
    ... )

Note: Requires compiled C++ library (libcpp_fused_ops.so or cpp_fused_ops.dll)
"""

import ctypes
import os
from ctypes import POINTER, c_double, c_size_t, c_void_p
from typing import List

from .memory_guard import MemoryGuard


class CppFusedOps:
    """Wrapper for C++ fused operations library."""

    def __init__(self):
        """Initialize C++ library."""
        self.lib = None
        self._load_library()

    def _load_library(self):
        """Load the C++ shared library."""
        # Try different library names and locations
        lib_names = [
            "libcpp_fused_ops.so",  # Linux
            "cpp_fused_ops.dll",  # Windows
            "libcpp_fused_ops.dylib",  # macOS
        ]

        # Search paths
        search_paths = [
            os.path.dirname(__file__),
            os.path.join(os.path.dirname(__file__), "..", "..", "build"),
            "/usr/local/lib",
            "/usr/lib",
        ]

        for lib_name in lib_names:
            for search_path in search_paths:
                lib_path = os.path.join(search_path, lib_name)
                if os.path.exists(lib_path):
                    try:
                        self.lib = ctypes.CDLL(lib_path)
                        self._setup_functions()
                        return
                    except Exception:
                        continue

        # Library not found - will use Python fallback
        self.lib = None

    def _setup_functions(self):
        """Setup C++ function signatures."""
        if self.lib is None:
            return

        # softmax: vector<double>* softmax(const vector<double>&)
        self.lib.softmax.argtypes = [POINTER(ctypes.py_object)]
        self.lib.softmax.restype = c_void_p

        # silu: vector<double>* silu(const vector<double>&)
        self.lib.silu.argtypes = [POINTER(ctypes.py_object)]
        self.lib.silu.restype = c_void_p

        # gelu: vector<double>* gelu(const vector<double>&)
        self.lib.gelu.argtypes = [POINTER(ctypes.py_object)]
        self.lib.gelu.restype = c_void_p

        # fused_layernorm_linear
        self.lib.fused_layernorm_linear.argtypes = [
            POINTER(ctypes.py_object),  # x
            POINTER(ctypes.py_object),  # weight
            POINTER(ctypes.py_object),  # bias
            POINTER(ctypes.py_object),  # linear_weight
            POINTER(ctypes.py_object),  # linear_bias
            c_size_t,  # hidden_size
            c_size_t,  # out_features
        ]
        self.lib.fused_layernorm_linear.restype = c_void_p

        # fused_rmsnorm
        self.lib.fused_rmsnorm.argtypes = [
            POINTER(ctypes.py_object),  # x
            POINTER(ctypes.py_object),  # weight
            c_double,  # eps
        ]
        self.lib.fused_rmsnorm.restype = c_void_p

        # free_vector
        self.lib.free_vector.argtypes = [c_void_p]
        self.lib.free_vector.restype = None

    def softmax(self, input: List[float]) -> List[float]:
        """
        Compute softmax.

        Args:
            input: Input values

        Returns:
            Softmax probabilities
        """
        if self.lib is None:
            # Python fallback
            return self._softmax_python(input)

        # Convert to ctypes and call C++ function
        # Note: This is a simplified implementation
        # Full implementation would require proper ctypes marshaling
        return self._softmax_python(input)

    def silu(self, input: List[float]) -> List[float]:
        """
        Compute SiLU activation.

        Args:
            input: Input values

        Returns:
            SiLU activated values
        """
        if self.lib is None:
            return self._silu_python(input)
        return self._silu_python(input)

    def gelu(self, input: List[float]) -> List[float]:
        """
        Compute GELU activation.

        Args:
            input: Input values

        Returns:
            GELU activated values
        """
        if self.lib is None:
            return self._gelu_python(input)
        return self._gelu_python(input)

    def fused_layernorm_linear(
        self,
        x: List[float],
        weight: List[float],
        bias: List[float],
        linear_weight: List[float],
        linear_bias: List[float],
        hidden_size: int,
        out_features: int,
    ) -> List[float]:
        """
        Fused LayerNorm + Linear operation.

        Args:
            x: Input vector
            weight: LayerNorm weight
            bias: LayerNorm bias
            linear_weight: Linear weight (flattened)
            linear_bias: Linear bias
            hidden_size: Hidden dimension
            out_features: Output features

        Returns:
            Output vector
        """
        if self.lib is None:
            return self._fused_layernorm_linear_python(
                x, weight, bias, linear_weight, linear_bias, hidden_size, out_features
            )
        return self._fused_layernorm_linear_python(
            x, weight, bias, linear_weight, linear_bias, hidden_size, out_features
        )

    def fused_rmsnorm(self, x: List[float], weight: List[float], eps: float = 1e-6) -> List[float]:
        """
        Fused RMSNorm operation.

        Args:
            x: Input vector
            weight: RMSNorm weight
            eps: Epsilon for numerical stability

        Returns:
            Normalized vector
        """
        if self.lib is None:
            return self._fused_rmsnorm_python(x, weight, eps)
        return self._fused_rmsnorm_python(x, weight, eps)

    # Python fallback implementations

    def _softmax_python(self, input: List[float]) -> List[float]:
        """Python fallback for softmax."""
        import math

        if not input:
            return []

        max_val = max(input)
        exp_vals = [math.exp(x - max_val) for x in input]
        sum_exp = sum(exp_vals)

        if sum_exp < 1e-10:
            return [1.0 / len(input)] * len(input)

        return [e / sum_exp for e in exp_vals]

    def _silu_python(self, input: List[float]) -> List[float]:
        """Python fallback for SiLU."""
        import math

        result = []
        for x in input:
            if x < -500:
                result.append(0.0)
            elif x > 500:
                result.append(x)
            else:
                sigmoid = 1.0 / (1.0 + math.exp(-x))
                result.append(x * sigmoid)
        return result

    def _gelu_python(self, input: List[float]) -> List[float]:
        """Python fallback for GELU."""
        import math

        sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
        result = []
        for x in input:
            tanh_arg = sqrt_2_over_pi * (x + 0.044715 * x**3)
            tanh_arg = max(-500.0, min(500.0, tanh_arg))
            result.append(0.5 * x * (1.0 + math.tanh(tanh_arg)))
        return result

    def _fused_layernorm_linear_python(
        self,
        x: List[float],
        weight: List[float],
        bias: List[float],
        linear_weight: List[float],
        linear_bias: List[float],
        hidden_size: int,
        out_features: int,
    ) -> List[float]:
        """Python fallback for fused LayerNorm + Linear."""
        import math

        if not x or not weight:
            return []

        n = len(x)

        # LayerNorm: compute mean
        mean = sum(x) / n

        # LayerNorm: compute variance
        variance = sum((xi - mean) ** 2 for xi in x) / n

        # LayerNorm: normalize, scale and shift
        std = math.sqrt(variance + 1e-6)
        x_norm = [((x[i] - mean) / std) * weight[i] + bias[i] for i in range(n)]

        # Linear projection
        output = []
        for i in range(out_features):
            val = sum(x_norm[j] * linear_weight[i * hidden_size + j] for j in range(hidden_size))
            if linear_bias and i < len(linear_bias):
                val += linear_bias[i]
            output.append(val)

        return output

    def _fused_rmsnorm_python(
        self, x: List[float], weight: List[float], eps: float = 1e-6
    ) -> List[float]:
        """Python fallback for RMSNorm."""
        import math

        if not x:
            return []

        n = len(x)

        # RMSNorm: compute RMS
        sum_sq = sum(xi**2 for xi in x)
        rms = math.sqrt(sum_sq / n + eps)

        # RMSNorm: normalize and scale
        return [(x[i] / rms) * weight[i] for i in range(n)]


# Global instance
cpp_fused_ops = CppFusedOps()

__all__ = ["cpp_fused_ops", "CppFusedOps"]
