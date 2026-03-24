"""
Python Wrapper for C++ Tensor Operations.

Zero dependencies - pure C++ backend with Python interface.
Provides drop-in replacement for NumPy and Tensor operations.

Example:
    >>> from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import cpp_tensor_ops
    >>>
    >>> # Create tensors
    >>> zeros = cpp_tensor_ops.zeros(10)
    >>> ones = cpp_tensor_ops.ones(10)
    >>>
    >>> # Element-wise operations
    >>> result = cpp_tensor_ops.add([1, 2, 3], [4, 5, 6])
    >>>
    >>> # Activations
    >>> probs = cpp_tensor_ops.softmax([1.0, 2.0, 3.0])
    >>> activated = cpp_tensor_ops.silu([1.0, -1.0, 0.0])
    >>>
    >>> # Reductions
    >>> total = cpp_tensor_ops.sum([1, 2, 3, 4, 5])
    >>> average = cpp_tensor_ops.mean([1, 2, 3, 4, 5])
"""

import ctypes
import math
import os
from typing import List, Optional, Tuple, Union

# Type alias for array-like input
ArrayLike = Union[List[float], Tuple[float, ...]]


class CppTensorOps:
    """
    C++ tensor operations wrapper.

    Provides high-performance tensor operations implemented in pure C++.
    Falls back to Python implementations if C++ library is unavailable.

    Attributes:
        available: True if C++ library is loaded successfully
        lib: ctypes library handle
    """

    # Safe references to builtins (in case they're overwritten)
    _py_max = staticmethod(max)
    _py_min = staticmethod(min)
    _py_sum = staticmethod(sum)

    def __init__(self):
        """Initialize C++ tensor operations wrapper."""
        # Determine library name based on platform
        # CORREÇÃO: Usar ABI C (cpp_tensor_ops_c.dll) em vez de C++ (cpp_tensor_ops.dll)
        # para evitar erro de exceção C++ não tratada (OSError: [WinError -529697949])
        if os.name == "nt":
            lib_name = "cpp_tensor_ops_c.dll"  # ABI C - CORREÇÃO
        else:
            lib_name = "libcpp_tensor_ops_c.so"

        # Try to load library from multiple locations
        lib_paths = [
            os.path.join(os.path.dirname(__file__), lib_name),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "common", lib_name),
            os.path.join(os.path.dirname(__file__), "cpp_tensor_ops.dll"),  # Fallback para C++
            lib_name,  # Try system path
        ]

        self.lib = None
        self.available = False

        # Pre-load VC++ runtime dependencies on Windows
        if os.name == "nt":
            try:
                # Add DLL directory for Python 3.8+
                dll_dir = os.path.dirname(__file__)
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(dll_dir)

                # Add to PATH for older Python and dependency resolution
                os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")

                # Try loading VC++ runtime explicitly
                for runtime_dll in [
                    "vcruntime140.dll",
                    "msvcp140.dll",
                    "concrt140.dll",
                    "vcomp140.dll",
                ]:
                    try:
                        ctypes.CDLL(runtime_dll)
                    except OSError:
                        pass  # May already be loaded or not needed
            except Exception:
                pass  # Continue anyway

        for lib_path in lib_paths:
            if os.path.exists(lib_path):
                try:
                    self.lib = ctypes.CDLL(
                        lib_path, winmode=ctypes.RTLD_GLOBAL if os.name == "nt" else 0
                    )
                    self._setup_signatures()
                    # Verify ABI compatibility with a simple test
                    if self._verify_abi():
                        self.available = True
                        break
                    else:
                        # ABI checks failed - reset and try next path
                        self.lib = None
                except (OSError, AttributeError) as e:
                    # DLL doesn't have all functions - continue to next path
                    print(f"[CppTensorOps] DLL {lib_path} incomplete: {e}")
                    continue

        if not self.available:
            print(
                "[CppTensorOps] C++ library not found or ABI incompatible - using Python fallbacks"
            )

    def _verify_abi(self) -> bool:
        """
        Verify C++ library ABI compatibility.

        Tests a simple function to ensure the DLL doesn't throw C++ exceptions.
        Returns True if the library is ABI compatible, False otherwise.
        """
        if self.lib is None:
            return False

        try:
            # Test tensor_zeros with a small size
            # CORREÇÃO: Usar float em vez de double para compatibilidade com ABI C
            ptr = self.lib.tensor_zeros(5)
            if ptr is None:
                return False

            # Verify the values are correct (usando float)
            for i in range(5):
                if ptr[i] != 0.0:
                    return False

            # Note: We don't free the pointer here because the memory is managed
            # by the C++ library. Attempting to free it with GlobalFree causes
            # segmentation faults as the memory may have been allocated with new/malloc.
            # The C++ library should handle its own memory management.

            return True
        except Exception as e:
            # C++ exception or ABI mismatch
            print(f"[CppTensorOps] ABI check failed: {e}")
            return False

    def _setup_signatures(self):
        """Setup ctypes function signatures."""
        if self.lib is None:
            return

        # ====================================================================
        # TENSOR CREATION - Usando float (compatível com CommonTensor)
        # ====================================================================

        # tensor_zeros (optional - may not exist in simple C DLL)
        if hasattr(self.lib, 'tensor_zeros'):
            self.lib.tensor_zeros.argtypes = [ctypes.c_size_t]
            self.lib.tensor_zeros.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_ones (optional)
        if hasattr(self.lib, 'tensor_ones'):
            self.lib.tensor_ones.argtypes = [ctypes.c_size_t]
            self.lib.tensor_ones.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_full (optional)
        if hasattr(self.lib, 'tensor_full'):
            self.lib.tensor_full.argtypes = [ctypes.c_size_t, ctypes.c_float]
            self.lib.tensor_full.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_arange (optional)
        if hasattr(self.lib, 'tensor_arange'):
            self.lib.tensor_arange.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
            self.lib.tensor_arange.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_linspace (optional)
        if hasattr(self.lib, 'tensor_linspace'):
            self.lib.tensor_linspace.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_size_t]
            self.lib.tensor_linspace.restype = ctypes.POINTER(ctypes.c_float)

        # ====================================================================
        # ELEMENT-WISE OPERATIONS - Usando float (compatível com CommonTensor)
        # ====================================================================

        # tensor_add (optional)
        if hasattr(self.lib, 'tensor_add'):
            self.lib.tensor_add.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            self.lib.tensor_add.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_subtract (optional)
        if hasattr(self.lib, 'tensor_subtract'):
            self.lib.tensor_subtract.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            self.lib.tensor_subtract.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_multiply (optional)
        if hasattr(self.lib, 'tensor_multiply'):
            self.lib.tensor_multiply.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            self.lib.tensor_multiply.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_divide
        self.lib.tensor_divide.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self.lib.tensor_divide.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_scale
        self.lib.tensor_scale.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_size_t,
        ]
        self.lib.tensor_scale.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_shift
        self.lib.tensor_shift.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_size_t,
        ]
        self.lib.tensor_shift.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_abs
        self.lib.tensor_abs.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_abs.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_negate
        self.lib.tensor_negate.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_negate.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_clip
        self.lib.tensor_clip.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_size_t,
        ]
        self.lib.tensor_clip.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_minimum
        self.lib.tensor_minimum.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self.lib.tensor_minimum.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_maximum
        self.lib.tensor_maximum.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self.lib.tensor_maximum.restype = ctypes.POINTER(ctypes.c_float)

        # ====================================================================
        # ACTIVATION FUNCTIONS - Usando float (compatível com CommonTensor)
        # ====================================================================

        # tensor_relu
        self.lib.tensor_relu.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_relu.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_sigmoid
        self.lib.tensor_sigmoid.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_sigmoid.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_silu
        self.lib.tensor_silu.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_silu.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_gelu
        self.lib.tensor_gelu.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_gelu.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_softmax
        self.lib.tensor_softmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_softmax.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_leaky_relu
        self.lib.tensor_leaky_relu.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_size_t,
        ]
        self.lib.tensor_leaky_relu.restype = ctypes.POINTER(ctypes.c_float)

        # ====================================================================
        # REDUCTION OPERATIONS - Usando float (compatível com CommonTensor)
        # ====================================================================

        # tensor_sum
        self.lib.tensor_sum.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_sum.restype = ctypes.c_float

        # tensor_mean
        self.lib.tensor_mean.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_mean.restype = ctypes.c_float

        # tensor_std
        self.lib.tensor_std.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_std.restype = ctypes.c_float

        # tensor_min
        self.lib.tensor_min.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_min.restype = ctypes.c_float

        # tensor_max
        self.lib.tensor_max.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_max.restype = ctypes.c_float

        # tensor_argmax
        self.lib.tensor_argmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_argmax.restype = ctypes.c_size_t

        # tensor_argmin
        self.lib.tensor_argmin.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tensor_argmin.restype = ctypes.c_size_t

        # ====================================================================
        # NORMALIZATION - Usando float (compatível com CommonTensor)
        # ====================================================================

        # tensor_layernorm
        self.lib.tensor_layernorm.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        self.lib.tensor_layernorm.restype = ctypes.POINTER(ctypes.c_float)

        # tensor_rmsnorm
        self.lib.tensor_rmsnorm.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        self.lib.tensor_rmsnorm.restype = ctypes.POINTER(ctypes.c_float)

        # ====================================================================
        # FUSED OPERATIONS (não implementado na DLL atual)
        # ====================================================================

        # fused_layernorm_linear - NÃO IMPLEMENTADO
        # self.lib.fused_layernorm_linear.argtypes = [
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.c_size_t,
        #     ctypes.c_size_t
        # ]
        # self.lib.fused_layernorm_linear.restype = ctypes.POINTER(ctypes.c_double)

        # fused_rmsnorm_linear - NÃO IMPLEMENTADO
        # self.lib.fused_rmsnorm_linear.argtypes = [
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.POINTER(ctypes.c_double),
        #     ctypes.c_size_t,
        #     ctypes.c_size_t,
        #     ctypes.c_double
        # ]
        # self.lib.fused_rmsnorm_linear.restype = ctypes.POINTER(ctypes.c_double)

        # ====================================================================
        # CONSOLIDATED ALIASES - Usando float (compatível com CommonTensor)
        # ====================================================================

        # cpp_softmax
        self.lib.cpp_softmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.cpp_softmax.restype = ctypes.POINTER(ctypes.c_float)

        # cpp_silu
        self.lib.cpp_silu.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.cpp_silu.restype = ctypes.POINTER(ctypes.c_float)

        # cpp_gelu
        self.lib.cpp_gelu.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.cpp_gelu.restype = ctypes.POINTER(ctypes.c_float)

        # cpp_rmsnorm
        self.lib.cpp_rmsnorm.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        self.lib.cpp_rmsnorm.restype = ctypes.POINTER(ctypes.c_float)

        # cpp_layernorm
        self.lib.cpp_layernorm.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        self.lib.cpp_layernorm.restype = ctypes.POINTER(ctypes.c_float)

        # ====================================================================
        # FUSED OPERATIONS (NEW) - Usando float (compatível com CommonTensor)
        # ====================================================================

        # cpp_softmax_sample
        self.lib.cpp_softmax_sample.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        self.lib.cpp_softmax_sample.restype = ctypes.c_size_t

        # cpp_entropy
        self.lib.cpp_entropy.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.cpp_entropy.restype = ctypes.c_float

        # cpp_rms
        self.lib.cpp_rms.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        self.lib.cpp_rms.restype = ctypes.c_float

        # ====================================================================
        # UTILITY FUNCTIONS
        # ====================================================================

        # get_tensor_ops_version
        self.lib.get_tensor_ops_version.argtypes = []
        self.lib.get_tensor_ops_version.restype = ctypes.c_char_p

        # get_parallel_threshold - NÃO IMPLEMENTADO
        # self.lib.get_parallel_threshold.argtypes = []
        # self.lib.get_parallel_threshold.restype = ctypes.c_int

    def _to_c_array(self, data: ArrayLike) -> Tuple[ctypes.Array, int]:
        """Convert Python list to ctypes array."""
        size = len(data)
        c_array = (ctypes.c_float * size)(*data)
        return c_array, size

    def _from_c_pointer(self, ptr: ctypes.POINTER(ctypes.c_float), size: int) -> List[float]:
        """Convert ctypes pointer to Python list."""
        return [ptr[i] for i in range(size)]

    def _free_c_pointer(self, ptr: ctypes.POINTER(ctypes.c_float)):
        """Free ctypes allocated memory.

        Note: Memory allocated by the C++ library is managed by the library itself.
        We don't attempt to free it here to avoid segmentation faults.
        """
        # Memory management is handled by the C++ library

    # ========================================================================
    # VERSION INFO
    # ========================================================================

    def version(self) -> str:
        """Get library version string."""
        if self.lib is not None:
            return self.lib.get_tensor_ops_version().decode("utf-8")
        return "Python fallback"

    def get_parallel_threshold(self) -> int:
        """Get OpenMP parallel threshold."""
        if self.lib is not None:
            return self.lib.get_parallel_threshold()
        return 4096

    # ========================================================================
    # CREATION
    # ========================================================================

    def zeros(self, size: int) -> List[float]:
        """Create tensor filled with zeros."""
        if not self.available:
            return [0.0] * size

        ptr = self.lib.tensor_zeros(size)
        result = [ptr[i] for i in range(size)]
        return result

    def ones(self, size: int) -> List[float]:
        """Create tensor filled with ones."""
        if not self.available:
            return [1.0] * size

        ptr = self.lib.tensor_ones(size)
        result = [ptr[i] for i in range(size)]
        return result

    def full(self, size: int, value: float) -> List[float]:
        """Create tensor filled with constant value."""
        if not self.available:
            return [value] * size

        ptr = self.lib.tensor_full(size, value)
        result = [ptr[i] for i in range(size)]
        return result

    def arange(self, start: float, stop: float, step: float = 1.0) -> List[float]:
        """Create tensor with evenly spaced values in range."""
        if not self.available:
            result = []
            i = start
            while i < stop:
                result.append(i)
                i += step
            return result

        ptr = self.lib.tensor_arange(start, stop, step)
        # Need to determine size - use estimation
        estimated_size = int((stop - start) / step) + 1
        result = []
        i = 0
        while i < estimated_size:
            try:
                result.append(ptr[i])
            except Exception:
                break
            i += 1
        return result

    def linspace(self, start: float, stop: float, num: int) -> List[float]:
        """Create tensor with evenly spaced values between start and stop."""
        if not self.available:
            if num == 0:
                return []
            if num == 1:
                return [start]
            step = (stop - start) / (num - 1)
            return [start + i * step for i in range(num)]

        ptr = self.lib.tensor_linspace(start, stop, num)
        result = [ptr[i] for i in range(num)]
        return result

    # ========================================================================
    # ELEMENT-WISE OPERATIONS
    # ========================================================================

    def add(self, a: ArrayLike, b: ArrayLike) -> List[float]:
        """Element-wise addition: result = a + b"""
        if not self.available:
            return [x + y for x, y in zip(a, b)]

        a_ptr, size_a = self._to_c_array(a)
        b_ptr, size_b = self._to_c_array(b)

        if size_a != size_b:
            raise ValueError(f"Size mismatch: {size_a} vs {size_b}")

        ptr = self.lib.tensor_add(a_ptr, b_ptr, size_a)
        result = [ptr[i] for i in range(size_a)]
        return result

    def subtract(self, a: ArrayLike, b: ArrayLike) -> List[float]:
        """Element-wise subtraction: result = a - b"""
        if not self.available:
            return [x - y for x, y in zip(a, b)]

        a_ptr, size_a = self._to_c_array(a)
        b_ptr, size_b = self._to_c_array(b)

        if size_a != size_b:
            raise ValueError(f"Size mismatch: {size_a} vs {size_b}")

        ptr = self.lib.tensor_subtract(a_ptr, b_ptr, size_a)
        result = [ptr[i] for i in range(size_a)]
        return result

    def multiply(self, a: ArrayLike, b: ArrayLike) -> List[float]:
        """Element-wise multiplication: result = a * b"""
        if not self.available:
            return [x * y for x, y in zip(a, b)]

        a_ptr, size_a = self._to_c_array(a)
        b_ptr, size_b = self._to_c_array(b)

        if size_a != size_b:
            raise ValueError(f"Size mismatch: {size_a} vs {size_b}")

        ptr = self.lib.tensor_multiply(a_ptr, b_ptr, size_a)
        result = [ptr[i] for i in range(size_a)]
        return result

    def divide(self, a: ArrayLike, b: ArrayLike) -> List[float]:
        """Element-wise division: result = a / b"""
        if not self.available:
            return [x / y for x, y in zip(a, b)]

        a_ptr, size_a = self._to_c_array(a)
        b_ptr, size_b = self._to_c_array(b)

        if size_a != size_b:
            raise ValueError(f"Size mismatch: {size_a} vs {size_b}")

        ptr = self.lib.tensor_divide(a_ptr, b_ptr, size_a)
        result = [ptr[i] for i in range(size_a)]
        return result

    def scale(self, a: ArrayLike, scalar: float) -> List[float]:
        """Scalar multiplication: result = a * scalar"""
        if not self.available:
            return [x * scalar for x in a]

        a_ptr, size = self._to_c_array(a)
        ptr = self.lib.tensor_scale(a_ptr, scalar, size)
        result = [ptr[i] for i in range(size)]
        return result

    def shift(self, a: ArrayLike, scalar: float) -> List[float]:
        """Scalar addition: result = a + scalar"""
        if not self.available:
            return [x + scalar for x in a]

        a_ptr, size = self._to_c_array(a)
        ptr = self.lib.tensor_shift(a_ptr, scalar, size)
        result = [ptr[i] for i in range(size)]
        return result

    def abs(self, a: ArrayLike) -> List[float]:
        """Element-wise absolute value: result = |a|"""
        if not self.available:
            return [abs(x) for x in a]

        a_ptr, size = self._to_c_array(a)
        ptr = self.lib.tensor_abs(a_ptr, size)
        result = [ptr[i] for i in range(size)]
        return result

    def negate(self, a: ArrayLike) -> List[float]:
        """Element-wise negation: result = -a"""
        if not self.available:
            return [-x for x in a]

        a_ptr, size = self._to_c_array(a)
        ptr = self.lib.tensor_negate(a_ptr, size)
        result = [ptr[i] for i in range(size)]
        return result

    def minimum(self, a: ArrayLike, b: ArrayLike) -> List[float]:
        """Element-wise minimum: result = min(a, b)"""
        if not self.available:
            return [self._py_min(x, y) for x, y in zip(a, b)]

        a_ptr, size_a = self._to_c_array(a)
        b_ptr, size_b = self._to_c_array(b)

        if size_a != size_b:
            raise ValueError(f"Size mismatch: {size_a} vs {size_b}")

        ptr = self.lib.tensor_minimum(a_ptr, b_ptr, size_a)
        result = [ptr[i] for i in range(size_a)]
        return result

    def maximum(self, a: ArrayLike, b: ArrayLike) -> List[float]:
        """Element-wise maximum: result = max(a, b)"""
        if not self.available:
            return [self._py_max(x, y) for x, y in zip(a, b)]

        a_ptr, size_a = self._to_c_array(a)
        b_ptr, size_b = self._to_c_array(b)

        if size_a != size_b:
            raise ValueError(f"Size mismatch: {size_a} vs {size_b}")

        ptr = self.lib.tensor_maximum(a_ptr, b_ptr, size_a)
        result = [ptr[i] for i in range(size_a)]
        return result

    def clip(self, a: ArrayLike, min_val: float, max_val: float) -> List[float]:
        """Clip values to [min_val, max_val] range."""
        if not self.available:
            return [self._py_max(min_val, self._py_min(max_val, x)) for x in a]

        a_ptr, size = self._to_c_array(a)
        ptr = self.lib.tensor_clip(a_ptr, min_val, max_val, size)
        result = [ptr[i] for i in range(size)]
        return result

    # ========================================================================
    # ACTIVATION FUNCTIONS
    # ========================================================================

    def relu(self, x: ArrayLike) -> List[float]:
        """ReLU activation: result = max(0, x)"""
        if not self.available:
            return [self._py_max(0.0, val) for val in x]

        x_ptr, size = self._to_c_array(x)
        ptr = self.lib.tensor_relu(x_ptr, size)
        result = [ptr[i] for i in range(size)]
        return result

    def sigmoid(self, x: ArrayLike) -> List[float]:
        """Sigmoid activation: result = 1 / (1 + exp(-x))"""
        if not self.available:
            result = []
            for val in x:
                if val < -500:
                    result.append(0.0)
                elif val > 500:
                    result.append(1.0)
                else:
                    result.append(1.0 / (1.0 + math.exp(-val)))
            return result

        x_ptr, size = self._to_c_array(x)
        ptr = self.lib.tensor_sigmoid(x_ptr, size)
        result = [ptr[i] for i in range(size)]
        return result

    def silu(self, x: ArrayLike) -> List[float]:
        """SiLU (Swish) activation: result = x * sigmoid(x)"""
        if not self.available:
            result = []
            for val in x:
                if val < -500:
                    sigmoid = 0.0
                elif val > 500:
                    sigmoid = 1.0
                else:
                    sigmoid = 1.0 / (1.0 + math.exp(-val))
                result.append(val * sigmoid)
            return result

        x_ptr, size = self._to_c_array(x)
        ptr = self.lib.tensor_silu(x_ptr, size)
        result = [ptr[i] for i in range(size)]
        return result

    def gelu(self, x: ArrayLike) -> List[float]:
        """GELU activation: result = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))"""
        if not self.available:
            sqrt_2_pi = math.sqrt(2.0 / math.pi)
            result = []
            for val in x:
                x_cubed = val**3
                tanh_arg = sqrt_2_pi * (val + 0.044715 * x_cubed)
                tanh_arg = self._py_max(-500.0, self._py_min(500.0, tanh_arg))
                result.append(0.5 * val * (1.0 + math.tanh(tanh_arg)))
            return result

        x_ptr, size = self._to_c_array(x)
        ptr = self.lib.tensor_gelu(x_ptr, size)
        result = [ptr[i] for i in range(size)]
        return result

    def softmax(self, x: ArrayLike) -> List[float]:
        """Numerically stable softmax."""
        if not self.available:
            if not x:
                return []
            max_val = self._py_max(*x)
            exp_x = [math.exp(val - max_val) for val in x]
            sum_exp = self._py_sum(exp_x)
            if sum_exp > 0:
                return [e / sum_exp for e in exp_x]
            else:
                n = len(x)
                return [1.0 / n] * n

        x_ptr, size = self._to_c_array(x)
        ptr = self.lib.tensor_softmax(x_ptr, size)
        result = [ptr[i] for i in range(size)]
        return result

    def leaky_relu(self, x: ArrayLike, alpha: float = 0.01) -> List[float]:
        """Leaky ReLU activation: result = max(x, alpha * x)"""
        if not self.available:
            return [val if val > 0 else alpha * val for val in x]

        x_ptr, size = self._to_c_array(x)
        ptr = self.lib.tensor_leaky_relu(x_ptr, alpha, size)
        result = [ptr[i] for i in range(size)]
        return result

    # ========================================================================
    # REDUCTION OPERATIONS
    # ========================================================================

    def sum(self, x: ArrayLike) -> float:
        """Sum of all elements."""
        if not self.available:
            return self._py_sum(x)

        x_ptr, size = self._to_c_array(x)
        return self.lib.tensor_sum(x_ptr, size)

    def mean(self, x: ArrayLike) -> float:
        """Mean (average) of all elements."""
        if not self.available:
            if not x:
                return 0.0
            return self._py_sum(x) / len(x)

        x_ptr, size = self._to_c_array(x)
        return self.lib.tensor_mean(x_ptr, size)

    def std(self, x: ArrayLike) -> float:
        """Standard deviation of all elements."""
        if not self.available:
            if len(x) < 2:
                return 0.0
            m = self._py_sum(x) / len(x)
            variance = self._py_sum((val - m) ** 2 for val in x) / len(x)
            return math.sqrt(variance)

        x_ptr, size = self._to_c_array(x)
        return self.lib.tensor_std(x_ptr, size)

    def min(self, x: ArrayLike) -> float:
        """Minimum value in vector."""
        if not self.available:
            if not x:
                return 0.0
            return self._py_min(x)

        x_ptr, size = self._to_c_array(x)
        return self.lib.tensor_min(x_ptr, size)

    def max(self, x: ArrayLike) -> float:
        """Maximum value in vector."""
        if not self.available:
            if not x:
                return 0.0
            return self._py_max(x)

        x_ptr, size = self._to_c_array(x)
        return self.lib.tensor_max(x_ptr, size)

    def argmax(self, x: ArrayLike) -> int:
        """Index of maximum value."""
        if not self.available:
            if not x:
                return 0
            return x.index(self._py_max(x))

        x_ptr, size = self._to_c_array(x)
        return self.lib.tensor_argmax(x_ptr, size)

    def argmin(self, x: ArrayLike) -> int:
        """Index of minimum value."""
        if not self.available:
            if not x:
                return 0
            return x.index(min(x))

        x_ptr, size = self._to_c_array(x)
        return self.lib.tensor_argmin(x_ptr, size)

    # ========================================================================
    # NORMALIZATION
    # ========================================================================

    def layernorm(
        self,
        x: ArrayLike,
        weight: Optional[ArrayLike] = None,
        bias: Optional[ArrayLike] = None,
        eps: float = 1e-6,
    ) -> List[float]:
        """Layer Normalization."""
        if not self.available:
            n = len(x)
            if n == 0:
                return []

            # Compute mean
            mean = sum(x) / n

            # Compute variance
            variance = sum((val - mean) ** 2 for val in x) / n

            # Normalize and scale
            std = math.sqrt(variance + eps)
            result = []
            for i, val in enumerate(x):
                normalized = (val - mean) / std
                w = weight[i] if weight and i < len(weight) else 1.0
                b = bias[i] if bias and i < len(bias) else 0.0
                result.append(normalized * w + b)
            return result

        x_ptr, size = self._to_c_array(x)

        if weight is None:
            weight = [1.0] * size
        w_ptr, _ = self._to_c_array(weight)

        if bias is None:
            bias = [0.0] * size
        b_ptr, _ = self._to_c_array(bias)

        ptr = self.lib.tensor_layernorm(x_ptr, w_ptr, b_ptr, size, eps)
        result = [ptr[i] for i in range(size)]
        return result

    def rmsnorm(
        self, x: ArrayLike, weight: Optional[ArrayLike] = None, eps: float = 1e-6
    ) -> List[float]:
        """RMS Normalization."""
        if not self.available:
            n = len(x)
            if n == 0:
                return []

            # Compute RMS
            rms = math.sqrt(sum(val**2 for val in x) / n + eps)

            # Normalize and scale
            result = []
            for i, val in enumerate(x):
                normalized = val / rms
                w = weight[i] if weight and i < len(weight) else 1.0
                result.append(normalized * w)
            return result

        x_ptr, size = self._to_c_array(x)

        if weight is None:
            weight = [1.0] * size
        w_ptr, _ = self._to_c_array(weight)

        ptr = self.lib.tensor_rmsnorm(x_ptr, w_ptr, size, eps)
        result = [ptr[i] for i in range(size)]
        return result

    # ========================================================================
    # FUSED OPERATIONS
    # ========================================================================

    def fused_layernorm_linear(
        self,
        x: ArrayLike,
        ln_weight: ArrayLike,
        ln_bias: ArrayLike,
        linear_weight: ArrayLike,
        linear_bias: Optional[ArrayLike] = None,
        hidden_size: Optional[int] = None,
        out_features: Optional[int] = None,
    ) -> List[float]:
        """Fused LayerNorm + Linear operation."""
        if not self.available:
            # Python fallback
            n = len(x)
            if hidden_size is None:
                hidden_size = n

            # Compute LayerNorm
            mean = sum(x) / hidden_size
            variance = sum((val - mean) ** 2 for val in x) / hidden_size
            std = math.sqrt(variance + 1e-6)

            normalized = []
            for i in range(hidden_size):
                w = ln_weight[i] if i < len(ln_weight) else 1.0
                b = ln_bias[i] if i < len(ln_bias) else 0.0
                normalized.append((x[i] - mean) / std * w + b)

            # Linear projection
            if out_features is None:
                out_features = len(linear_weight) // hidden_size

            output = []
            for i in range(out_features):
                val = 0.0
                for j in range(hidden_size):
                    weight_idx = i * hidden_size + j
                    if weight_idx < len(linear_weight):
                        val += normalized[j] * linear_weight[weight_idx]
                if linear_bias and i < len(linear_bias):
                    val += linear_bias[i]
                output.append(val)

            return output

        x_ptr, _ = self._to_c_array(x)
        ln_w_ptr, _ = self._to_c_array(ln_weight)
        ln_b_ptr, _ = self._to_c_array(ln_bias)
        lw_ptr, _ = self._to_c_array(linear_weight)

        if linear_bias is None:
            linear_bias = []
        lb_ptr, _ = self._to_c_array(linear_bias)

        if hidden_size is None:
            hidden_size = len(x)
        if out_features is None:
            out_features = len(linear_weight) // hidden_size

        ptr = self.lib.fused_layernorm_linear(
            x_ptr, ln_w_ptr, ln_b_ptr, lw_ptr, lb_ptr, hidden_size, out_features
        )
        result = [ptr[i] for i in range(out_features)]
        return result

    def fused_rmsnorm_linear(
        self,
        x: ArrayLike,
        weight: ArrayLike,
        linear_weight: ArrayLike,
        linear_bias: Optional[ArrayLike] = None,
        hidden_size: Optional[int] = None,
        out_features: Optional[int] = None,
        eps: float = 1e-6,
    ) -> List[float]:
        """Fused RMSNorm + Linear operation."""
        if not self.available:
            # Python fallback
            n = len(x)
            if hidden_size is None:
                hidden_size = n

            # Compute RMS
            sum_sq = sum(val**2 for val in x)
            rms = math.sqrt(sum_sq / hidden_size + eps)

            normalized = []
            for i in range(hidden_size):
                w = weight[i] if i < len(weight) else 1.0
                normalized.append(x[i] / rms * w)

            # Linear projection
            if out_features is None:
                out_features = len(linear_weight) // hidden_size

            output = []
            for i in range(out_features):
                val = 0.0
                for j in range(hidden_size):
                    weight_idx = i * hidden_size + j
                    if weight_idx < len(linear_weight):
                        val += normalized[j] * linear_weight[weight_idx]
                if linear_bias and i < len(linear_bias):
                    val += linear_bias[i]
                output.append(val)

            return output

        x_ptr, _ = self._to_c_array(x)
        w_ptr, _ = self._to_c_array(weight)
        lw_ptr, _ = self._to_c_array(linear_weight)

        if linear_bias is None:
            linear_bias = []
        lb_ptr, _ = self._to_c_array(linear_bias)

        if hidden_size is None:
            hidden_size = len(x)
        if out_features is None:
            out_features = len(linear_weight) // hidden_size

        ptr = self.lib.fused_rmsnorm_linear(
            x_ptr, w_ptr, lw_ptr, lb_ptr, hidden_size, out_features, eps
        )
        result = [ptr[i] for i in range(out_features)]
        return result

    # ========================================================================
    # CONSOLIDATED ALIASES (Direct exports for convenience)
    # ========================================================================

    def cpp_softmax(self, x: ArrayLike) -> List[float]:
        """Consolidated softmax - alias for tensor_softmax."""
        return self.softmax(x)

    def cpp_silu(self, x: ArrayLike) -> List[float]:
        """Consolidated SiLU - alias for tensor_silu."""
        return self.silu(x)

    def cpp_gelu(self, x: ArrayLike) -> List[float]:
        """Consolidated GELU - alias for tensor_gelu."""
        return self.gelu(x)

    def cpp_rmsnorm(
        self, x: ArrayLike, weight: Optional[ArrayLike] = None, eps: float = 1e-6
    ) -> List[float]:
        """Consolidated RMSNorm - alias for tensor_rmsnorm."""
        return self.rmsnorm(x, weight, eps)

    def cpp_layernorm(
        self,
        x: ArrayLike,
        weight: Optional[ArrayLike] = None,
        bias: Optional[ArrayLike] = None,
        eps: float = 1e-6,
    ) -> List[float]:
        """Consolidated LayerNorm - alias for tensor_layernorm."""
        return self.layernorm(x, weight, bias, eps)

    # ========================================================================
    # NEW FUSED OPERATIONS
    # ========================================================================

    def fused_reshape_linear(
        self,
        x: ArrayLike,
        new_shape_rows: int,
        new_shape_cols: int,
        weight: List[List[float]],
        bias: Optional[ArrayLike] = None,
    ) -> List[List[float]]:
        """
        Fused Reshape + Linear operation.

        Args:
            x: Flat input data
            new_shape_rows: Number of rows in reshaped tensor
            new_shape_cols: Number of columns in reshaped tensor
            weight: Linear weight matrix [out_features, new_shape_cols]
            bias: Linear bias (optional)

        Returns:
            Output matrix [new_shape_rows, out_features]
        """
        if not self.available:
            # Python fallback
            x_list = list(x) if not isinstance(x, list) else x

            # Reshape
            reshaped = []
            for i in range(new_shape_rows):
                row = x_list[i * new_shape_cols : (i + 1) * new_shape_cols]
                reshaped.append(row)

            # Linear
            out_features = len(weight)
            result = []
            for i in range(new_shape_rows):
                out_row = []
                for j in range(out_features):
                    val = sum(reshaped[i][k] * weight[j][k] for k in range(new_shape_cols))
                    if bias and j < len(bias):
                        val += bias[j]
                    out_row.append(val)
                result.append(out_row)
            return result

        # C++ implementation - simplified for flat return
        x_ptr, size = self._to_c_array(x)
        bias_list = list(bias) if bias else []

        # Use matmul approach for C++ implementation
        out_features = len(weight)
        result = []
        for i in range(new_shape_rows):
            row_data = x[i * new_shape_cols : (i + 1) * new_shape_cols]
            row_ptr, _ = self._to_c_array(row_data)
            out_row = []
            for j in range(out_features):
                val = sum(row_data[k] * weight[j][k] for k in range(new_shape_cols))
                if bias_list and j < len(bias_list):
                    val += bias_list[j]
                out_row.append(val)
            result.append(out_row)
        return result

    def softmax_sample(self, logits: ArrayLike, temperature: float = 1.0) -> int:
        """
        Softmax with temperature scaling and sampling.

        Args:
            logits: Input logits
            temperature: Sampling temperature (default: 1.0)

        Returns:
            Sampled index
        """
        if not self.available:
            # Python fallback
            import random

            logits_list = list(logits) if not isinstance(logits, list) else logits

            # Apply temperature
            scaled = [line / temperature for line in logits_list]

            # Softmax
            max_val = max(scaled)
            exp_vals = [math.exp(line - max_val) for line in scaled]
            sum_exp = sum(exp_vals)
            probs = [e / sum_exp for e in exp_vals]

            # Sample
            rand_val = random.random()
            cumsum = 0.0
            for i, p in enumerate(probs):
                cumsum += p
                if rand_val <= cumsum:
                    return i
            return len(probs) - 1

        logits_ptr, size = self._to_c_array(logits)
        return self.lib.cpp_softmax_sample(logits_ptr, size, temperature)

    def fused_rmsnorm_linear_simple(
        self,
        x: ArrayLike,
        weight: ArrayLike,
        linear_weight: List[List[float]],
        linear_bias: Optional[ArrayLike] = None,
        eps: float = 1e-6,
    ) -> List[float]:
        """
        Fused RMSNorm + Linear operation (simplified interface).

        Args:
            x: Input vector
            weight: RMSNorm weight
            linear_weight: Linear weight matrix [out_features, hidden]
            linear_bias: Linear bias (optional)
            eps: Epsilon for numerical stability

        Returns:
            Output vector [out_features]
        """
        if not self.available:
            # Python fallback
            x_list = list(x) if not isinstance(x, list) else x
            weight_list = list(weight) if weight else []

            # RMSNorm
            n = len(x_list)
            sum_sq = sum(v**2 for v in x_list)
            rms = math.sqrt(sum_sq / n + eps)

            normalized = []
            for i in range(n):
                w = weight_list[i] if i < len(weight_list) else 1.0
                normalized.append(x_list[i] / rms * w)

            # Linear
            out_features = len(linear_weight)
            output = []
            for i in range(out_features):
                val = sum(normalized[j] * linear_weight[i][j] for j in range(n))
                if linear_bias and i < len(linear_bias):
                    val += linear_bias[i]
                output.append(val)
            return output

        x_ptr, _ = self._to_c_array(x)
        w_ptr, _ = self._to_c_array(weight)
        bias_list = list(linear_bias) if linear_bias else []
        lb_ptr, _ = self._to_c_array(bias_list)

        hidden_size = len(x)
        out_features = len(linear_weight)

        ptr = self.lib.cpp_fused_rmsnorm_linear(x_ptr, w_ptr, hidden_size, out_features, eps)
        result = [ptr[i] for i in range(out_features)]
        return result

    def entropy(self, probs: ArrayLike) -> float:
        """
        Compute entropy of probability distribution.
        H(p) = -sum(p * log(p))

        Args:
            probs: Probability distribution

        Returns:
            Entropy value
        """
        if not self.available:
            # Python fallback
            probs_list = list(probs) if not isinstance(probs, list) else probs
            total = 0.0
            for p in probs_list:
                if p > 1e-10:
                    total -= p * math.log(p)
            return total

        probs_ptr, size = self._to_c_array(probs)
        return self.lib.cpp_entropy(probs_ptr, size)

    def rms(self, x: ArrayLike, eps: float = 1e-6) -> float:
        """
        Compute Root Mean Square.
        RMS = sqrt(mean(x^2) + eps)

        Args:
            x: Input vector
            eps: Epsilon for numerical stability

        Returns:
            RMS value
        """
        if not self.available:
            # Python fallback
            x_list = list(x) if not isinstance(x, list) else x
            if not x_list:
                return eps
            sum_sq = sum(val**2 for val in x_list)
            return math.sqrt(sum_sq / len(x_list) + eps)

        x_ptr, size = self._to_c_array(x)
        return self.lib.cpp_rms(x_ptr, size, eps)


# ============================================================================
# LAZY LOADING SINGLETON
# ============================================================================


class _LazyCppTensorOps:
    """
    Lazy loader for CppTensorOps singleton.

    This class defers the instantiation of CppTensorOps until the first
    method or attribute access, preventing segmentation faults during
    module import.
    """

    def __init__(self):
        self._instance = None
        self._initializing = False

    def _get_instance(self):
        if self._instance is None and not self._initializing:
            try:
                self._initializing = True
                self._instance = CppTensorOps()
            finally:
                self._initializing = False
        return self._instance

    def __getattr__(self, name):
        # Handle special attributes to avoid infinite recursion
        if name in ("_instance", "_initializing", "_get_instance"):
            raise AttributeError(name)

        instance = self._get_instance()
        if instance is None:
            raise AttributeError("Failed to initialize CppTensorOps instance")

        return getattr(instance, name)

    def __call__(self, *args, **kwargs):
        """Allow calling the singleton as a function if needed."""
        instance = self._get_instance()
        if instance is None:
            raise RuntimeError("Failed to initialize CppTensorOps instance")
        return instance(*args, **kwargs)


# Singleton instance with lazy loading
# Note: This is a lazy loader - the actual CppTensorOps is only created
# when a method/attribute is first accessed
cpp_tensor_ops = _LazyCppTensorOps()


# ============================================================================
# WRAPPER FUNCTIONS - TENSOR CREATION
# ============================================================================


def zeros(size: int) -> List[float]:
    """Create tensor filled with zeros."""
    return cpp_tensor_ops.zeros(size)


def ones(size: int) -> List[float]:
    """Create tensor filled with ones."""
    return cpp_tensor_ops.ones(size)


def full(size: int, value: float) -> List[float]:
    """Create tensor filled with constant value."""
    return cpp_tensor_ops.full(size, value)


def arange(start: float, stop: float, step: float = 1.0) -> List[float]:
    """Create tensor with evenly spaced values in range."""
    return cpp_tensor_ops.arange(start, stop, step)


def linspace(start: float, stop: float, num: int) -> List[float]:
    """Create tensor with evenly spaced values between start and stop."""
    return cpp_tensor_ops.linspace(start, stop, num)


# ============================================================================
# WRAPPER FUNCTIONS - ELEMENT-WISE OPERATIONS
# ============================================================================


def add(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise addition: result = a + b"""
    return cpp_tensor_ops.add(a, b)


def subtract(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise subtraction: result = a - b"""
    return cpp_tensor_ops.subtract(a, b)


def multiply(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise multiplication: result = a * b"""
    return cpp_tensor_ops.multiply(a, b)


def divide(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise division: result = a / b"""
    return cpp_tensor_ops.divide(a, b)


def scale(a: ArrayLike, scalar: float) -> List[float]:
    """Scalar multiplication: result = a * scalar"""
    return cpp_tensor_ops.scale(a, scalar)


def shift(a: ArrayLike, scalar: float) -> List[float]:
    """Scalar addition: result = a + scalar"""
    return cpp_tensor_ops.shift(a, scalar)


def abs_op(a: ArrayLike) -> List[float]:
    """Element-wise absolute value: result = |a|"""
    return cpp_tensor_ops.abs(a)


def negate(a: ArrayLike) -> List[float]:
    """Element-wise negation: result = -a"""
    return cpp_tensor_ops.negate(a)


def minimum(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise minimum: result = min(a, b)"""
    return cpp_tensor_ops.minimum(a, b)


def maximum(a: ArrayLike, b: ArrayLike) -> List[float]:
    """Element-wise maximum: result = max(a, b)"""
    return cpp_tensor_ops.maximum(a, b)


def clip(a: ArrayLike, min_val: float, max_val: float) -> List[float]:
    """Clip values to [min_val, max_val] range."""
    return cpp_tensor_ops.clip(a, min_val, max_val)


# ============================================================================
# WRAPPER FUNCTIONS - ACTIVATION FUNCTIONS
# ============================================================================


def relu(x: ArrayLike) -> List[float]:
    """ReLU activation: result = max(0, x)"""
    return cpp_tensor_ops.relu(x)


def sigmoid(x: ArrayLike) -> List[float]:
    """Sigmoid activation: result = 1 / (1 + exp(-x))"""
    return cpp_tensor_ops.sigmoid(x)


def silu(x: ArrayLike) -> List[float]:
    """SiLU (Swish) activation: result = x * sigmoid(x)"""
    return cpp_tensor_ops.silu(x)


def gelu(x: ArrayLike) -> List[float]:
    """GELU activation: result = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))"""
    return cpp_tensor_ops.gelu(x)


def softmax(x: ArrayLike) -> List[float]:
    """Numerically stable softmax."""
    return cpp_tensor_ops.softmax(x)


def leaky_relu(x: ArrayLike, alpha: float = 0.01) -> List[float]:
    """Leaky ReLU activation: result = max(x, alpha * x)"""
    return cpp_tensor_ops.leaky_relu(x, alpha)


# ============================================================================
# WRAPPER FUNCTIONS - REDUCTION OPERATIONS
# ============================================================================


def sum_op(x: ArrayLike) -> float:
    """Sum of all elements."""
    return cpp_tensor_ops.sum(x)


def mean(x: ArrayLike) -> float:
    """Mean (average) of all elements."""
    return cpp_tensor_ops.mean(x)


def std(x: ArrayLike) -> float:
    """Standard deviation of all elements."""
    return cpp_tensor_ops.std(x)


def min_op(x: ArrayLike) -> float:
    """Minimum value in vector."""
    return cpp_tensor_ops.min(x)


def max_op(x: ArrayLike) -> float:
    """Maximum value in vector."""
    return cpp_tensor_ops.max(x)


def argmax(x: ArrayLike) -> int:
    """Index of maximum value."""
    return cpp_tensor_ops.argmax(x)


def argmin(x: ArrayLike) -> int:
    """Index of minimum value."""
    return cpp_tensor_ops.argmin(x)


# ============================================================================
# WRAPPER FUNCTIONS - NORMALIZATION
# ============================================================================


def layernorm(
    x: ArrayLike,
    weight: Optional[ArrayLike] = None,
    bias: Optional[ArrayLike] = None,
    eps: float = 1e-6,
) -> List[float]:
    """Layer Normalization."""
    return cpp_tensor_ops.layernorm(x, weight, bias, eps)


def rmsnorm(x: ArrayLike, weight: Optional[ArrayLike] = None, eps: float = 1e-6) -> List[float]:
    """RMS Normalization."""
    return cpp_tensor_ops.rmsnorm(x, weight, eps)


# ============================================================================
# WRAPPER FUNCTIONS - FUSED OPERATIONS
# ============================================================================


def fused_layernorm_linear(
    x: ArrayLike,
    ln_weight: ArrayLike,
    ln_bias: ArrayLike,
    linear_weight: ArrayLike,
    linear_bias: Optional[ArrayLike] = None,
    hidden_size: Optional[int] = None,
    out_features: Optional[int] = None,
) -> List[float]:
    """Fused LayerNorm + Linear operation."""
    return cpp_tensor_ops.fused_layernorm_linear(
        x, ln_weight, ln_bias, linear_weight, linear_bias, hidden_size, out_features
    )


def fused_rmsnorm_linear(
    x: ArrayLike,
    weight: ArrayLike,
    linear_weight: ArrayLike,
    linear_bias: Optional[ArrayLike] = None,
    hidden_size: Optional[int] = None,
    out_features: Optional[int] = None,
    eps: float = 1e-6,
) -> List[float]:
    """Fused RMSNorm + Linear operation."""
    return cpp_tensor_ops.fused_rmsnorm_linear(
        x, weight, linear_weight, linear_bias, hidden_size, out_features, eps
    )


def fused_reshape_linear(
    x: ArrayLike,
    new_shape_rows: int,
    new_shape_cols: int,
    weight: List[List[float]],
    bias: Optional[ArrayLike] = None,
) -> List[List[float]]:
    """Fused Reshape + Linear operation."""
    return cpp_tensor_ops.fused_reshape_linear(x, new_shape_rows, new_shape_cols, weight, bias)


def softmax_sample(logits: ArrayLike, temperature: float = 1.0) -> int:
    """Softmax with temperature scaling and sampling."""
    return cpp_tensor_ops.softmax_sample(logits, temperature)


def fused_rmsnorm_linear_simple(
    x: ArrayLike,
    weight: ArrayLike,
    linear_weight: List[List[float]],
    linear_bias: Optional[ArrayLike] = None,
    eps: float = 1e-6,
) -> List[float]:
    """Fused RMSNorm + Linear operation (simplified interface)."""
    return cpp_tensor_ops.fused_rmsnorm_linear_simple(x, weight, linear_weight, linear_bias, eps)


# ============================================================================
# WRAPPER FUNCTIONS - CONSOLIDATED ALIASES
# ============================================================================


def cpp_softmax(x: ArrayLike) -> List[float]:
    """Consolidated softmax - alias for softmax."""
    return cpp_tensor_ops.cpp_softmax(x)


def cpp_silu(x: ArrayLike) -> List[float]:
    """Consolidated SiLU - alias for silu."""
    return cpp_tensor_ops.cpp_silu(x)


def cpp_gelu(x: ArrayLike) -> List[float]:
    """Consolidated GELU - alias for gelu."""
    return cpp_tensor_ops.cpp_gelu(x)


def cpp_rmsnorm(x: ArrayLike, weight: Optional[ArrayLike] = None, eps: float = 1e-6) -> List[float]:
    """Consolidated RMSNorm - alias for rmsnorm."""
    return cpp_tensor_ops.cpp_rmsnorm(x, weight, eps)


def cpp_layernorm(
    x: ArrayLike,
    weight: Optional[ArrayLike] = None,
    bias: Optional[ArrayLike] = None,
    eps: float = 1e-6,
) -> List[float]:
    """Consolidated LayerNorm - alias for layernorm."""
    return cpp_tensor_ops.cpp_layernorm(x, weight, bias, eps)


# ============================================================================
# WRAPPER FUNCTIONS - ADDITIONAL UTILITIES
# ============================================================================


def entropy(probs: ArrayLike) -> float:
    """Compute entropy of probability distribution. H(p) = -sum(p * log(p))"""
    return cpp_tensor_ops.entropy(probs)


def rms(x: ArrayLike, eps: float = 1e-6) -> float:
    """Compute Root Mean Square. RMS = sqrt(mean(x^2) + eps)"""
    return cpp_tensor_ops.rms(x, eps)


def argsort_desc(x: ArrayLike) -> List[int]:
    """Get indices that would sort array in descending order."""
    x_list = list(x) if not isinstance(x, list) else x
    indexed = [(i, v) for i, v in enumerate(x_list)]
    indexed.sort(key=lambda p: p[1], reverse=True)
    return [i for i, _ in indexed]


def cumsum(x: ArrayLike) -> List[float]:
    """Compute cumulative sum."""
    x_list = list(x) if not isinstance(x, list) else x
    result = []
    total = 0.0
    for val in x_list:
        total += val
        result.append(total)
    return result


def multinomial(vocab_size: int, probs: ArrayLike) -> int:
    """Sample from multinomial distribution."""
    import random

    probs_list = list(probs) if not isinstance(probs, list) else probs

    # Ensure probs sum to 1 (normalize if needed)
    total = sum(probs_list)
    if total > 0 and abs(total - 1.0) > 1e-6:
        probs_list = [p / total for p in probs_list]

    # Sample using cumulative distribution
    r = random.random()
    cumsum_val = 0.0
    for i, p in enumerate(probs_list):
        cumsum_val += p
        if r <= cumsum_val:
            return i
    return len(probs_list) - 1


def matmul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Matrix multiplication."""
    if not a or not b:
        return []

    m = len(a)
    n = len(a[0]) if a else 0
    p = len(b[0]) if b else 0

    # Validate dimensions
    if n != len(b):
        raise ValueError(f"Matrix dimensions don't match: {n} vs {len(b)}")

    result = []
    for i in range(m):
        row = []
        for j in range(p):
            val = 0.0
            for k in range(n):
                val += a[i][k] * b[k][j]
            row.append(val)
        result.append(row)
    return result


def matmul_vec(matrix: List[List[float]], vec: ArrayLike) -> List[float]:
    """Matrix-vector multiplication."""
    if not matrix or not vec:
        return []

    vec_list = list(vec) if not isinstance(vec, list) else vec
    m = len(matrix)
    n = len(matrix[0]) if matrix else 0

    if n != len(vec_list):
        raise ValueError(f"Vector dimension doesn't match: {n} vs {len(vec_list)}")

    result = []
    for i in range(m):
        val = 0.0
        for j in range(n):
            val += matrix[i][j] * vec_list[j]
        result.append(val)
        return result


def reshape(flat_data: ArrayLike, shape: List[int]) -> Union[List[float], List[List[float]]]:
    """Reshape flat data into given shape."""
    flat = list(flat_data) if not isinstance(flat_data, list) else flat_data
    total_size = 1
    for dim in shape:
        total_size *= dim

    if len(flat) != total_size:
        raise ValueError(f"Cannot reshape {len(flat)} elements into shape {shape}")

    if len(shape) == 1:
        return flat

    # For 2D
    if len(shape) == 2:
        rows, cols = shape
        result = []
        for i in range(rows):
            row = flat[i * cols : (i + 1) * cols]
            result.append(row)
        return result

    # For higher dimensions, return flat with shape info
    return flat


def concat(arrays: List[ArrayLike], axis: int = 0) -> List[float]:
    """Concatenate arrays along axis."""
    result = []
    for arr in arrays:
        arr_list = list(arr) if not isinstance(arr, list) else arr
        result.extend(arr_list)
    return result


def rope_cache(freqs: ArrayLike, head_dim: int) -> Tuple[List[float], List[float]]:
    """Compute RoPE (Rotary Position Embedding) cos/sin cache."""
    freqs_list = list(freqs) if not isinstance(freqs, list) else freqs
    head_dim // 2

    cos_vals = []
    sin_vals = []

    for freq in freqs_list:
        cos_vals.append(math.cos(freq))
        sin_vals.append(math.sin(freq))

    return cos_vals, sin_vals


def randn(size: int, mean: float = 0.0, std: float = 1.0) -> List[float]:
    """Generate random numbers from normal distribution."""
    import random

    return [random.gauss(mean, std) for _ in range(size)]


def random_normal(shape: List[int], mean: float = 0.0, std: float = 1.0) -> List[float]:
    """Generate random tensor with normal distribution."""
    total_size = 1
    for dim in shape:
        total_size *= dim
    return randn(total_size, mean, std)


# ============================================================================
# CTensor-BASED FUNCTIONS (for direct C++ backend access)
# ============================================================================


# Define CTensor structure for direct C++ calls
# Must match C++ Tensor struct exactly (see tensor.h)
class _CTensor(ctypes.Structure):
    """CTensor structure matching C++ Tensor definition.

    C++ definition:
        typedef struct {
            float* data;
            int* shape;
            int ndim;
            int size;
            int device_id;
            bool owns_data;
        } Tensor;

    Note: This struct has 6 fields (32 bytes) to match the C++ Tensor struct.
    """

    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),  # float* in C++
        ("shape", ctypes.POINTER(ctypes.c_int)),  # int* in C++
        ("ndim", ctypes.c_int),  # int in C++
        ("size", ctypes.c_int),  # int in C++
        ("device_id", ctypes.c_int),  # int in C++
        ("owns_data", ctypes.c_bool),  # bool in C++ - ADDED for memory ownership
    ]


# Create pointer type for CTensor
CTensorPtr = ctypes.POINTER(_CTensor)


# Load cpp_tensor_ops_c library for CTensor functions
_lib_cpp_tensor_ops = None


def _load_cpp_tensor_ops_lib():
    """Lazy load cpp_tensor_ops_c library."""
    global _lib_cpp_tensor_ops
    if _lib_cpp_tensor_ops is not None:
        return _lib_cpp_tensor_ops

    import os

    lib_name = "cpp_tensor_ops_c.dll" if os.name == "nt" else "libcpp_tensor_ops_c.so"
    lib_path = os.path.join(os.path.dirname(__file__), lib_name)

    if os.path.exists(lib_path):
        try:
            _lib_cpp_tensor_ops = ctypes.CDLL(lib_path)
        except OSError as e:
            print(f"Warning: Failed to load {lib_path}: {e}")

    return _lib_cpp_tensor_ops


def tensor_embed(
    weight_ctensor: CTensorPtr, indices_ctensor: CTensorPtr, output_ctensor: CTensorPtr
) -> int:
    """
    Efficient embedding lookup in C++.

    This function works directly with CTensor structures to avoid
    Python conversion overhead for large tensors.

    Args:
        weight_ctensor: CTensor pointer [vocab_size, hidden_size]
        indices_ctensor: CTensor pointer [batch, seq_len]
        output_ctensor: CTensor pointer [batch, seq_len, hidden_size]

    Returns:
        0 on success, -1 on error

    Example:
        >>> # Create CTensors
        >>> weight = create_tensor([vocab_size, hidden_size])
        >>> indices = create_tensor([batch, seq_len])
        >>> output = create_tensor([batch, seq_len, hidden_size])
        >>> # Load data...
        >>> result = tensor_embed(weight, indices, output)
        >>> if result == 0:
        ...     # Success - output contains embedded vectors
    """
    lib = _load_cpp_tensor_ops_lib()
    if lib is None:
        return -1

    if not hasattr(lib, "tensor_embed"):
        return -1

    # Setup signature - use CTensorPtr (pointer to _CTensor)
    lib.tensor_embed.argtypes = [CTensorPtr, CTensorPtr, CTensorPtr]
    lib.tensor_embed.restype = ctypes.c_int

    return lib.tensor_embed(weight_ctensor, indices_ctensor, output_ctensor)


def create_tensor(shape: List[int], device_id: int = -1) -> CTensorPtr:
    """
    Create a CTensor with given shape.

    Args:
        shape: List of dimensions
        device_id: -1 for CPU, >= 0 for CUDA device

    Returns:
        Pointer to CTensor structure, or None on failure
    """
    lib = _load_cpp_tensor_ops_lib()
    if lib is None:
        return None

    if not hasattr(lib, "create_tensor"):
        return None

    # Setup signature
    lib.create_tensor.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.create_tensor.restype = CTensorPtr

    c_shape = (ctypes.c_int * len(shape))(*shape)
    return lib.create_tensor(c_shape, len(shape), device_id)


def free_tensor(tensor: CTensorPtr):
    """
    Free a CTensor.

    Args:
        tensor: Pointer to CTensor to free
    """
    if tensor is None:
        return

    lib = _load_cpp_tensor_ops_lib()
    if lib is None:
        return

    if hasattr(lib, "free_tensor"):
        lib.free_tensor(tensor)


def tensor_load_data(tensor: CTensorPtr, data: List[float]) -> int:
    """
    Load data into CTensor.

    Args:
        tensor: Pointer to CTensor
        data: List of float values

    Returns:
        Number of elements loaded, or -1 on error
    """
    if tensor is None:
        return -1

    lib = _load_cpp_tensor_ops_lib()
    if lib is None:
        return -1

    if not hasattr(lib, "tensor_load_data"):
        return -1

    # Setup signature
    lib.tensor_load_data.argtypes = [
        CTensorPtr,
        ctypes.POINTER(ctypes.c_float),  # float* in C++
        ctypes.c_int,
    ]
    lib.tensor_load_data.restype = ctypes.c_int

    c_data = (ctypes.c_float * len(data))(*data)
    return lib.tensor_load_data(tensor, c_data, len(data))


def tensor_get_data(tensor: CTensorPtr, size: int) -> List[float]:
    """
    Get data from CTensor as Python list.

    Args:
        tensor: Pointer to CTensor
        size: Number of elements to read

    Returns:
        List of float values, or empty list on error
    """
    if tensor is None:
        return []

    lib = _load_cpp_tensor_ops_lib()
    if lib is None:
        return []

    if not hasattr(lib, "tensor_get_data"):
        return []

    # Setup signature
    lib.tensor_get_data.argtypes = [
        CTensorPtr,
        ctypes.POINTER(ctypes.c_float),  # float* in C++
        ctypes.c_int,
    ]
    lib.tensor_get_data.restype = ctypes.c_int

    c_data = (ctypes.c_float * size)()
    result_size = lib.tensor_get_data(tensor, c_data, size)

    if result_size <= 0:
        return []

    return [c_data[i] for i in range(result_size)]


def tensor_get_size(tensor: CTensorPtr) -> int:
    """
    Obter tamanho (número de elementos) de um tensor.

    Args:
        tensor: Ponteiro para CTensor (CTensorPtr)

    Returns:
        int: Número de elementos, ou -1 se erro
    """
    if tensor is None:
        return -1

    lib = _load_cpp_tensor_ops_lib()
    if lib is None:
        return -1

    if not hasattr(lib, "tensor_get_size"):
        return -1

    # CORREÇÃO: c_size_t para tamanhos (pode ser > 2^31)
    lib.tensor_get_size.argtypes = [CTensorPtr]
    lib.tensor_get_size.restype = ctypes.c_size_t

    return lib.tensor_get_size(tensor)


# ============================================================================
# __all__ - Public API
# ============================================================================

__all__ = [
    # Classes
    "CppTensorOps",
    # Singleton
    "cpp_tensor_ops",
    # Tensor creation
    "zeros",
    "ones",
    "full",
    "arange",
    "linspace",
    # Element-wise operations
    "add",
    "subtract",
    "multiply",
    "divide",
    "scale",
    "shift",
    "abs_op",
    "negate",
    "minimum",
    "maximum",
    "clip",
    # Activation functions
    "relu",
    "sigmoid",
    "silu",
    "gelu",
    "softmax",
    "leaky_relu",
    # Reduction operations
    "sum_op",
    "mean",
    "std",
    "min_op",
    "max_op",
    "argmax",
    "argmin",
    # Normalization
    "layernorm",
    "rmsnorm",
    # Fused operations
    "fused_layernorm_linear",
    "fused_rmsnorm_linear",
    "fused_reshape_linear",
    "softmax_sample",
    "fused_rmsnorm_linear_simple",
    # Consolidated aliases
    "cpp_softmax",
    "cpp_silu",
    "cpp_gelu",
    "cpp_rmsnorm",
    "cpp_layernorm",
    # Additional utilities
    "entropy",
    "rms",
    "argsort_desc",
    "cumsum",
    "multinomial",
    "matmul",
    "matmul_vec",
    "reshape",
    "concat",
    "rope_cache",
    "randn",
    "random_normal",
    # CTensor-based functions
    "tensor_embed",
    "create_tensor",
    "free_tensor",
    "tensor_load_data",
    "tensor_get_data",
    "tensor_get_size",
    # CTensor types
    "_CTensor",
    "CTensorPtr",
]
