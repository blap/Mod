"""
Tensor Python Wrapper - C Backend

Python wrapper for C Tensor struct from tensor_ops.dll.
Provides low-level access to tensor operations for Qwen3-VL-2B inference.

Usage:
    from inference_pio.core.engine.tensor_wrapper import Tensor

    # Create tensor from data
    data = [1.0, 2.0, 3.0, 4.0]
    shape = [2, 2]
    tensor = Tensor(data=data, shape=shape)

    # Create empty tensor
    tensor = Tensor(shape=[1, 768])

    # Fill with value
    tensor.fill(0.0)

    # Get data back
    data = tensor.get_data()

    # Manual cleanup (optional - automatic on __del__)
    tensor.destroy()
"""

import ctypes
import os
from typing import List, Optional


class Tensor:
    """
    Python wrapper for C Tensor struct.

    Provides interface to tensor_ops.dll for low-level tensor operations.
    Memory is automatically managed - tensor is freed on __del__.

    Attributes:
        _handle: C pointer to Tensor struct
        lib: ctypes handle to tensor_ops.dll
        shape: Shape of tensor (list of ints)
    """

    def __init__(self, data: Optional[List[float]] = None, shape: Optional[List[int]] = None):
        """
        Create tensor.

        Args:
            data: List of floats or None for empty tensor
            shape: List of ints (dimensions). Required if data provided.

        Raises:
            FileNotFoundError: If tensor_ops.dll not found
            ValueError: If data provided without shape
        """
        # Find tensor_ops.dll
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        plugins_dir = os.path.join(base_dir, "plugins", "common")
        tensor_ops_path = os.path.join(plugins_dir, "tensor_ops.dll")

        if not os.path.exists(tensor_ops_path):
            raise FileNotFoundError(f"tensor_ops.dll not found at {tensor_ops_path}")

        # Load DLL
        self.lib = ctypes.CDLL(tensor_ops_path)

        # Setup signatures
        self._setup_signatures()

        # Store shape
        self.shape = shape if shape else []

        # Create C tensor
        self._handle = None
        if data is not None:
            if shape is None:
                raise ValueError("shape is required when data is provided")
            self._handle = self._create_c_tensor(data, shape)
        elif shape is not None:
            # Create empty tensor with given shape
            self._handle = self._create_empty_tensor(shape)

    def _setup_signatures(self):
        """Setup ctypes function signatures for tensor_ops.dll.

        Note: Only setup signatures for functions that actually exist in tensor_ops.dll.
        The DLL exports: create_tensor, free_tensor, tensor_fill, tensor_load_data, tensor_get_data
        """
        # create_tensor
        self.lib.create_tensor.argtypes = [
            ctypes.POINTER(ctypes.c_int),  # shape
            ctypes.c_int,  # ndim
            ctypes.c_int,  # device_id (-1 = CPU)
        ]
        self.lib.create_tensor.restype = ctypes.c_void_p

        # free_tensor
        self.lib.free_tensor.argtypes = [ctypes.c_void_p]
        self.lib.free_tensor.restype = None

        # tensor_fill
        self.lib.tensor_fill.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.lib.tensor_fill.restype = None

        # tensor_load_data
        self.lib.tensor_load_data.argtypes = [
            ctypes.c_void_p,  # tensor handle
            ctypes.POINTER(ctypes.c_float),  # buffer
            ctypes.c_int,  # size
        ]
        self.lib.tensor_load_data.restype = None

        # tensor_get_data
        self.lib.tensor_get_data.argtypes = [
            ctypes.c_void_p,  # tensor handle
            ctypes.POINTER(ctypes.c_float),  # buffer
            ctypes.c_int,  # size
        ]
        self.lib.tensor_get_data.restype = None

        # Note: tensor_get_size, tensor_get_shape, tensor_get_ndim are NOT exported
        # We track shape/size in Python instead

    def _create_c_tensor(self, data: List[float], shape: List[int]) -> ctypes.c_void_p:
        """
        Create C tensor with data.

        Args:
            data: List of float values
            shape: List of dimensions

        Returns:
            C pointer to Tensor struct
        """
        # Convert shape to C array
        IntArray = ctypes.c_int * len(shape)
        c_shape = IntArray(*shape)

        # Create tensor
        handle = self.lib.create_tensor(c_shape, len(shape), -1)  # -1 = CPU

        if not handle:
            raise RuntimeError("Failed to create tensor")

        # Load data
        self._load_data(handle, data)

        return handle

    def _create_empty_tensor(self, shape: List[int]) -> ctypes.c_void_p:
        """
        Create empty C tensor.

        Args:
            shape: List of dimensions

        Returns:
            C pointer to Tensor struct
        """
        IntArray = ctypes.c_int * len(shape)
        c_shape = IntArray(*shape)

        handle = self.lib.create_tensor(c_shape, len(shape), -1)

        if not handle:
            raise RuntimeError("Failed to create empty tensor")

        return handle

    def _load_data(self, handle: ctypes.c_void_p, data: List[float]):
        """
        Load data into C tensor.

        Args:
            handle: C tensor handle
            data: List of float values
        """
        FloatArray = ctypes.c_float * len(data)
        c_data = FloatArray(*data)

        self.lib.tensor_load_data(handle, c_data, len(data))

    def fill(self, value: float):
        """
        Fill tensor with scalar value.

        Args:
            value: Value to fill

        Raises:
            RuntimeError: If tensor handle is invalid
        """
        if not self._handle:
            raise RuntimeError("Tensor handle is invalid")

        self.lib.tensor_fill(self._handle, ctypes.c_float(value))

    def get_data(self) -> List[float]:
        """
        Get tensor data as Python list.

        Returns:
            List of float values

        Raises:
            RuntimeError: If tensor handle is invalid
        """
        if not self._handle:
            raise RuntimeError("Tensor handle is invalid")

        # Get tensor size from Python-stored shape
        size = self.get_size()

        # Create buffer
        FloatArray = ctypes.c_float * size
        buffer = FloatArray()

        # Get data
        self.lib.tensor_get_data(self._handle, buffer, size)

        return list(buffer)

    def get_shape(self) -> List[int]:
        """
        Get tensor shape.

        Returns:
            List of dimensions

        Note:
            Shape is stored locally in Python since tensor_ops.dll
            doesn't export a get_shape function.
        """
        return self.shape

    def get_size(self) -> int:
        """
        Get total number of elements.

        Returns:
            Total element count

        Note:
            Size is calculated from shape stored in Python.
        """
        if not self.shape:
            return 0

        size = 1
        for dim in self.shape:
            size *= dim
        return size

    def destroy(self):
        """
        Free tensor memory.

        After calling, the tensor handle is invalid.
        Safe to call multiple times.
        """
        if hasattr(self, "_handle") and self._handle:
            self.lib.free_tensor(self._handle)
            self._handle = None

    @property
    def handle(self) -> Optional[ctypes.c_void_p]:
        """Get raw C handle."""
        return self._handle

    @property
    def ndim(self) -> int:
        """Get number of dimensions."""
        return len(self.shape) if self.shape else 0

    @property
    def device_id(self) -> int:
        """Get device ID (-1 = CPU, >= 0 = CUDA GPU)."""
        # For now, always CPU
        return -1

    def __del__(self):
        """Cleanup - free tensor memory."""
        # Avoid errors during garbage collection
        try:
            if hasattr(self, "_handle") and self._handle and hasattr(self, "lib"):
                self.lib.free_tensor(self._handle)
        except Exception:
            pass

    def __repr__(self):
        """String representation."""
        if not self._handle:
            return "Tensor(<invalid>)"

        size = self.get_size()
        return f"Tensor(shape={self.shape}, size={size}, device=cpu)"


# ============================================================================
# Convenience Functions
# ============================================================================


def zeros(shape: List[int]) -> Tensor:
    """
    Create tensor filled with zeros.

    Args:
        shape: List of dimensions

    Returns:
        Tensor filled with zeros
    """
    tensor = Tensor(shape=shape)
    tensor.fill(0.0)
    return tensor


def ones(shape: List[int]) -> Tensor:
    """
    Create tensor filled with ones.

    Args:
        shape: List of dimensions

    Returns:
        Tensor filled with ones
    """
    tensor = Tensor(shape=shape)
    tensor.fill(1.0)
    return tensor


def full(shape: List[int], value: float) -> Tensor:
    """
    Create tensor filled with constant value.

    Args:
        shape: List of dimensions
        value: Fill value

    Returns:
        Tensor filled with value
    """
    tensor = Tensor(shape=shape)
    tensor.fill(value)
    return tensor


def from_list(data: List[float], shape: List[int]) -> Tensor:
    """
    Create tensor from Python list.

    Args:
        data: List of float values
        shape: List of dimensions

    Returns:
        Tensor with data
    """
    return Tensor(data=data, shape=shape)


def to_list(tensor: Tensor) -> List[float]:
    """
    Convert tensor to Python list.

    Args:
        tensor: Tensor to convert

    Returns:
        List of float values
    """
    return tensor.get_data()


# ============================================================================
# __all__ - Public API
# ============================================================================

__all__ = [
    "Tensor",
    "zeros",
    "ones",
    "full",
    "from_list",
    "to_list",
]
