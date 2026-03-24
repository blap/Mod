"""
Backend utility functions for Qwen3-VL-2B tests.
Centralized backend detection and utilities.
"""

import ctypes
import os
from typing import List, Optional

from inference_pio.core.engine.backend import HAS_CUDA
from inference_pio.models.qwen3_vl_2b.tests.constants import MODEL_PATH


def _opencl_available_via_ctypes() -> bool:
    """Check OpenCL availability via ctypes (no pyopencl dependency).
    
    Returns:
        True if OpenCL library can be loaded, False otherwise
    """
    # Try to load OpenCL library
    if os.name == 'nt':
        # Windows: OpenCL.dll
        lib_names = ['OpenCL.dll']
    else:
        # Linux/Mac: libOpenCL.so / libOpenCL.dylib
        lib_names = ['libOpenCL.so', 'libOpenCL.so.1', 'libOpenCL.dylib']
    
    for lib_name in lib_names:
        try:
            ctypes.CDLL(lib_name)
            return True
        except (OSError, FileNotFoundError):
            continue
    
    return False


def get_available_backends() -> List[str]:
    """
    Detect and return list of available backends.

    Returns:
        List of available backend strings (e.g., ['cpu', 'cuda:0'])
    """
    available = ["cpu"]

    if HAS_CUDA:
        available.append("cuda:0")

    # Check for OpenCL using ctypes (no pyopencl dependency)
    if _opencl_available_via_ctypes():
        # Note: Device type detection requires clGetDeviceIDs call
        # For simplicity, we just report OpenCL is available
        available.append("opencl")

    return available


def is_backend_available(backend: str) -> bool:
    """
    Check if specific backend is available.

    Args:
        backend: Backend string to check (e.g., 'cpu', 'cuda:0')

    Returns:
        True if backend is available, False otherwise
    """
    return backend in get_available_backends()


def model_path_exists(model_path: Optional[str] = None) -> bool:
    """
    Check if model path exists and has required files.

    Args:
        model_path: Path to model directory (default: MODEL_PATH from constants)

    Returns:
        True if model path exists and has required files
    """
    if model_path is None:
        model_path = MODEL_PATH

    if not os.path.exists(model_path):
        return False

    # Check for model files
    required_files = ["config.json"]
    for f in required_files:
        if not os.path.exists(os.path.join(model_path, f)):
            return False

    return True


def cuda_available() -> bool:
    """
    Check if CUDA is available.

    Returns:
        True if CUDA is available, False otherwise
    """
    return HAS_CUDA


def opencl_available() -> bool:
    """
    Check if OpenCL is available.

    Returns:
        True if OpenCL is available, False otherwise
    """
    return _opencl_available_via_ctypes()
