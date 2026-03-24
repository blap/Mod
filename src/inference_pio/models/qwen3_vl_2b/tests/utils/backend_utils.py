"""
Backend utility functions for Qwen3-VL-2B tests.
Centralized backend detection and utilities.
"""

import os
from typing import List, Optional

from inference_pio.core.engine.backend import HAS_CUDA
from inference_pio.models.qwen3_vl_2b.tests.constants import MODEL_PATH


def get_available_backends() -> List[str]:
    """
    Detect and return list of available backends.

    Returns:
        List of available backend strings (e.g., ['cpu', 'cuda:0'])
    """
    available = ["cpu"]

    if HAS_CUDA:
        available.append("cuda:0")

    # Check for OpenCL
    try:
        import pyopencl  # type: ignore[import-untyped]

        platforms = pyopencl.get_platforms()
        for platform in platforms:
            devices = platform.get_devices()
            for device in devices:
                if device.type & pyopencl.device_type.GPU:
                    if "intel" in platform.name.lower():
                        available.append("opencl:intel")
                    elif "amd" in platform.name.lower():
                        available.append("opencl:amd")
    except ImportError:
        pass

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
    try:
        import pyopencl  # type: ignore[import-untyped]

        return len(pyopencl.get_platforms()) > 0
    except ImportError:
        return False
