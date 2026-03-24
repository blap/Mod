"""
OpenCL Library Loader - Pure Python (Zero External Dependencies)

Dynamically loads OpenCL runtime library from system paths.
No pyopencl dependency - uses ctypes to call OpenCL API directly.
"""

import ctypes
import logging
import os
import platform

logger = logging.getLogger(__name__)


class OpenCLLoader:
    """
    Dynamic loader for OpenCL runtime library.

    Searches standard system paths for OpenCL.dll (Windows) or libOpenCL.so (Linux).
    """

    def __init__(self):
        self.lib = None
        self._load_library()

    def _load_library(self):
        """
        Load OpenCL runtime library from system paths.

        Raises:
            RuntimeError: If OpenCL runtime not found
        """
        system = platform.system()
        search_paths = self._get_search_paths(system)

        for path in search_paths:
            if os.path.exists(path):
                try:
                    self.lib = ctypes.CDLL(path)
                    logger.info(f"Loaded OpenCL runtime: {path}")
                    return
                except OSError as e:
                    logger.warning(f"Failed to load {path}: {e}")

        # Fallback: try generic name (relies on PATH/LD_LIBRARY_PATH)
        try:
            lib_name = "OpenCL.dll" if system == "Windows" else "libOpenCL.so"
            self.lib = ctypes.CDLL(lib_name)
            logger.info(f"Loaded OpenCL from PATH: {lib_name}")
            return
        except OSError as e:
            logger.warning(f"Failed to load from PATH: {e}")

        raise RuntimeError(
            "OpenCL runtime not found. Please install GPU drivers:\n"
            "  - NVIDIA: https://www.nvidia.com/Download/index.aspx\n"
            "  - AMD: https://www.amd.com/en/support\n"
            "  - Intel: https://www.intel.com/content/www/us/en/download-center/home.html"
        )

    def _get_search_paths(self, system):
        """Get list of standard OpenCL paths for the system"""
        if system == "Windows":
            return [
                # NVIDIA CUDA
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.9\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.7\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.5\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.4\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.3\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.2\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.1\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.0\\bin\\OpenCL.dll",
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.8\\bin\\OpenCL.dll",
                # AMD
                "C:\\Program Files\\AMD\\ROCm\\6.0\\bin\\OpenCL.dll",
                "C:\\Program Files\\AMD\\ROCm\\5.7\\bin\\OpenCL.dll",
                "C:\\Program Files\\AMD\\ROCm\\5.6\\bin\\OpenCL.dll",
                # Intel
                "C:\\Program Files\\Intel\\oneAPI\\Compiler\\latest\\bin\\OpenCL.dll",
                # System
                "C:\\Windows\\System32\\OpenCL.dll",
            ]
        elif system == "Linux":
            return [
                # Standard paths
                "/usr/lib/x86_64-linux-gnu/libOpenCL.so",
                "/usr/lib64/libOpenCL.so",
                "/usr/lib/libOpenCL.so",
                # NVIDIA
                "/usr/local/cuda/lib64/libOpenCL.so",
                "/usr/local/cuda-12.9/lib64/libOpenCL.so",
                "/usr/local/cuda-12.8/lib64/libOpenCL.so",
                # AMD ROCm
                "/opt/rocm/lib/libOpenCL.so",
                "/opt/rocm-6.0.0/lib/libOpenCL.so",
                "/opt/rocm-5.7.0/lib/libOpenCL.so",
                # Intel
                "/usr/lib/intel-opencl/libOpenCL.so",
            ]
        elif system == "Darwin":  # macOS
            return [
                "/System/Library/Frameworks/OpenCL.framework/OpenCL",
                "/Library/Frameworks/OpenCL.framework/OpenCL",
            ]
        else:
            raise RuntimeError(f"OpenCL not supported on {system}")

    def is_loaded(self):
        """Check if library was successfully loaded"""
        return self.lib is not None
