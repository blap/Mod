"""
Python Wrapper for Pipeline Heterogeneous C++ Backend.

Provides ctypes interface to heterogeneous GPU execution (CUDA + OpenCL).

Example:
    >>> from inference_pio.plugins.common.pipeline_heterogeneous_wrapper import (
    ...     PipelineHeterogeneous
    ... )
    >>>
    >>> # Setup heterogeneous pipeline
    >>> hetero = PipelineHeterogeneous()
    >>> hetero.setup(
    ...     total_layers=28,
    ...     mid_layer=14,
    ...     cuda_device_id=0,
    ...     opencl_device_id=0
    ... )
    >>>
    >>> # Check status
    >>> if hetero.is_ready():
    ...     print("Heterogeneous pipeline ready")
"""

import ctypes
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class DeviceInfo:
    """Device information structure."""

    device_type: str
    device_id: int
    name: str
    memory_bytes: int
    is_available: bool


class PipelineHeterogeneous:
    """
    Pipeline Heterogeneous GPU execution wrapper.

    Provides interface to C++ backend for heterogeneous GPU execution
    across CUDA and OpenCL devices.

    Attributes:
        available: True if C++ library is loaded successfully
        lib: ctypes library handle
    """

    def __init__(self):
        """Initialize Pipeline Heterogeneous wrapper."""
        # Determine library name based on platform
        if os.name == "nt":
            lib_name = "libpipeline_heterogeneous.dll"
        else:
            lib_name = "libpipeline_heterogeneous.so"

        # Try to load library from multiple locations
        lib_paths = [
            os.path.join(os.path.dirname(__file__), lib_name),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "common", lib_name),
            lib_name,  # Try system path
        ]

        self.lib = None
        self.available = False

        for lib_path in lib_paths:
            if os.path.exists(lib_path):
                try:
                    self.lib = ctypes.CDLL(lib_path)
                    self._setup_signatures()
                    self.available = True
                    break
                except OSError:
                    continue

        if not self.available:
            # Library not available - will raise RuntimeError on setup
            pass

    def _setup_signatures(self):
        """Setup ctypes function signatures."""
        if self.lib is None:
            return

        # setup_heterogeneous_pipeline
        self.lib.setup_heterogeneous_pipeline.argtypes = [
            ctypes.c_int,  # total_layers
            ctypes.c_int,  # mid_layer
            ctypes.c_int,  # cuda_device_id
            ctypes.c_int,  # opencl_device_id
            ctypes.c_size_t,  # transfer_buffer_size
        ]
        self.lib.setup_heterogeneous_pipeline.restype = ctypes.c_int

        # is_heterogeneous_pipeline_ready
        self.lib.is_heterogeneous_pipeline_ready.argtypes = []
        self.lib.is_heterogeneous_pipeline_ready.restype = ctypes.c_int

        # is_heterogeneous_enabled
        self.lib.is_heterogeneous_enabled.argtypes = []
        self.lib.is_heterogeneous_enabled.restype = ctypes.c_int

        # get_cuda_layer_range
        self.lib.get_cuda_layer_range.argtypes = [
            ctypes.POINTER(ctypes.c_int),  # start_layer
            ctypes.POINTER(ctypes.c_int),  # end_layer
        ]
        self.lib.get_cuda_layer_range.restype = ctypes.c_int

        # get_opencl_layer_range
        self.lib.get_opencl_layer_range.argtypes = [
            ctypes.POINTER(ctypes.c_int),  # start_layer
            ctypes.POINTER(ctypes.c_int),  # end_layer
        ]
        self.lib.get_opencl_layer_range.restype = ctypes.c_int

        # get_heterogeneous_mid_layer
        self.lib.get_heterogeneous_mid_layer.argtypes = []
        self.lib.get_heterogeneous_mid_layer.restype = ctypes.c_int

        # transfer_cuda_to_opencl
        self.lib.transfer_cuda_to_opencl.argtypes = [
            ctypes.POINTER(ctypes.c_float),  # data
            ctypes.c_size_t,  # size
        ]
        self.lib.transfer_cuda_to_opencl.restype = ctypes.POINTER(ctypes.c_float)

        # transfer_opencl_to_cuda
        self.lib.transfer_opencl_to_cuda.argtypes = [
            ctypes.POINTER(ctypes.c_float),  # data
            ctypes.c_size_t,  # size
        ]
        self.lib.transfer_opencl_to_cuda.restype = ctypes.POINTER(ctypes.c_float)

        # cleanup_heterogeneous_pipeline
        self.lib.cleanup_heterogeneous_pipeline.argtypes = []
        self.lib.cleanup_heterogeneous_pipeline.restype = None

        # get_pipeline_heterogeneous_version
        self.lib.get_pipeline_heterogeneous_version.argtypes = []
        self.lib.get_pipeline_heterogeneous_version.restype = ctypes.c_char_p

        # get_heterogeneous_config_summary
        self.lib.get_heterogeneous_config_summary.argtypes = []
        self.lib.get_heterogeneous_config_summary.restype = ctypes.c_char_p

        # setup_heterogeneous_pipeline_auto
        self.lib.setup_heterogeneous_pipeline_auto.argtypes = [
            ctypes.c_int,  # total_layers
            ctypes.c_size_t,  # transfer_buffer_size
        ]
        self.lib.setup_heterogeneous_pipeline_auto.restype = ctypes.c_int

    def setup(
        self,
        total_layers: int,
        mid_layer: int,
        cuda_device_id: int = 0,
        opencl_device_id: int = 0,
        transfer_buffer_size: int = 0,
    ) -> bool:
        """
        Setup heterogeneous pipeline configurestion.

        Args:
            total_layers: Total number of model layers
            mid_layer: Layer index to split between CUDA and OpenCL
            cuda_device_id: CUDA device ID (default: 0)
            opencl_device_id: OpenCL device ID (default: 0)
            transfer_buffer_size: Size of transfer buffers in bytes (0 = default)

        Returns:
            True if setup successful

        Raises:
            RuntimeError: If C++ library is not available or setup fails
        """
        if not self.available:
            raise RuntimeError(
                "Pipeline Heterogeneous C++ library not available. "
                "Cannot setup heterogeneous execution without native backend."
            )

        result = self.lib.setup_heterogeneous_pipeline(
            total_layers, mid_layer, cuda_device_id, opencl_device_id, transfer_buffer_size
        )

        if result != 0:
            raise RuntimeError(
                f"Failed to setup heterogeneous pipeline (error code: {result}). "
                "Ensure CUDA and OpenCL devices are available."
            )

        return True

    def setup_auto(self, total_layers: int, transfer_buffer_size: int = 0) -> bool:
        """
        Setup heterogeneous pipeline with automatic layer split.

        Uses hardware_config to determine optimal GPU/CPU split based on
        available VRAM and model size.

        Args:
            total_layers: Total number of model layers
            transfer_buffer_size: Size of transfer buffers in bytes (0 = default)

        Returns:
            True if setup successful

        Raises:
            RuntimeError: If C++ library is not available or setup fails
        """
        if not self.available:
            raise RuntimeError(
                "Pipeline Heterogeneous C++ library not available. "
                "Cannot setup heterogeneous execution without native backend."
            )

        result = self.lib.setup_heterogeneous_pipeline_auto(total_layers, transfer_buffer_size)

        if result != 0:
            raise RuntimeError(
                f"Failed to setup heterogeneous pipeline auto (error code: {result}). "
                "Ensure CUDA device is available."
            )

        return True

    def is_ready(self) -> bool:
        """
        Check if heterogeneous pipeline is initialized and ready.

        Returns:
            True if pipeline is ready
        """
        if not self.available:
            return False

        return bool(self.lib.is_heterogeneous_pipeline_ready())

    def is_enabled(self) -> bool:
        """
        Check if heterogeneous execution is enabled (both devices available).

        Returns:
            True if both CUDA and OpenCL devices are available
        """
        if not self.available:
            return False

        return bool(self.lib.is_heterogeneous_enabled())

    def get_cuda_layer_range(self) -> Tuple[int, int]:
        """
        Get layer range for CUDA device.

        Returns:
            Tuple of (start_layer, end_layer) where end_layer is exclusive

        Raises:
            RuntimeError: If pipeline is not initialized
        """
        if not self.available:
            raise RuntimeError("Pipeline Heterogeneous library not available")

        start = ctypes.c_int()
        end = ctypes.c_int()

        result = self.lib.get_cuda_layer_range(ctypes.byref(start), ctypes.byref(end))

        if result != 0:
            raise RuntimeError("Pipeline not initialized")

        return (start.value, end.value)

    def get_opencl_layer_range(self) -> Tuple[int, int]:
        """
        Get layer range for OpenCL device.

        Returns:
            Tuple of (start_layer, end_layer) where end_layer is exclusive

        Raises:
            RuntimeError: If pipeline is not initialized
        """
        if not self.available:
            raise RuntimeError("Pipeline Heterogeneous library not available")

        start = ctypes.c_int()
        end = ctypes.c_int()

        result = self.lib.get_opencl_layer_range(ctypes.byref(start), ctypes.byref(end))

        if result != 0:
            raise RuntimeError("Pipeline not initialized")

        return (start.value, end.value)

    def get_mid_layer(self) -> int:
        """
        Get the mid layer index (split point).

        Returns:
            Mid layer index

        Raises:
            RuntimeError: If pipeline is not initialized
        """
        if not self.available:
            raise RuntimeError("Pipeline Heterogeneous library not available")

        result = self.lib.get_heterogeneous_mid_layer()

        if result < 0:
            raise RuntimeError("Pipeline not initialized")

        return result

    def transfer_to_opencl(self, data: List[float]) -> List[float]:
        """
        Transfer data from CUDA to OpenCL device.

        Args:
            data: Data to transfer

        Returns:
            Transferred data

        Raises:
            RuntimeError: If transfer fails
        """
        if not self.available:
            raise RuntimeError("Pipeline Heterogeneous library not available")

        if not data:
            return []

        size = len(data)
        c_data = (ctypes.c_float * size)(*data)

        result_ptr = self.lib.transfer_cuda_to_opencl(c_data, size)

        if result_ptr is None:
            raise RuntimeError("Failed to transfer data to OpenCL")

        return [result_ptr[i] for i in range(size)]

    def transfer_to_cuda(self, data: List[float]) -> List[float]:
        """
        Transfer data from OpenCL to CUDA device.

        Args:
            data: Data to transfer

        Returns:
            Transferred data

        Raises:
            RuntimeError: If transfer fails
        """
        if not self.available:
            raise RuntimeError("Pipeline Heterogeneous library not available")

        if not data:
            return []

        size = len(data)
        c_data = (ctypes.c_float * size)(*data)

        result_ptr = self.lib.transfer_opencl_to_cuda(c_data, size)

        if result_ptr is None:
            raise RuntimeError("Failed to transfer data to CUDA")

        return [result_ptr[i] for i in range(size)]

    def get_config_summary(self) -> str:
        """
        Get configurestion summary as string.

        Returns:
            Configurestion summary string
        """
        if not self.available:
            return "Pipeline Heterogeneous library not available"

        summary_ptr = self.lib.get_heterogeneous_config_summary()
        return summary_ptr.decode("utf-8") if summary_ptr else "Unknown"

    def get_version(self) -> str:
        """
        Get library version string.

        Returns:
            Version string
        """
        if not self.available:
            return "Not available"

        version_ptr = self.lib.get_pipeline_heterogeneous_version()
        return version_ptr.decode("utf-8") if version_ptr else "Unknown"

    def cleanup(self):
        """Cleanup heterogeneous pipeline resources."""
        if self.available:
            self.lib.cleanup_heterogeneous_pipeline()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup resources."""
        self.cleanup()
        return False


# Singleton instance
_pipeline_heterogeneous: Optional[PipelineHeterogeneous] = None


def get_pipeline_heterogeneous() -> PipelineHeterogeneous:
    """
    Get singleton instance of PipelineHeterogeneous.

    Returns:
        PipelineHeterogeneous instance
    """
    global _pipeline_heterogeneous
    if _pipeline_heterogeneous is None:
        _pipeline_heterogeneous = PipelineHeterogeneous()
    return _pipeline_heterogeneous


__all__ = [
    "DeviceInfo",
    "PipelineHeterogeneous",
    "get_pipeline_heterogeneous",
]
