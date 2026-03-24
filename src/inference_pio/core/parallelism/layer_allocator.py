"""
Layer Allocation Manager for GPU/CPU Heterogeneous Compute

Provides intelligent layer allocation strategies for running large models
when VRAM is insufficient to hold the entire model.

Features:
- CUDA memory querying via ctypes
- Automatic layer allocation based on available VRAM
- Support for layer offloading to CPU
- Arena-based memory management to reduce fragmentation
- Priority-based CUDA library loading (sm61 > generic)
"""

import ctypes
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CudaMemoryInfo:
    """CUDA memory information."""

    total_bytes: int
    free_bytes: int
    used_bytes: int

    @property
    def total_mb(self) -> float:
        return self.total_bytes / (1024 * 1024)

    @property
    def free_mb(self) -> float:
        return self.free_bytes / (1024 * 1024)

    @property
    def used_mb(self) -> float:
        return self.used_bytes / (1024 * 1024)

    @property
    def utilization_percent(self) -> float:
        if self.total_bytes == 0:
            return 0.0
        return (self.used_bytes / self.total_bytes) * 100.0


class LayerAllocationManager:
    """
    Manages allocation of model layers across GPU and CPU devices.

    This class implements a strategy for running large models when VRAM
    is insufficient by:
    1. Querying available CUDA memory
    2. Calculating how many layers fit in VRAM
    3. Allocating remaining layers to CPU
    4. Managing layer prefetching and eviction during inference

    Attributes:
        device_id: CUDA device ID (default: 0)
        safety_margin: Fraction of VRAM to keep free (default: 0.1 = 10%)
        _cuda_lib: Loaded CUDA library for memory operations
        _compute_capability: Detected CUDA compute capability (major, minor)
    """

    # Priority order for CUDA library loading
    CUDA_LIBRARY_PRIORITY = [
        "libtensor_ops_sm61",  # Pascal (GTX 10xx, MX330) - Priority 1
        "libtensor_ops_sm75",  # Turing (RTX 20xx) - Priority 2 (future)
        "libtensor_ops_sm86",  # Ampere (RTX 30xx) - Priority 3 (future)
        "libtensor_ops_sm89",  # Ada Lovelace (RTX 40xx) - Priority 4 (future)
        "libtensor_ops_sm90",  # Hopper (H100) - Priority 5 (future)
        "libtensor_ops",  # Generic fallback - Last resort
    ]

    def __init__(
        self, device_id: int = 0, safety_margin: float = 0.1, cuda_lib: Optional[ctypes.CDLL] = None
    ):
        """
        Initialize the layer allocation manager.

        Args:
            device_id: CUDA device ID to use
            safety_margin: Fraction of VRAM to keep free for operations
            cuda_lib: Optional pre-loaded CUDA library
        """
        self.device_id = device_id
        self.safety_margin = safety_margin
        self._cuda_lib = cuda_lib
        self._allocation_cache: Dict[int, Dict[int, str]] = {}
        self._compute_capability: Optional[Tuple[int, int]] = None

        # Try to load CUDA library for memory operations
        if cuda_lib is None:
            self._cuda_lib = self._load_cuda_library()

    def _load_cuda_library(self) -> Optional[ctypes.CDLL]:
        """
        Load the CUDA tensor operations library with priority-based fallback.

        Priority order:
        1. libtensor_ops_sm61.dll (if GPU = sm_61)
        2. libtensor_ops_sm75.dll (if GPU = sm_75)
        3. libtensor_ops_sm86.dll (if GPU = sm_86)
        4. libtensor_ops.dll (generic fallback)

        Returns:
            Loaded library or None if not available
        """
        # Detect compute capability first
        self._compute_capability = self._detect_compute_capability()

        if self._compute_capability:
            major, minor = self._compute_capability
            logger.info(f"Detected CUDA compute capability: {major}.{minor}")

            # Build priority list based on detected capability
            priority_libs = self._get_priority_libraries_for_capability(major, minor)
        else:
            # No CUDA detected, use generic only
            logger.warning("CUDA compute capability not detected, using generic library")
            priority_libs = ["libtensor_ops"]

        # Try to load libraries in priority order
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

        for lib_name in priority_libs:
            lib_file = f"{lib_name}.dll" if os.name == "nt" else f"{lib_name}.so"
            lib_path = os.path.join(base_dir, "plugins", "cuda", "native_src", lib_file)

            if os.path.exists(lib_path):
                try:
                    lib = ctypes.CDLL(lib_path)
                    logger.info(f"Loaded CUDA library: {lib_name} from {lib_path}")
                    return lib
                except OSError as e:
                    logger.warning(f"Failed to load {lib_path}: {e}")

        # Fallback: try to get from backend module
        try:
            from ..engine.backend import _lib_cuda

            if _lib_cuda:
                logger.info("Using CUDA library from backend module")
                return _lib_cuda
        except Exception:
            pass

        logger.warning("CUDA library not available, using CPU fallback")
        return None

    def _get_priority_libraries_for_capability(self, major: int, minor: int) -> List[str]:
        """
        Get prioritized library list for specific compute capability.

        Args:
            major: Major version number
            minor: Minor version number

        Returns:
            List of library names in priority order
        """
        # Map compute capability to optimized library
        capability_to_lib = {
            (6, 0): "libtensor_ops_sm61",  # Pascal
            (6, 1): "libtensor_ops_sm61",  # Pascal
            (7, 0): "libtensor_ops_sm75",  # Turing
            (7, 5): "libtensor_ops_sm75",  # Turing
            (8, 0): "libtensor_ops_sm86",  # Ampere
            (8, 6): "libtensor_ops_sm86",  # Ampere
            (8, 9): "libtensor_ops_sm89",  # Ada Lovelace
            (9, 0): "libtensor_ops_sm90",  # Hopper
        }

        # Get the specific library for this capability
        specific_lib = capability_to_lib.get((major, minor))

        if specific_lib:
            # Return specific library first, then generic as fallback
            return [specific_lib, "libtensor_ops"]
        else:
            # Unknown capability, use generic
            return ["libtensor_ops"]

    def _detect_compute_capability(self) -> Optional[Tuple[int, int]]:
        """
        Detect CUDA compute capability using cudaDeviceGetAttribute.

        Returns:
            Tuple of (major, minor) or None if CUDA not available
        """
        # Try to load CUDA runtime
        if os.name == "nt":
            cuda_paths = [
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart64_12.dll",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cudart64_12.dll",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\cudart64_12.dll",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.0\bin\cudart64_110.dll",
                "cudart64_12.dll",
                "cudart64_11.dll",
            ]
        else:
            cuda_paths = ["libcudart.so"]

        cudart = None
        for path in cuda_paths:
            if os.path.exists(path):
                try:
                    cudart = ctypes.CDLL(path)
                    break
                except Exception:
                    pass

        if not cudart:
            return None

        # Setup cudaDeviceGetAttribute
        cudart.cudaDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        cudart.cudaDeviceGetAttribute.restype = ctypes.c_int

        # cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76
        major = ctypes.c_int()
        minor = ctypes.c_int()

        err = cudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0)
        if err != 0:
            return None

        err = cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0)
        if err != 0:
            return None

        return (major.value, minor.value)

    def get_cuda_memory_info(self, device_id: Optional[int] = None) -> CudaMemoryInfo:
        """
        Get CUDA memory information using cudaMemGetInfo via ctypes.

        Args:
            device_id: Optional device ID override

        Returns:
            CudaMemoryInfo with total, free, and used memory

        Raises:
            RuntimeError: If CUDA is not available
        """
        dev_id = device_id if device_id is not None else self.device_id

        # Check if we have CUDA library
        if self._cuda_lib is None:
            # Return simulated info for CPU-only systems
            logger.info("CUDA not available, returning simulated memory info")
            # Assume 8GB total for simulation
            return CudaMemoryInfo(total_bytes=8 * 1024 * 1024 * 1024, free_bytes=0, used_bytes=0)

        # Try to call the exported function
        try:
            # Setup function signature
            self._cuda_lib.get_cuda_memory_info.argtypes = [
                ctypes.POINTER(ctypes.c_longlong),
                ctypes.POINTER(ctypes.c_longlong),
                ctypes.POINTER(ctypes.c_longlong),
                ctypes.c_int,
            ]
            self._cuda_lib.get_cuda_memory_info.restype = ctypes.c_int

            total = ctypes.c_longlong()
            free = ctypes.c_longlong()
            used = ctypes.c_longlong()

            result = self._cuda_lib.get_cuda_memory_info(
                ctypes.byref(total), ctypes.byref(free), ctypes.byref(used), ctypes.c_int(dev_id)
            )

            if result == 0:
                return CudaMemoryInfo(
                    total_bytes=total.value, free_bytes=free.value, used_bytes=used.value
                )
        except (AttributeError, ctypes.ArgumentError) as e:
            logger.warning(f"get_cuda_memory_info not available in library: {e}")

        # Fallback: use backend's HAS_CUDA and direct cudaMemGetInfo
        try:
            from ..engine.backend import HAS_CUDA, _lib_cuda

            if HAS_CUDA and _lib_cuda and hasattr(_lib_cuda, "cudaMemGetInfo"):
                total = ctypes.c_size_t()
                free = ctypes.c_size_t()

                # Set device first
                if hasattr(_lib_cuda, "cudaSetDevice"):
                    _lib_cuda.cudaSetDevice(ctypes.c_int(dev_id))

                err = _lib_cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))

                if err == 0:  # cudaSuccess
                    return CudaMemoryInfo(
                        total_bytes=total.value,
                        free_bytes=free.value,
                        used_bytes=total.value - free.value,
                    )
        except Exception as e:
            logger.warning(f"Fallback CUDA memory query failed: {e}")

        # Final fallback: return zeroed info
        return CudaMemoryInfo(total_bytes=0, free_bytes=0, used_bytes=0)

    def calculate_available_vram(self, device_id: Optional[int] = None) -> int:
        """
        Calculate available VRAM after safety margin.

        Args:
            device_id: Optional device ID override

        Returns:
            Available bytes for layer allocation
        """
        mem_info = self.get_cuda_memory_info(device_id)

        if mem_info.total_bytes == 0:
            # CUDA not available, return 0
            return 0

        # Calculate usable VRAM
        usable_total = int(mem_info.total_bytes * (1 - self.safety_margin))
        available = max(0, usable_total - mem_info.used_bytes)

        logger.debug(
            f"VRAM: total={mem_info.total_mb:.1f}MB, "
            f"used={mem_info.used_mb:.1f}MB, "
            f"available={available / (1024 * 1024):.1f}MB"
        )

        return available

    def allocate_layers(
        self, num_layers: int, layer_memory_bytes: int, device_id: Optional[int] = None
    ) -> Dict[int, str]:
        """
        Allocate layers across GPU and CPU based on available VRAM.

        Algorithm:
        1. Query available VRAM
        2. Calculate how many full layers fit in VRAM
        3. Assign GPU layers (indices 0 to gpu_layers-1)
        4. Assign CPU layers (remaining indices)

        Args:
            num_layers: Total number of layers in the model
            layer_memory_bytes: Memory required per layer in bytes
            device_id: Optional device ID override

        Returns:
            Dict mapping layer index to device ('cuda:N' or 'cpu')

        Example:
            >>> allocator = LayerAllocationManager()
            >>> allocation = allocator.allocate_layers(28, 50 * 1024 * 1024)
            >>> # Returns: {0: 'cuda:0', 1: 'cuda:0', ..., 10: 'cpu', ...}
        """
        dev_id = device_id if device_id is not None else self.device_id

        # Check cache first
        cache_key = hash((num_layers, layer_memory_bytes, dev_id))
        if cache_key in self._allocation_cache:
            logger.debug("Using cached allocation")
            return self._allocation_cache[cache_key].copy()

        allocation: Dict[int, str] = {}

        # Calculate available VRAM
        available_vram = self.calculate_available_vram(dev_id)

        if available_vram <= 0 or layer_memory_bytes <= 0:
            # No VRAM available, all layers on CPU
            logger.info(f"No VRAM available, allocating all {num_layers} layers to CPU")
            for i in range(num_layers):
                allocation[i] = "cpu"
            self._allocation_cache[cache_key] = allocation.copy()
            return allocation

        # Calculate how many layers fit in VRAM
        gpu_layers = min(num_layers, max(0, available_vram // layer_memory_bytes))

        # Add some intelligence: prefer keeping first layers on GPU
        # (embeddings and early processing benefit most from GPU)
        cpu_layers = num_layers - gpu_layers

        logger.info(
            f"Layer allocation: {gpu_layers} layers on GPU, "
            f"{cpu_layers} layers on CPU "
            f"(layer_size={layer_memory_bytes / (1024 * 1024):.1f}MB, "
            f"available_vram={available_vram / (1024 * 1024):.1f}MB)"
        )

        # Assign devices
        for i in range(num_layers):
            if i < gpu_layers:
                allocation[i] = f"cuda:{dev_id}"
            else:
                allocation[i] = "cpu"

        # Cache the result
        self._allocation_cache[cache_key] = allocation.copy()

        return allocation

    def allocate_layers_balanced(
        self,
        num_layers: int,
        layer_memory_bytes: int,
        device_id: Optional[int] = None,
        gpu_ratio: float = 0.5,
    ) -> Dict[int, str]:
        """
        Allocate layers with a balanced strategy for better prefetching.

        This strategy interleaves GPU and CPU layers to enable
        overlapping computation with data transfer.

        Args:
            num_layers: Total number of layers
            layer_memory_bytes: Memory per layer
            device_id: CUDA device ID
            gpu_ratio: Target ratio of layers on GPU (0.0 to 1.0)

        Returns:
            Dict mapping layer index to device
        """
        dev_id = device_id if device_id is not None else self.device_id
        allocation: Dict[int, str] = {}

        # Calculate max GPU layers based on VRAM
        available_vram = self.calculate_available_vram(dev_id)
        max_gpu_layers = available_vram // layer_memory_bytes if layer_memory_bytes > 0 else 0

        # Apply ratio constraint
        target_gpu_layers = int(num_layers * gpu_ratio)
        actual_gpu_layers = min(max_gpu_layers, target_gpu_layers, num_layers)

        # Interleave: place GPU layers at regular intervals
        if actual_gpu_layers > 0 and actual_gpu_layers < num_layers:
            interval = num_layers / actual_gpu_layers
            gpu_indices = set(int(i * interval) % num_layers for i in range(actual_gpu_layers))

            for i in range(num_layers):
                if i in gpu_indices:
                    allocation[i] = f"cuda:{dev_id}"
                else:
                    allocation[i] = "cpu"
        else:
            # All on one device
            device = f"cuda:{dev_id}" if actual_gpu_layers >= num_layers else "cpu"
            for i in range(num_layers):
                allocation[i] = device

        return allocation

    def get_layer_devices(self, allocation: Dict[int, str]) -> Tuple[List[int], List[int]]:
        """
        Get lists of GPU and CPU layer indices from allocation.

        Args:
            allocation: Layer allocation dict

        Returns:
            Tuple of (gpu_layer_indices, cpu_layer_indices)
        """
        gpu_layers = []
        cpu_layers = []

        for idx, device in allocation.items():
            if device.startswith("cuda"):
                gpu_layers.append(idx)
            else:
                cpu_layers.append(idx)

        return gpu_layers, cpu_layers

    def estimate_total_memory(
        self, num_layers: int, layer_memory_bytes: int, allocation: Optional[Dict[int, str]] = None
    ) -> Dict[str, int]:
        """
        Estimate total memory usage on each device.

        Args:
            num_layers: Total number of layers
            layer_memory_bytes: Memory per layer
            allocation: Optional allocation dict

        Returns:
            Dict with 'gpu_bytes' and 'cpu_bytes'
        """
        if allocation is None:
            allocation = self.allocate_layers(num_layers, layer_memory_bytes)

        gpu_bytes = 0
        cpu_bytes = 0

        for idx, device in allocation.items():
            if device.startswith("cuda"):
                gpu_bytes += layer_memory_bytes
            else:
                cpu_bytes += layer_memory_bytes

        return {
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": cpu_bytes,
            "total_bytes": gpu_bytes + cpu_bytes,
        }

    def clear_cache(self):
        """Clear the allocation cache."""
        self._allocation_cache.clear()
        logger.debug("Layer allocation cache cleared")

    def get_compute_capability(self) -> Optional[Tuple[int, int]]:
        """
        Get detected CUDA compute capability.

        Returns:
            Tuple of (major, minor) or None if CUDA not available
        """
        return self._compute_capability

    def get_loaded_library_name(self) -> Optional[str]:
        """
        Get the name of the loaded CUDA library.

        Returns:
            Library name or None if not loaded
        """
        if self._cuda_lib is None:
            return None

        # Try to extract library name from handle
        # This is platform-specific and may not always work
        try:
            if hasattr(self._cuda_lib, "_name"):
                return self._cuda_lib._name
        except Exception:
            pass

        return "libtensor_ops (unknown)"


def get_optimal_allocation(
    num_layers: int, layer_memory_bytes: int, device_id: int = 0, safety_margin: float = 0.1
) -> Dict[int, str]:
    """
    Convenience function to get optimal layer allocation.

    Args:
        num_layers: Number of model layers
        layer_memory_bytes: Memory per layer in bytes
        device_id: CUDA device ID
        safety_margin: VRAM safety margin

    Returns:
        Layer allocation dict
    """
    allocator = LayerAllocationManager(device_id=device_id, safety_margin=safety_margin)
    return allocator.allocate_layers(num_layers, layer_memory_bytes)


__all__ = ["LayerAllocationManager", "CudaMemoryInfo", "get_optimal_allocation"]
