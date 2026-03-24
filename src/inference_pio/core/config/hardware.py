#!/usr/bin/env python3
"""
Hardware Configuration - Core Module

Hardware auto-detection and configuration utilities.
This is the core generic module, model-specific code goes in models/<model_name>/.

Features:
- CPU detection (cores, threads)
- CUDA detection (GPUs, VRAM)
- OpenCL detection (Intel/AMD GPUs)
- Recommended configuration

Usage:
    from inference_pio.core.config import HardwareConfig, get_hardware_config

    # Get hardware config singleton
    config = get_hardware_config()

    # Check hardware
    if config.is_cuda_available():
        print(f"CUDA devices: {config.get_cuda_device_count()}")
        print(f"Compute capability: {config.get_cuda_compute_capability()}")

    # Get recommendations
    cpu_threads = config.get_recommended_cpu_threads()
    gpu_layers = config.get_recommended_gpu_layers()
"""

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class HardwareInfo:
    """Hardware information dataclass."""

    cpu_cores: int = 0
    cpu_threads: int = 0
    cuda_available: bool = False
    cuda_device_count: int = 0
    cuda_memory_mb: int = 0
    cuda_compute_capability: int = 0
    opencl_available: bool = False
    opencl_device_count: int = 0
    total_ram_mb: int = 0
    available_ram_mb: int = 0


class HardwareConfig:
    """
    Hardware configuration and auto-detection.

    This class provides hardware detection and configuration recommendations
    for optimal inference performance.

    Example:
        >>> config = HardwareConfig()
        >>> config.detect_all()
        >>> print(f"CUDA available: {config.is_cuda_available()}")
        >>> print(f"Recommended CPU threads: {config.get_recommended_cpu_threads()}")
    """

    def __init__(self):
        """Initialize hardware config."""
        self._lib: Optional[ctypes.CDLL] = None
        self._info = HardwareInfo()
        self._initialized = False
        self._load_library()

    def _load_library(self) -> None:
        """Load hardware_config.dll if available."""
        lib_dir = Path(__file__).parent.parent.parent / "plugins" / "common"
        lib_path = lib_dir / "hardware_config.dll"

        if lib_path.exists():
            try:
                # Add CUDA to DLL search path
                self._add_cuda_to_search_path()
                self._lib = ctypes.CDLL(str(lib_path))
                self._initialized = True
            except Exception as e:
                print(f"[WARN] Failed to load hardware_config.dll: {e}")
                self._lib = None
        else:
            print(f"[WARN] hardware_config.dll not found at {lib_path}")
            self._lib = None

    def _add_cuda_to_search_path(self) -> None:
        """Add CUDA bin directory to DLL search path (Windows)."""
        if os.name != "nt":
            return

        cuda_paths = [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin",
        ]

        for cuda_path in cuda_paths:
            if os.path.exists(cuda_path):
                try:
                    ctypes.windll.kernel32.SetDllDirectoryW(cuda_path)
                except Exception:
                    pass
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(cuda_path)
                    except Exception:
                        pass
                os.environ["PATH"] = cuda_path + ";" + os.environ.get("PATH", "")
                break

    def detect_all(self) -> HardwareInfo:
        """Detect all hardware components."""
        if self._lib:
            try:
                self._lib.detect_all_hardware()
            except Exception:
                pass
        self._refresh_info()
        return self._info

    def detect_cpu(self) -> None:
        """Detect CPU information."""
        if self._lib:
            try:
                self._lib.detect_cpu()
            except Exception:
                pass
        self._refresh_info()

    def detect_cuda(self) -> None:
        """Detect CUDA GPUs."""
        if self._lib:
            try:
                self._lib.detect_cuda()
            except Exception:
                pass
        self._refresh_info()

    def detect_opencl(self) -> None:
        """Detect OpenCL devices."""
        if self._lib:
            try:
                self._lib.detect_opencl()
            except Exception:
                pass
        self._refresh_info()

    def _refresh_info(self) -> None:
        """Refresh hardware info from DLL."""
        if not self._lib:
            # Return defaults
            self._info.cpu_cores = os.cpu_count() or 4
            self._info.cpu_threads = self._info.cpu_cores
            return

        try:
            # CPU
            self._info.cpu_cores = os.cpu_count() or 4
            self._info.cpu_threads = self.get_recommended_cpu_threads()

            # CUDA
            self._info.cuda_available = self.is_cuda_available()
            self._info.cuda_device_count = self.get_cuda_device_count()
            self._info.cuda_memory_mb = self.get_cuda_memory_mb()
            self._info.cuda_compute_capability = self.get_cuda_compute_capability()

            # RAM
            self._info.total_ram_mb = self.get_total_ram_mb()
            self._info.available_ram_mb = self.get_available_ram_mb()
        except Exception:
            pass

    def is_cuda_available(self) -> bool:
        """Check if CUDA is available."""
        if self._lib:
            try:
                self._lib.is_cuda_available.restype = ctypes.c_int
                return bool(self._lib.is_cuda_available())
            except Exception:
                pass
        return False

    def get_cuda_device_count(self) -> int:
        """Get number of CUDA devices."""
        if self._lib:
            try:
                self._lib.get_cuda_device_count.restype = ctypes.c_int
                return self._lib.get_cuda_device_count()
            except Exception:
                pass
        return 0

    def get_cuda_memory_mb(self) -> int:
        """Get CUDA device memory in MB."""
        if self._lib:
            try:
                self._lib.get_cuda_memory_mb.restype = ctypes.c_size_t
                return self._lib.get_cuda_memory_mb()
            except Exception:
                pass
        return 0

    def get_cuda_compute_capability(self) -> int:
        """Get CUDA compute capability (e.g., 61 for sm_61)."""
        if self._lib:
            try:
                self._lib.get_cuda_compute_capability.restype = ctypes.c_int
                return self._lib.get_cuda_compute_capability()
            except Exception:
                pass
        return 0

    def get_recommended_cpu_threads(self) -> int:
        """Get recommended number of CPU threads."""
        if self._lib:
            try:
                self._lib.get_recommended_cpu_threads.restype = ctypes.c_int
                return self._lib.get_recommended_cpu_threads()
            except Exception:
                pass
        return max(1, os.cpu_count() or 4)

    def get_recommended_gpu_layers(self) -> int:
        """Get recommended number of layers to offload to GPU."""
        if self._lib:
            try:
                self._lib.get_recommended_gpu_layers.restype = ctypes.c_int
                return self._lib.get_recommended_gpu_layers()
            except Exception:
                pass
        return 0

    def get_total_ram_mb(self) -> int:
        """Get total system RAM in MB."""
        if self._lib:
            try:
                self._lib.get_total_system_ram_mb.restype = ctypes.c_uint64
                return self._lib.get_total_system_ram_mb()
            except Exception:
                pass
        # Fallback: estimate from psutil or os
        try:
            import psutil
            return int(psutil.virtual_memory().total / (1024 * 1024))
        except Exception:
            return 16384  # Default 16GB

    def get_available_ram_mb(self) -> int:
        """Get available system RAM in MB."""
        if self._lib:
            try:
                self._lib.get_available_ram_mb.restype = ctypes.c_uint64
                return self._lib.get_available_ram_mb()
            except Exception:
                pass
        # Fallback
        try:
            import psutil
            return int(psutil.virtual_memory().available / (1024 * 1024))
        except Exception:
            return 8192  # Default 8GB

    def get_info(self) -> HardwareInfo:
        """Get hardware information."""
        if not self._initialized:
            self.detect_all()
        return self._info

    def __repr__(self) -> str:
        """String representation."""
        if not self._initialized:
            self.detect_all()

        return (
            f"HardwareConfig(cpu_cores={self._info.cpu_cores}, "
            f"cuda={self._info.cuda_available}, "
            f"cuda_devices={self._info.cuda_device_count}, "
            f"ram_mb={self._info.total_ram_mb})"
        )


# Singleton
_hardware_config: Optional[HardwareConfig] = None


def get_hardware_config() -> HardwareConfig:
    """
    Get or create hardware config singleton.

    Returns:
        HardwareConfig instance
    """
    global _hardware_config
    if _hardware_config is None:
        _hardware_config = HardwareConfig()
    return _hardware_config


def reset_hardware_config() -> None:
    """Reset hardware config singleton."""
    global _hardware_config
    _hardware_config = None


__all__ = [
    "HardwareConfig",
    "HardwareInfo",
    "get_hardware_config",
    "reset_hardware_config",
]
