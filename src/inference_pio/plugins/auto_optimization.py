"""
Auto-Optimization Plugin
Automatically selects the best backend based on hardware detection.
Priority: CUDA > OpenCL Intel > OpenCL AMD > CPU AVX2 > CPU Scalar
"""

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


class AutoOptimizationPlugin:
    """
    Automatic backend selection plugin.
    Detects available hardware and selects optimal backend.
    """

    def __init__(self):
        self._initialized = False
        self._selected_backend = None
        self._backend_instance = None
        self._hardware_info = {}
        self._backend_priority = [
            "cuda",  # NVIDIA GPU (highest priority)
            "opencl:intel",  # Intel GPU
            "opencl:amd",  # AMD GPU
            "cpu_avx2",  # CPU with AVX2
            "cpu",  # CPU scalar (fallback)
        ]

    def detect_hardware(self) -> Dict[str, Any]:
        """
        Detect available hardware and capabilities.
        Returns comprehensive hardware information.
        """
        hardware = {
            "cuda": {"available": False, "devices": [], "errorr": None},
            "opencl_intel": {"available": False, "devices": [], "errorr": None},
            "opencl_amd": {"available": False, "devices": [], "errorr": None},
            "cpu": {
                "available": True,
                "cores": 0,
                "threads": 0,
                "has_avx2": False,
                "has_avx512": False,
            },
        }

        # Detect CUDA
        try:
            import subprocess

            result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                hardware["cuda"]["available"] = True
                for line in result.stdout.strip().split("\n"):
                    if "GPU" in line:
                        parts = line.split(":")
                        if len(parts) >= 2:
                            gpu_name = parts[1].split("(")[0].strip()
                            hardware["cuda"]["devices"].append({"name": gpu_name, "type": "NVIDIA"})
        except FileNotFoundError:
            hardware["cuda"]["errorr"] = "nvidia-smi not found"
        except Exception as e:
            hardware["cuda"]["errorr"] = str(e)

        # Detect OpenCL via ctypes (no pyopencl dependency)
        try:
            import ctypes
            import os
            
            # Try to load OpenCL library
            if os.name == 'nt':
                lib_names = ['OpenCL.dll']
            else:
                lib_names = ['libOpenCL.so', 'libOpenCL.so.1', 'libOpenCL.dylib']
            
            opencl_lib = None
            for lib_name in lib_names:
                try:
                    opencl_lib = ctypes.CDLL(lib_name)
                    break
                except (OSError, FileNotFoundError):
                    continue
            
            if opencl_lib is not None:
                # OpenCL library loaded successfully
                # Note: Detailed device enumeration would require clGetPlatformIDs
                # and clGetDeviceIDs calls via ctypes, which is complex.
                # For auto-optimization, we just note that OpenCL is available.
                hardware["opencl_intel"]["available"] = True
                hardware["opencl_amd"]["available"] = True
        except Exception as e:
            hardware["opencl_intel"]["errorr"] = str(e)
            hardware["opencl_amd"]["errorr"] = str(e)

        # Detect CPU
        try:
            from inference_pio.core.engine.system_utils import cpu_count

            hardware["cpu"]["cores"] = cpu_count(logical=False) or 1
            hardware["cpu"]["threads"] = cpu_count(logical=True) or 1
        except Exception:
            hardware["cpu"]["cores"] = 1
            hardware["cpu"]["threads"] = 1

        # Detect CPU features
        try:
            import cpuinfo

            info = cpuinfo.get_cpu_info()
            flags = info.get("flags", [])
            hardware["cpu"]["has_avx2"] = any("avx2" in f.lower() for f in flags)
            hardware["cpu"]["has_avx512"] = any("avx512" in f.lower() for f in flags)
        except ImportError:
            # Assume AVX2 for modern CPUs
            hardware["cpu"]["has_avx2"] = True

        self._hardware_info = hardware
        return hardware

    def select_best_backend(self) -> str:
        """
        Select the best available backend based on hardware.
        Returns the backend name.
        """
        hardware = self.detect_hardware()

        # Priority 1: CUDA
        if hardware["cuda"]["available"] and hardware["cuda"]["devices"]:
            logger.info("Selected backend: CUDA (NVIDIA GPU detected)")
            self._selected_backend = "cuda"
            return "cuda"

        # Priority 2: OpenCL Intel
        if hardware["opencl_intel"]["available"] and hardware["opencl_intel"]["devices"]:
            logger.info("Selected backend: OpenCL Intel")
            self._selected_backend = "opencl:intel"
            return "opencl:intel"

        # Priority 3: OpenCL AMD
        if hardware["opencl_amd"]["available"] and hardware["opencl_amd"]["devices"]:
            logger.info("Selected backend: OpenCL AMD")
            self._selected_backend = "opencl:amd"
            return "opencl:amd"

        # Priority 4: CPU with AVX2
        if hardware["cpu"]["available"] and hardware["cpu"]["has_avx2"]:
            logger.info("Selected backend: CPU AVX2")
            self._selected_backend = "cpu_avx2"
            return "cpu_avx2"

        # Priority 5: CPU Scalar (fallback)
        logger.info("Selected backend: CPU Scalar (fallback)")
        self._selected_backend = "cpu"
        return "cpu"

    def initialize(self, **kwargs) -> bool:
        """
        Initialize the plugin and select the best backend.
        """
        backend = self.select_best_backend()

        # Load the appropriate backend plugin
        try:
            if backend == "cuda":
                from ..cuda.sm61.plugin import CUDASM61Plugin

                self._backend_instance = CUDASM61Plugin()
            elif backend == "opencl:intel":
                from ..intel.base import IntelBasePlugin

                self._backend_instance = IntelBasePlugin()
            elif backend == "opencl:amd":
                from ..amd.base import AMDBasePlugin

                self._backend_instance = AMDBasePlugin()
            elif backend == "cpu_avx2":
                from .optimization_plugin import CPUOptimizationPlugin

                self._backend_instance = CPUOptimizationPlugin()
            else:
                from ..cpu.base import NativeCPUPlugin

                self._backend_instance = NativeCPUPlugin()

            # Initialize the backend
            if hasattr(self._backend_instance, "initialize"):
                result = self._backend_instance.initialize(**kwargs)
                if not result:
                    logger.warning(f"Backend {backend} initialization failed")
                    return False

            self._initialized = True
            logger.info(f"Auto-optimization plugin initialized with backend: {backend}")
            return True

        except Exception as e:
            logger.errorr(f"Failed to initialize backend {backend}: {e}")
            return False

    def get_backend_info(self) -> Dict[str, Any]:
        """Get information about the selected backend."""
        info = {
            "backend": self._selected_backend,
            "initialized": self._initialized,
            "hardware": self._hardware_info,
        }

        if self._backend_instance and hasattr(self._backend_instance, "get_device_info"):
            info["device"] = self._backend_instance.get_device_info()

        if self._backend_instance and hasattr(self._backend_instance, "get_cpu_info"):
            info["device"] = self._backend_instance.get_cpu_info()

        return info

    def get_backend_instance(self):
        """Get the underlying backend instance."""
        return self._backend_instance

    def cleanup(self):
        """Cleanup resources."""
        if self._backend_instance and hasattr(self._backend_instance, "cleanup"):
            self._backend_instance.cleanup()
        self._initialized = False


def create_auto_optimization_plugin() -> AutoOptimizationPlugin:
    """Factory function to create auto-optimization plugin."""
    return AutoOptimizationPlugin()


def get_recommended_backend() -> str:
    """
    Quick function to get the recommended backend without full initialization.
    """
    plugin = AutoOptimizationPlugin()
    return plugin.select_best_backend()


__all__ = [
    "AutoOptimizationPlugin",
    "create_auto_optimization_plugin",
    "get_recommended_backend",
]
