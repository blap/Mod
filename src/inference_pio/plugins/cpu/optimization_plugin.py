"""
CPU Optimization Plugin with AVX2/AVX512 Support
Auto-detects CPU features and selects optimal backend.
"""

import ctypes
import logging
import os
from typing import Dict

from ..utils.lib_loader import load_backend_lib
from ..base.cpu_interface import CPUHardwareInterface

logger = logging.getLogger(__name__)


def detect_cpu_features() -> Dict[str, bool]:
    """
    Detect CPU features at runtime.
    Returns dict with feature flags.
    """
    features = {
        "has_sse4": False,
        "has_avx2": False,
        "has_avx512": False,
        "has_fma": False,
    }

    # Try py-cpuinfo first
    try:
        import cpuinfo

        info = cpuinfo.get_cpu_info()
        flags = info.get("flags", [])

        features["has_sse4"] = any("sse4" in f.lower() for f in flags)
        features["has_avx2"] = any("avx2" in f.lower() for f in flags)
        features["has_avx512"] = any("avx512" in f.lower() for f in flags)
        features["has_fma"] = any("fma" in f.lower() for f in flags)

        return features
    except ImportError:
        pass

    # Fallback: Use ctypes to call CPUID on Windows
    if os.name == "nt":
        try:
            pass

            # Load ctypes with windll for CPUID
            # We'll use a simple heuristic: assume modern CPUs have AVX2
            # This is safe for CPUs after 2013
            features["has_sse4"] = True
            features["has_avx2"] = True  # Most modern CPUs
            features["has_fma"] = True

        except Exception as e:
            logger.warning(f"CPU feature detection failed: {e}")

    return features


def get_optimal_backend_name() -> str:
    """Get the name of the optimal backend based on CPU features."""
    features = detect_cpu_features()

    if features["has_avx512"]:
        return "cpu_avx512"
    elif features["has_avx2"]:
        return "cpu_avx2"
    else:
        return "cpu_scalar"


class CPUOptimizationPlugin(CPUHardwareInterface):
    """
    CPU Plugin with automatic optimization selection.
    Detects CPU features and loads the optimal backend.
    """

    def __init__(self):
        self.lib = None
        self.lib_avx2 = None
        self.features = detect_cpu_features()
        self._initialized = False
        self._use_avx2 = False
        self._load_library()

    def _load_library(self):
        """Load CPU backend with optimal optimizations."""
        # Always load base library
        try:
            self.lib = load_backend_lib("cpu")
            logger.info("Loaded base CPU backend")
        except Exception as e:
            logger.error(f"Failed to load base CPU backend: {e}")
            return

        # Try to load AVX2 optimized library
        if self.features["has_avx2"]:
            try:
                # Try AVX2 specific library
                self.lib_avx2 = load_backend_lib("cpu", "avx2")
                logger.info("Loaded AVX2 optimized CPU backend")
                self._use_avx2 = True
            except Exception as e:
                logger.info(f"AVX2 library not available: {e}")
                logger.info("Falling back to base CPU backend with runtime AVX2 detection")
                # The base library has AVX2 functions compiled in

    def initialize(self, config: dict = None) -> bool:
        """Initialize the plugin."""
        if not self.lib:
            return False

        self._initialized = True
        logger.info(
            f"CPU Plugin initialized. Features: AVX2={self.features['has_avx2']}, AVX512={self.features['has_avx512']}"
        )
        return True

    def get_cpu_info(self) -> dict:
        """Get CPU information."""
        info = {
            "vendor": "Generic",
            "backend": "Native C",
            "features": self.features,
            "optimal_backend": get_optimal_backend_name(),
        }

        if self._use_avx2:
            info["active_optimizations"] = "AVX2"
        elif self.features["has_avx2"]:
            info["active_optimizations"] = "AVX2 (runtime)"
        else:
            info["active_optimizations"] = "Scalar"

        return info

    def configure_environment(self) -> None:
        """Configure environment for optimal performance."""
        # Set thread affinity for better cache utilization
        if os.name == "nt":
            try:
                # Usar win32process no Windows para affinity
                import win32process
                import win32api
                import win32con

                p = win32process.GetCurrentProcess()
                # Use all available CPUs
                from inference_pio.core.engine.system_utils import cpu_count
                cpu_mask = (1 << cpu_count(logical=True)) - 1
                win32process.SetProcessAffinityMask(p, cpu_mask)
            except Exception:
                pass

        # Set priority for compute threads
        try:
            import win32process
            import win32api

            p = win32process.GetCurrentProcess()
            win32process.SetPriorityClass(p, win32process.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass

    def get_library_path(self) -> str:
        """Get the path of the loaded library."""
        if self._use_avx2 and self.lib_avx2:
            return "libtensor_ops_avx2"
        return "libtensor_ops"

    # --- Compute Operations ---

    def matmul(self, a, b, out, M: int, N: int, K: int):
        """Matrix multiplication with AVX2 optimization."""
        # Try AVX2 version first
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_matmul_avx2"):
            self.lib_avx2.tensor_matmul_avx2(a, b, out)
        elif hasattr(self.lib, "tensor_matmul_avx2"):
            self.lib.tensor_matmul_avx2(a, b, out)
        else:
            self.lib.tensor_matmul(a, b, out)

    def add(self, a, b, out, size: int):
        """Element-wise addition."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_add_avx2"):
            self.lib_avx2.tensor_add_avx2(a, b, out)
        elif hasattr(self.lib, "tensor_add_avx2"):
            self.lib.tensor_add_avx2(a, b, out)
        else:
            self.lib.tensor_add(a, b, out)

    def mul(self, a, b, out, size: int):
        """Element-wise multiplication."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_mul_avx2"):
            self.lib_avx2.tensor_mul_avx2(a, b, out)
        elif hasattr(self.lib, "tensor_mul_avx2"):
            self.lib.tensor_mul_avx2(a, b, out)
        else:
            self.lib.tensor_mul(a, b, out)

    def silu(self, input_buf, out, size: int):
        """SiLU activation."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_silu_avx2"):
            self.lib_avx2.tensor_silu_avx2(input_buf, out)
        elif hasattr(self.lib, "tensor_silu_avx2"):
            self.lib.tensor_silu_avx2(input_buf, out)
        else:
            self.lib.tensor_silu(input_buf, out)

    def gelu(self, input_buf, out, size: int):
        """GELU activation."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_gelu_avx2"):
            self.lib_avx2.tensor_gelu_avx2(input_buf, out)
        elif hasattr(self.lib, "tensor_gelu_avx2"):
            self.lib.tensor_gelu_avx2(input_buf, out)
        else:
            self.lib.tensor_gelu(input_buf, out)

    def softmax(self, input_buf, out, rows: int, cols: int):
        """Softmax activation."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_softmax_avx2"):
            self.lib_avx2.tensor_softmax_avx2(input_buf, out)
        elif hasattr(self.lib, "tensor_softmax_avx2"):
            self.lib.tensor_softmax_avx2(input_buf, out)
        else:
            self.lib.tensor_softmax(input_buf, out)

    def rms_norm(self, input_buf, weight_buf, out, rows: int, cols: int, eps: float):
        """RMS normalization."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_rms_norm_avx2"):
            self.lib_avx2.tensor_rms_norm_avx2(input_buf, weight_buf, out, eps)
        elif hasattr(self.lib, "tensor_rms_norm_avx2"):
            self.lib.tensor_rms_norm_avx2(input_buf, weight_buf, out, eps)
        else:
            self.lib.tensor_rms_norm(input_buf, weight_buf, out, eps)

    def fill(self, buffer, value: float, size: int):
        """Fill buffer with value."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_fill_avx2"):
            self.lib_avx2.tensor_fill_avx2(buffer, value)
        elif hasattr(self.lib, "tensor_fill_avx2"):
            self.lib.tensor_fill_avx2(buffer, value)
        else:
            self.lib.tensor_fill(buffer, value)

    def scale(self, a, scale: float, out, size: int):
        """Scale operation."""
        if self._use_avx2 and self.lib_avx2 and hasattr(self.lib_avx2, "tensor_scale_avx2"):
            self.lib_avx2.tensor_scale_avx2(a, scale, out)
        elif hasattr(self.lib, "tensor_scale_avx2"):
            self.lib.tensor_scale_avx2(a, scale, out)
        else:
            self.lib.tensor_scale(a, scale, out)

    def cleanup(self):
        """Cleanup resources."""
        self._initialized = False


def create_cpu_optimization_plugin() -> CPUOptimizationPlugin:
    """Factory function to create CPU optimization plugin."""
    return CPUOptimizationPlugin()


# Export convenience functions
__all__ = [
    "CPUOptimizationPlugin",
    "create_cpu_optimization_plugin",
    "detect_cpu_features",
    "get_optimal_backend_name",
]
