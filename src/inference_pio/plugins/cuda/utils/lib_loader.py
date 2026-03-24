"""
CUDA Plugin - Library Loader

Re-exports load_backend_lib from cpu/utils for shared library loading.
"""

from inference_pio.plugins.cpu.utils.lib_loader import load_backend_lib

__all__ = ["load_backend_lib"]
