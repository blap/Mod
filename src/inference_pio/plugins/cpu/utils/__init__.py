"""
Utils package for CPU plugin.

Autocontido: Zero imports de plugins/common/
"""

from .cpp_loader_wrappers import (
    CppLazyTensorLoader,
    CppSafetensorsReader,
    CppTensorPreprocessor,
    LoaderStats,
    TensorResult,
    check_cpp_availability,
)
from .lib_loader import load_backend_lib

__all__ = [
    "load_backend_lib",
    "CppSafetensorsReader",
    "CppLazyTensorLoader",
    "CppTensorPreprocessor",
    "TensorResult",
    "LoaderStats",
    "check_cpp_availability",
]
