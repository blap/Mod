"""
DEPRECATED: Este arquivo será removido.

Use agora: inference_pio.plugins.cpu.utils.cpp_loader_wrappers

Este módulo foi movido para utils/ como parte da migração para plugin autocontido.
"""

# Importar do novo local autocontido
from .utils.cpp_loader_wrappers import (
    CppLazyTensorLoader,
    CppSafetensorsReader,
    CppTensorPreprocessor,
    LoaderStats,
    TensorResult,
    check_cpp_availability,
)

__all__ = [
    "CppSafetensorsReader",
    "CppLazyTensorLoader",
    "CppTensorPreprocessor",
    "TensorResult",
    "LoaderStats",
    "check_cpp_availability",
]
