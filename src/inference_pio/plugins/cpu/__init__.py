"""
Plugin CPU Autocontido para Inference-PIO

Este plugin é completamente autocontido e não importa nada de:
- common/
- plugins/cuda/ ou plugins/opencl/
- models/

Importa apenas:
- core/engine/backend.py (Tensor, Module)
- plugins/base/interface.py (IPlugin)
"""

from .plugin import CPUPlugin

__all__ = ["CPUPlugin"]
