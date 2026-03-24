"""
Interfaces Base para Plugins CUDA do Inference-PIO

Este módulo define as interfaces abstratas que o plugin CUDA deve seguir:
- IPlugin: Interface base para TODOS os plugins de hardware
- IGPUPlugin: Interface para plugins GPU com operações de memória e kernels

Estas interfaces são copiadas de plugins/base/ para tornar o plugin CUDA
completamente autocontido, sem dependências externas.

Exemplo de uso:
    >>> from inference_pio.plugins.cuda.interfaces import IPlugin, IGPUPlugin
    >>> class CUDASpecificPlugin(IPlugin, IGPUPlugin):
    ...     def initialize(self):
    ...         return True
    ...     def cleanup(self):
    ...         pass
    ...     def get_device_info(self):
    ...         return {"device": "cuda:0"}
"""

from .i_plugin import IPlugin
from .i_gpu_plugin import IGPUPlugin

__all__ = ["IPlugin", "IGPUPlugin"]
