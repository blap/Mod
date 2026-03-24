"""
Interfaces Base para Plugins do Inference-PIO

Este módulo define as interfaces abstratas que todos os plugins devem seguir:
- IPlugin: Interface base para TODOS os plugins de hardware
- IGPUPlugin: Interface para plugins GPU com operações de memória e kernels

Estas interfaces garantem compatibilidade com o sistema de plugins do
Inference-PIO e permitem descoberta dinâmica via registry.

Exemplo de uso:
    >>> from inference_pio.plugins.interfaces import IPlugin, IGPUPlugin
    >>> class MyPlugin(IPlugin):
    ...     def initialize(self):
    ...         return True
    ...     def cleanup(self):
    ...         pass
    ...     def get_device_info(self):
    ...         return {"device": "cpu"}
"""

from .i_plugin import IPlugin
from .i_gpu_plugin import IGPUPlugin

__all__ = ["IPlugin", "IGPUPlugin"]
