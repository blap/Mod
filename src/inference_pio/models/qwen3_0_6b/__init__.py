"""
Qwen3-0.6B Model Package

Modelo autocontido - NÃO importa de:
- common/
- plugins/* (exceto IModelPlugin via injeção)
- Outros modelos

Importa apenas de:
- core/engine/backend.py (Tensor, Module)
- plugins/base/interface.py (IModelPlugin - via injeção)
"""

from .config import Qwen3_0_6BConfig, Qwen3_0_6bConfig, Qwen3_0_6B_DynamicConfig
from .model import Qwen3_0_6BModel, create_qwen3_0_6b_model
from .plugin import Qwen3_0_6BPlugin, create_qwen3_0_6b_plugin

__all__ = [
    # Config
    "Qwen3_0_6BConfig",
    "Qwen3_0_6bConfig",
    "Qwen3_0_6B_DynamicConfig",
    
    # Model
    "Qwen3_0_6BModel",
    "create_qwen3_0_6b_model",
    
    # Plugin
    "Qwen3_0_6BPlugin",
    "create_qwen3_0_6b_plugin",
]

# Metadata
__version__ = "1.0.0"
__author__ = "Alibaba Cloud"
__description__ = "Qwen3-0.6B autocontained model"
