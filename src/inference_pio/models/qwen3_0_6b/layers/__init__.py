"""
Camadas do Modelo Qwen3-0.6B

Módulo autocontido - importa apenas de:
- core/engine/backend.py (Tensor, Module)
"""

from .attention import Qwen3Attention
from .mlp import Qwen3MLP
from .norm import Qwen3RMSNorm

__all__ = ["Qwen3Attention", "Qwen3MLP", "Qwen3RMSNorm"]
