"""
Utilitários do Modelo Qwen3-0.6B

Módulo autocontido - importa apenas de:
- core/engine/backend.py (Tensor, Module)
"""

from .tokenizer import Qwen3Tokenizer

__all__ = ["Qwen3Tokenizer"]
