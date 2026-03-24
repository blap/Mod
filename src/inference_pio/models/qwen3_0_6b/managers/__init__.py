"""
Gerenciadores do Modelo Qwen3-0.6B

Módulo autocontido - importa apenas de:
- core/engine/backend.py (Tensor, Module)
"""

from .kv_cache import KVCacheManager
from .memory import MemoryManager

__all__ = ["KVCacheManager", "MemoryManager"]
