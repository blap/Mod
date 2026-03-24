"""
Mixins para Qwen3-VL-2B - Consolidação de métodos duplicados

Este módulo fornece mixins para eliminar código duplicado nas classes
de otimização do Qwen3-VL-2B, seguindo o princípio DRY (Don't Repeat Yourself).

Mixins disponíveis:
- StatsResetMixin: Fornece método reset_stats() para resetar estatísticas
- ClearMixin: Fornece método clear() para limpar caches/buffers e resetar stats

Usage:
    >>> from inference_pio.models.qwen3_vl_2b.utils.mixins import (
    ...     StatsResetMixin, ClearMixin
    ... )
    >>>
    >>> class MyOptimizedModel(StatsResetMixin, ClearMixin):
    ...     def __init__(self):
    ...         self.stats = {'counter': 0, 'accuracy': 0.0}
    ...         self.cache = {}
"""

from typing import Any, Dict


class StatsResetMixin:
    """
    Mixin para reset de estatísticas de otimização.

    Fornece um método genérico reset_stats() que reseta todos os atributos
    numéricos do dicionário stats para zero.

    Attributes:
        stats: Dicionário de estatísticas com valores numéricos (int ou float)

    Example:
        >>> class MyModel(StatsResetMixin):
        ...     def __init__(self):
        ...         self.stats = {'iterations': 0, 'loss': 0.0, 'accuracy': 0.0}
        >>>
        >>> model = MyModel()
        >>> model.stats['iterations'] = 100
        >>> model.reset_stats()
        >>> print(model.stats)
        {'iterations': 0.0, 'loss': 0.0, 'accuracy': 0.0}
    """

    stats: Dict[str, Any]

    def reset_stats(self) -> Dict[str, Any]:
        """
        Reset all statistics to zero.

        Itera sobre todas as chaves do dicionário stats e reseta os valores
        numéricos (int ou float) para 0.0. Valores não numéricos são mantidos.

        Returns:
            Dicionário stats após o reset
        """
        if hasattr(self, "stats"):
            for key in self.stats:
                if isinstance(self.stats[key], (int, float)):
                    self.stats[key] = 0.0
        return self.stats


class ClearMixin:
    """
    Mixin para limpeza de caches e buffers.

    Fornece um método genérico clear() que limpa caches, buffers e reseta
    as estatísticas. Requer que a classe tenha StatsResetMixin ou método
    reset_stats() definido.

    Attributes:
        cache: Dicionário ou objeto com método clear()
        buffer: Dicionário ou objeto com método clear()

    Example:
        >>> class MyCachedModel(ClearMixin, StatsResetMixin):
        ...     def __init__(self):
        ...         self.cache = {'key': 'value'}
        ...         self.buffer = []
        ...         self.stats = {'counter': 10}
        >>>
        >>> model = MyCachedModel()
        >>> model.clear()
        >>> print(model.cache)
        {}
    """

    cache: Any
    buffer: Any

    def clear(self) -> None:
        """
        Clear all caches, buffers, and reset stats.

        Limpa:
        - cache: Se existir e tiver método clear(), chama clear()
        - buffer: Se existir e tiver método clear(), chama clear()
        - stats: Chama reset_stats() para resetar estatísticas

        Note:
            Este método requer que reset_stats() esteja disponível.
            Use StatsResetMixin como mixin pai ou implemente reset_stats().
        """
        # Clear caches
        if hasattr(self, "cache"):
            if hasattr(self.cache, "clear"):
                self.cache.clear()

        if hasattr(self, "buffer"):
            if hasattr(self.buffer, "clear"):
                self.buffer.clear()

        # Reset stats
        self.reset_stats()


__all__ = [
    "StatsResetMixin",
    "ClearMixin",
]
