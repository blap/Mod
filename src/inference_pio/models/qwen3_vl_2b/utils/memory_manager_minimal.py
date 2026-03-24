"""
MemoryManager - Implementação mínima para testes TDD

Implementação em Python puro sem dependências externas.
Usada pelos testes em test_managers.py
"""

import gc
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class MemoryStatus:
    """Status atual de memória."""
    current_mb: float
    available_mb: float
    limit_mb: float
    usage_percent: float
    is_critical: bool


class MemoryManager:
    """
    Gerenciador de memória para inferência.
    
    Implementação mínima em Python puro para testes.
    """

    def __init__(self, max_memory_mb: float = 1024.0):
        """
        Inicializar gerenciador de memória.
        
        Args:
            max_memory_mb: Limite máximo de memória em MB
        """
        self.max_memory_mb = max_memory_mb
        self._allocated_mb = 0.0
    
    def get_memory_limit_mb(self) -> float:
        """
        Obter limite de memória em MB.
        
        Returns:
            float: Limite de memória
        """
        return self.max_memory_mb
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Obter estatísticas de memória.
        
        Returns:
            Dict[str, Any]: Estatísticas
        """
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            # Linux: ru_maxrss em KB, Windows: já em KB
            current_mb = usage.ru_maxrss / 1024.0
        except Exception:
            current_mb = self._allocated_mb
        
        available_mb = max(0, self.max_memory_mb - current_mb)
        usage_percent = (current_mb / self.max_memory_mb * 100) if self.max_memory_mb > 0 else 0
        is_critical = usage_percent > 90
        
        return {
            "current_mb": current_mb,
            "available_mb": available_mb,
            "limit_mb": self.max_memory_mb,
            "usage_percent": usage_percent,
            "is_critical": is_critical,
        }
    
    def cleanup(self) -> None:
        """
        Limpar memória.
        
        Força garbage collection e reseta alocação.
        """
        gc.collect()
        self._allocated_mb = 0.0
    
    def allocate(self, size_mb: float) -> bool:
        """
        Alocar memória.
        
        Args:
            size_mb: Tamanho em MB para alocar
            
        Returns:
            bool: True se sucesso, False se exceder limite
        """
        if self._allocated_mb + size_mb > self.max_memory_mb:
            return False
        self._allocated_mb += size_mb
        return True
    
    def deallocate(self, size_mb: float) -> None:
        """
        Liberar memória.
        
        Args:
            size_mb: Tamanho em MB para liberar
        """
        self._allocated_mb = max(0, self._allocated_mb - size_mb)
    
    def get_status(self) -> MemoryStatus:
        """
        Obter status completo de memória.
        
        Returns:
            MemoryStatus: Status atual
        """
        stats = self.get_stats()
        return MemoryStatus(
            current_mb=stats["current_mb"],
            available_mb=stats["available_mb"],
            limit_mb=stats["limit_mb"],
            usage_percent=stats["usage_percent"],
            is_critical=stats["is_critical"],
        )
