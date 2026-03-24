"""
MemoryManager - Componente especializado para gerenciamento de memória.

Este módulo extrai a lógica de gerenciamento de memória para um componente
reutilizável e testável dentro da estrutura autocontida do Qwen3-VL-2B.
"""

import gc
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class MemoryStatus:
    """
    Status atual de memória.

    Attributes:
        current_mb: Uso atual de memória em MB
        available_mb: Memória disponível em MB
        limit_mb: Limite de memória em MB
        usage_percent: Percentual de uso (0-100)
        is_critical: True se memória crítica
    """

    current_mb: float
    available_mb: float
    limit_mb: float
    usage_percent: float
    is_critical: bool


class MemoryManager:
    """
    Gerenciador de memória para inferência.

    Responsável por:
        - Obter limites de memória dinâmicos baseados em hardware
        - Calcular batch size adaptativo baseado em memória disponível
        - Monitorar memória durante geração e ajustar configurações
        - Fornecer callbacks para eventos de memória
    """

    # Thresholds de ajuste de batch size
    BATCH_SIZE_CRITICAL_THRESHOLD = 10  # <10% disponível: batch = 1
    BATCH_SIZE_LOW_THRESHOLD = 30  # <30% disponível: batch = base / 4
    BATCH_SIZE_MODERATE_THRESHOLD = 50  # <50% disponível: batch = base / 2

    # Thresholds de monitoramento
    MONITOR_CRITICAL_THRESHOLD = 90  # >90% uso: ação crítica
    MONITOR_HIGH_THRESHOLD = 70  # >70% uso: reduzir speculative
    MONITOR_MODERATE_THRESHOLD = 50  # >50% uso: apenas log

    def __init__(self, max_memory_gb: float = 16.0):
        """
        Inicializar gerenciador de memória.

        Args:
            max_memory_gb: Maximum memory in GB (default: 16.0)
        """
        self.max_memory_bytes = int(max_memory_gb * 1024**3)
        self.allocated = 0
        logger.info(f"MemoryManager initialized with max {max_memory_gb}GB")

    def allocate(self, bytes: int) -> bool:
        """
        Allocate memory.

        Args:
            bytes: Number of bytes to allocate

        Returns:
            True if allocation successful, False if out of memory
        """
        if self.allocated + bytes <= self.max_memory_bytes:
            self.allocated += bytes
            logger.debug(f"Allocated {bytes} bytes, total: {self.allocated}")
            return True
        logger.warning(f"Allocation failed: requested {bytes}, available {self.max_memory_bytes - self.allocated}")
        return False

    def free(self, bytes: int):
        """
        Free memory.

        Args:
            bytes: Number of bytes to free
        """
        self.allocated = max(0, self.allocated - bytes)
        logger.debug(f"Freed {bytes} bytes, total: {self.allocated}")

    def get_usage(self) -> dict:
        """
        Get memory usage statistics.

        Returns:
            Dict with allocated_bytes, max_bytes, usage_percent
        """
        return {
            "allocated_bytes": self.allocated,
            "max_bytes": self.max_memory_bytes,
            "usage_percent": (self.allocated / self.max_memory_bytes) * 100 if self.max_memory_bytes > 0 else 0,
        }

    def get_memory_limit_mb(self) -> float:
        """
        Get memory limit in MB.

        Returns:
            Memory limit in MB
        """
        return self.max_memory_bytes / (1024 * 1024)

    def calculate_adaptive_batch_size(
        self, base_size: int = 16, available_memory_mb: Optional[float] = None
    ) -> int:
        """
        Calculate batch size based on available memory.

        Args:
            base_size: Base batch size (default: 16)
            available_memory_mb: Available memory in MB (optional)

        Returns:
            Adjusted batch size
        """
        if available_memory_mb is None:
            available_mb = self.get_memory_status().available_mb
        else:
            available_mb = available_memory_mb

        limit_mb = self.get_memory_limit_mb()

        if limit_mb <= 0:
            return base_size

        available_percent = (available_mb / limit_mb) * 100

        if available_percent < self.BATCH_SIZE_CRITICAL_THRESHOLD:
            return 1
        elif available_percent < self.BATCH_SIZE_LOW_THRESHOLD:
            return max(1, base_size // 4)
        elif available_percent < self.BATCH_SIZE_MODERATE_THRESHOLD:
            return max(1, base_size // 2)
        else:
            return base_size

    def get_memory_status(self) -> MemoryStatus:
        """
        Get current memory status.

        Returns:
            MemoryStatus object
        """
        try:
            # Usar resource para obter memória do processo
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            current_mb = usage.ru_maxrss / 1024  # KB para MB

            from inference_pio.core.engine.system_utils import virtual_memory
            mem = virtual_memory()
            available_mb = mem["available"] / (1024 * 1024)
        except Exception:
            current_mb = self.allocated / (1024 * 1024)
            available_mb = (self.max_memory_bytes - self.allocated) / (1024 * 1024)

        limit_mb = self.get_memory_limit_mb()
        usage_percent = (current_mb / limit_mb * 100) if limit_mb > 0 else 0
        is_critical = usage_percent > self.MONITOR_CRITICAL_THRESHOLD

        return MemoryStatus(
            current_mb=current_mb,
            available_mb=available_mb,
            limit_mb=limit_mb,
            usage_percent=usage_percent,
            is_critical=is_critical,
        )

    def monitor_during_generation(
        self, config: Any, generator: Any, interval_tokens: int = 5
    ) -> None:
        """
        Monitor memory during generation.

        Args:
            config: Configuration object with batch_size attribute
            generator: Generator object with draft_model attribute
            interval_tokens: Monitoring interval in tokens
        """
        status = self.get_memory_status()

        if status.usage_percent > self.MONITOR_CRITICAL_THRESHOLD:
            logger.warning(f"Critical memory: {status.usage_percent:.1f}%")
            if hasattr(config, "batch_size"):
                config.batch_size = 1
        elif status.usage_percent > self.MONITOR_HIGH_THRESHOLD:
            logger.warning(f"High memory: {status.usage_percent:.1f}%")
            if hasattr(generator, "draft_model") and isinstance(generator.draft_model, dict):
                if "k" in generator.draft_model and generator.draft_model["k"] > 2:
                    generator.draft_model["k"] = 2

    def force_gc(self) -> None:
        """Force garbage collection."""
        gc.collect()
        logger.debug("Garbage collection forced")

    def is_allocation_safe(self, size_bytes: int) -> bool:
        """
        Check if memory allocation is safe.

        Args:
            size_bytes: Size of allocation in bytes

        Returns:
            True if allocation is safe
        """
        status = self.get_memory_status()
        available_bytes = status.available_mb * 1024 * 1024
        safety_margin = 0.8
        safe_size = available_bytes * safety_margin
        return size_bytes <= safe_size


__all__ = ["MemoryManager", "MemoryStatus"]
