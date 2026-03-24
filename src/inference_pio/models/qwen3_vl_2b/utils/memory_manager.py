#!/usr/bin/env python3
"""
MemoryManager - Componente especializado para gerenciamento de memória.

Este módulo extrai a lógica de gerenciamento de memória do Qwen3VLGenerator
para um componente reutilizável e testável.

Uso:
    from inference_pio.models.qwen3_vl_2b.utils.memory_manager import MemoryManager

    manager = MemoryManager()
    limit = manager.get_memory_limit_mb()
    batch_size = manager.calculate_adaptive_batch_size(base_size=16)
    mem_info = manager.monitor_during_generation(config, generator)

Features:
    - Integração com Memory Guardian (C++) quando disponível
    - Fallback para implementação Python pura
    - Logging estruturado para debugging
    - Callbacks customizáveis para eventos de memória
    - Type hints completos para melhor IDE support
"""

import gc
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Importar Memory Guardian - com fallback seguro
try:
    from inference_pio.plugins.common.memory_guardian_wrapper import (
        get_adaptive_batch_size,
        get_available_ram_mb,
        get_memory_limit_mb,
        get_memory_mb,
    )
    from inference_pio.plugins.common.memory_guardian_wrapper import (
        initialize as initialize_memory_guardian,
    )
    from inference_pio.plugins.common.memory_guardian_wrapper import (
        is_critical,
    )

    MEMORY_GUARDIAN_AVAILABLE = True
    logger.debug("Memory Guardian disponível")
except (ImportError, RuntimeError) as e:
    logger.warning(f"Memory Guardian não disponível: {e}")
    MEMORY_GUARDIAN_AVAILABLE = False

    # Fallback functions
    def get_memory_mb():
        """Fallback: estimar memória do processo."""
        try:
            import os

            # Usar resource para obter memória do processo (Unix)
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            return usage.ru_maxrss / 1024  # KB para MB (Linux)
        except ImportError:
            try:
                # Windows: ru_maxrss já está em KB
                import resource

                usage = resource.getrusage(resource.RUSAGE_SELF)
                return usage.ru_maxrss / 1024
            except Exception:
                return 0.0

    def get_available_ram_mb():
        """Fallback: estimar RAM disponível."""
        try:
            from inference_pio.core.engine.system_utils import virtual_memory

            mem = virtual_memory()
            return mem["available"] / (1024 * 1024)
        except Exception:
            return 0.0

    def get_memory_limit_mb():
        """Fallback: limite conservador."""
        return 1500

    def get_adaptive_batch_size(base_size: int) -> int:
        """Fallback: retornar batch size base."""
        return base_size

    def is_critical() -> bool:
        """Fallback: nunca crítico."""
        return False

    def initialize_memory_guardian():
        """Fallback: no-op."""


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

    Integração com Memory Guardian:
        - Usa DLL C++ memory_guardian.dll quando disponível
        - Fallback para implementação Python pura se DLL indisponível
        - Mantém MESMOS thresholds e comportamento em ambos os casos

    Exemplo:
        >>> manager = MemoryManager()
        >>> limit = manager.get_memory_limit_mb()
        >>> print(f"Limite de memória: {limit}MB")
        >>> batch_size = manager.calculate_adaptive_batch_size(base_size=16)
        >>> print(f"Batch size recomendado: {batch_size}")
    """

    # Thresholds de ajuste de batch size (preservados do Qwen3VLGenerator)
    BATCH_SIZE_CRITICAL_THRESHOLD = 10  # <10% disponível: batch = 1
    BATCH_SIZE_LOW_THRESHOLD = 30  # <30% disponível: batch = base / 4
    BATCH_SIZE_MODERATE_THRESHOLD = 50  # <50% disponível: batch = base / 2

    # Thresholds de monitoramento (preservados do Qwen3VLGenerator)
    MONITOR_CRITICAL_THRESHOLD = 90  # >90% uso: ação crítica
    MONITOR_HIGH_THRESHOLD = 70  # >70% uso: reduzir speculative
    MONITOR_MODERATE_THRESHOLD = 50  # >50% uso: apenas log

    # Intervalo padrão de monitoramento
    DEFAULT_MONITOR_INTERVAL = 5  # tokens

    def __init__(self):
        """
        Inicializar gerenciador de memória.

        Configura:
            - Disponibilidade do Memory Guardian
            - Logging estruturado
            - Callbacks padrão
        """
        logger.info("Inicializando MemoryManager...")

        # Verificar disponibilidade do Memory Guardian
        self.memory_guardian_available = self._check_memory_guardian()
        logger.info(f"Memory Guardian disponível: {self.memory_guardian_available}")

        # Inicializar Memory Guardian se disponível
        if self.memory_guardian_available:
            try:
                initialize_memory_guardian()
                logger.info("Memory Guardian inicializado com sucesso")
            except Exception as e:
                logger.warning(f"Erro ao inicializar Memory Guardian: {e}")
                self.memory_guardian_available = False

        # Callbacks customizáveis
        self._on_memory_critical: Optional[Callable[[MemoryStatus], None]] = None
        self._on_memory_high: Optional[Callable[[MemoryStatus], None]] = None
        self._on_memory_moderate: Optional[Callable[[MemoryStatus], None]] = None

        logger.info("✓ MemoryManager inicializado")
        logger.info(
            f"  Memory Guardian: {'ATIVO' if self.memory_guardian_available else 'INATIVO (fallback Python)'}"
        )

    def get_memory_limit_mb(self) -> float:
        """
        Obter limite de memória em MB.

        Obtém o limite de memória dinâmico baseado em hardware:
            - Baixo hardware (2-4GB RAM): 30% da RAM total
            - Médio hardware (4-8GB RAM): 50% da RAM total
            - Alto hardware (8GB+ RAM): 70% da RAM total

        Returns:
            float: Limite de memória em MB

        Example:
            >>> manager = MemoryManager()
            >>> limit = manager.get_memory_limit_mb()
            >>> print(f"Limite: {limit}MB")
            3072.0
        """
        try:
            limit = get_memory_limit_mb()
            logger.debug(f"Limite de memória obtido: {limit}MB")
            return float(limit)
        except Exception as e:
            logger.warning(f"Erro ao obter limite de memória: {e}")
            return 1500.0  # Fallback seguro

    def calculate_adaptive_batch_size(
        self, base_size: int = 16, available_memory_mb: Optional[float] = None
    ) -> int:
        """
        Calcular batch size baseado em memória disponível.

        Ajusta o batch size em tempo real baseado na memória disponível:
            - <10% disponível: batch_size = 1 (crítico)
            - <30% disponível: batch_size = base_size / 4
            - <50% disponível: batch_size = base_size / 2
            - >=50% disponível: batch_size = base_size (completo)

        Args:
            base_size: Batch size base desejado (default: 16)
            available_memory_mb: Memória disponível em MB (opcional)
                Se None, usa valor do Memory Guardian

        Returns:
            int: Batch size ajustado (mínimo 1)

        Example:
            >>> manager = MemoryManager()
            >>> batch = manager.calculate_adaptive_batch_size(base_size=16)
            >>> print(f"Batch size: {batch}")
            8
        """
        try:
            # Se Memory Guardian disponível, usar implementação C++
            if self.memory_guardian_available:
                adjusted = get_adaptive_batch_size(base_size)
                logger.debug(f"Batch size ajustado (Memory Guardian): {base_size} → {adjusted}")
                return max(1, adjusted)

            # Fallback Python: calcular manualmente
            if available_memory_mb is None:
                available_mb = get_available_ram_mb()
                limit_mb = self.get_memory_limit_mb()
            else:
                available_mb = available_memory_mb
                limit_mb = self.get_memory_limit_mb()

            if limit_mb <= 0:
                logger.warning("Limite de memória inválido, usando batch size base")
                return base_size

            # Calcular percentual disponível
            available_percent = (available_mb / limit_mb) * 100

            # Aplicar thresholds (preservados do Qwen3VLGenerator)
            if available_percent < self.BATCH_SIZE_CRITICAL_THRESHOLD:
                # Crítico: batch size = 1
                logger.warning(
                    f"Memória crítica ({available_percent:.1f}% disponível): "
                    f"batch size reduzido para 1"
                )
                return 1

            elif available_percent < self.BATCH_SIZE_LOW_THRESHOLD:
                # Baixo: batch size = base / 4
                adjusted = max(1, base_size // 4)
                logger.info(
                    f"Memória baixa ({available_percent:.1f}% disponível): "
                    f"batch size reduzido para {adjusted}"
                )
                return adjusted

            elif available_percent < self.BATCH_SIZE_MODERATE_THRESHOLD:
                # Moderado: batch size = base / 2
                adjusted = max(1, base_size // 2)
                logger.debug(
                    f"Memória moderada ({available_percent:.1f}% disponível): "
                    f"batch size reduzido para {adjusted}"
                )
                return adjusted

            else:
                # Suficiente: batch size completo
                logger.debug(
                    f"Memória suficiente ({available_percent:.1f}% disponível): "
                    f"batch size completo {base_size}"
                )
                return base_size

        except Exception as e:
            logger.warning(f"Erro ao calcular batch size adaptativo: {e}")
            return base_size

    def monitor_during_generation(
        self, config: Any, generator: Any, interval_tokens: int = 5
    ) -> Dict[str, float]:
        """
        Monitorar memória durante geração.

        Monitora o uso de memória a cada N tokens gerados e ajusta
        configurações automaticamente para prevenir OOM:

        Ações baseadas em uso de memória:
            - >90% do limite: reduzir batch para 1 (crítico)
            - >70% do limite: reduzir speculative decoding
            - >50% do limite: manter configurações atuais
            - <50% do limite: apenas log

        Args:
            config: Objeto de configuração com atributo batch_size
            generator: Objeto generator com atributo draft_model
            interval_tokens: Intervalo de monitoramento em tokens (default: 5)

        Returns:
            Dict com informações de memória:
                - vram_used: VRAM usada em MB
                - ram_used: RAM usada em MB
                - vram_percent: Percentual de VRAM usada (0-100)
                - ram_percent: Percentual de RAM usada (0-100)

        Example:
            >>> manager = MemoryManager()
            >>> for i in range(max_tokens):
            ...     if i % 5 == 0:
            ...         mem_info = manager.monitor_during_generation(config, generator)
            ...         print(f"VRAM: {mem_info['vram_used']:.0f}MB ({mem_info['vram_percent']:.1f}%)")
        """
        # Obter status atual
        status = self.get_memory_status()

        # Preparar resultado
        result = {
            'vram_used': status.current_mb,
            'ram_used': status.available_mb,
            'vram_percent': status.usage_percent,
            'ram_percent': (status.current_mb / status.limit_mb * 100) if status.limit_mb > 0 else 0.0,
        }

        logger.debug(
            f"Monitoramento: {status.current_mb:.0f}MB / {status.limit_mb:.0f}MB "
            f"({status.usage_percent:.1f}%)"
        )

        # Verificar thresholds e acionar callbacks
        if status.usage_percent > self.MONITOR_CRITICAL_THRESHOLD:
            # Crítico: >90%
            logger.warning(
                f"⚠️ MEMÓRIA CRÍTICA ({status.usage_percent:.1f}%): "
                f"reduzindo batch size para 1"
            )

            # Reduzir batch size para 1
            if hasattr(config, "batch_size"):
                config.batch_size = 1
            if hasattr(generator, "config") and hasattr(generator.config, "batch_size"):
                generator.config.batch_size = 1

            # Acionar callback
            if self._on_memory_critical:
                self._on_memory_critical(status)

        elif status.usage_percent > self.MONITOR_HIGH_THRESHOLD:
            # Alto: >70%
            logger.warning(
                f"⚠️ Memória alta ({status.usage_percent:.1f}%): "
                f"reduzindo speculative decoding"
            )

            # Reduzir speculative k
            if hasattr(generator, "draft_model") and isinstance(generator.draft_model, dict):
                if "k" in generator.draft_model and generator.draft_model["k"] > 2:
                    generator.draft_model["k"] = 2
                    logger.debug("Speculative k reduzido para 2")

            # Acionar callback
            if self._on_memory_high:
                self._on_memory_high(status)

        elif status.usage_percent > self.MONITOR_MODERATE_THRESHOLD:
            # Moderado: >50%
            logger.debug(f"Memória moderada ({status.usage_percent:.1f}%)")

            # Acionar callback
            if self._on_memory_moderate:
                self._on_memory_moderate(status)

        return result

    def get_memory_status(self) -> MemoryStatus:
        """
        Obter status atual de memória.

        Returns:
            MemoryStatus: Status completo de memória

        Example:
            >>> manager = MemoryManager()
            >>> status = manager.get_memory_status()
            >>> print(f"Uso: {status.current_mb:.0f}MB ({status.usage_percent:.1f}%)")
        """
        try:
            current_mb = float(get_memory_mb())
            available_mb = float(get_available_ram_mb())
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
        except Exception as e:
            logger.warning(f"Erro ao obter status de memória: {e}")
            return MemoryStatus(
                current_mb=0.0,
                available_mb=0.0,
                limit_mb=1500.0,
                usage_percent=0.0,
                is_critical=False,
            )

    def set_callbacks(
        self,
        on_critical: Optional[Callable[[MemoryStatus], None]] = None,
        on_high: Optional[Callable[[MemoryStatus], None]] = None,
        on_moderate: Optional[Callable[[MemoryStatus], None]] = None,
    ) -> None:
        """
        Configurar callbacks para eventos de memória.

        Args:
            on_critical: Callback quando uso > 90%
            on_high: Callback quando uso > 70%
            on_moderate: Callback quando uso > 50%

        Example:
            >>> def on_critical(status):
            ...     print(f"CRÍTICO: {status.usage_percent:.1f}%")
            >>> manager.set_callbacks(on_critical=on_critical)
        """
        self._on_memory_critical = on_critical
        self._on_memory_high = on_high
        self._on_memory_moderate = on_moderate
        logger.debug("Callbacks de memória configurados")

    def force_gc(self) -> None:
        """
        Forçar garbage collection.

        Útil para liberar memória antes de operações grandes.

        Example:
            >>> manager = MemoryManager()
            >>> manager.force_gc()
        """
        try:
            gc.collect()
            logger.debug("Garbage collection forçado")
        except Exception as e:
            logger.warning(f"Erro ao forçar garbage collection: {e}")

    def is_allocation_safe(self, size_bytes: int) -> bool:
        """
        Verificar se alocação de memória é segura.

        Args:
            size_bytes: Tamanho da alocação em bytes

        Returns:
            bool: True se alocação é segura

        Example:
            >>> manager = MemoryManager()
            >>> if manager.is_allocation_safe(100 * 1024 * 1024):
            ...     # Alocar 100MB
        """
        try:
            status = self.get_memory_status()
            available_bytes = status.available_mb * 1024 * 1024

            # Verificar se há memória suficiente com margem de 20%
            safety_margin = 0.8
            safe_size = available_bytes * safety_margin

            is_safe = size_bytes <= safe_size
            logger.debug(
                f"Alocação de {size_bytes / (1024 * 1024):.1f}MB: "
                f"{'SEGURA' if is_safe else 'NÃO SEGURA'} "
                f"(disponível: {safe_size / (1024 * 1024):.1f}MB)"
            )
            return is_safe

        except Exception as e:
            logger.warning(f"Erro ao verificar segurança de alocação: {e}")
            return False

    def _check_memory_guardian(self) -> bool:
        """
        Verificar se Memory Guardian está disponível.

        Returns:
            bool: True se Memory Guardian disponível

        Note:
            Este método é interno e usado durante inicialização.
        """
        return MEMORY_GUARDIAN_AVAILABLE

    def _get_available_ram_mb(self) -> float:
        """
        Obter RAM disponível em MB.

        Returns:
            float: RAM disponível em MB

        Note:
            Este método é interno e usado para cálculos de batch size.
        """
        try:
            return float(get_available_ram_mb())
        except Exception as e:
            logger.warning(f"Erro ao obter RAM disponível: {e}")
            return 0.0


__all__ = ["MemoryManager", "MemoryStatus"]
