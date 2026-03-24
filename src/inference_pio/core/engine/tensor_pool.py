"""
=============================================================================
TENSOR POOL MODULE - MEMORY POOL FOR TENSOR REUSE
=============================================================================

Módulo dedicado para gerenciamento de pool de tensores.
Este arquivo foi separado do backend.py para melhor organização
e manutenibilidade.

Funcionalidades:
- Singleton memory pool para reutilização de tensores
- Thread-safe com lock protection
- Integração automática com Tensor.__del__()
- Estatísticas de pool hits/misses

Autor: Inference PIO Team
Data: 2026-02-27
=============================================================================
"""

import logging
import threading
from contextlib import contextmanager
from typing import Dict, List, Optional

# Import centralized logging
try:
    from ...utils.logging_utils import get_logger, log_debug, log_info

    LOGGING_AVAILABLE = True
except ImportError:
    LOGGING_AVAILABLE = False

    def log_debug(module, message):
        pass

    def log_info(module, message):
        pass

    def get_logger(name):
        return logging.getLogger(name)


logger = get_logger(__name__)


class TensorPool:
    """
    Singleton memory pool para reutilização de tensores.

    Reduz overhead de allocatesção ao reciclar tensores em vez de liberá-los.
    Thread-safe com proteção por lock.

    Features:
    - acquire(shape, device): Obtém tensor do pool ou creates new
    - release(tensor): Retorna tensor ao pool para reuso
    - clear(): Esvazia o pool
    - Automatic integration with Tensor.__del__()

    Performance:
    - Pool hit: ~10x mais rápido que nova allocatesção
    - Target: 30% mais rápido em workloads iterativos
    """

    _instance: Optional["TensorPool"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "TensorPool":
        """Singleton pattern - ensure only one pool instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize pool storage (only once due to singleton)."""
        if self._initialized:
            return
        self._initialized = True
        self._pools: Dict[str, List] = {}  # key: "device:shape" -> list of tensors
        self._pool_lock = threading.Lock()
        self._stats = {"acquired": 0, "released": 0, "pool_hits": 0, "pool_misses": 0}
        self._max_pool_size = 1000  # Max tensors per shape bucket
        self._enabled = True

    @classmethod
    def get_instance(cls) -> "TensorPool":
        """Get the singleton pool instance."""
        return cls()

    @classmethod
    def disable(cls):
        """Disable pooling - all tensors will be allocated fresh."""
        instance = cls.get_instance()
        instance._enabled = False
        log_info("TensorPool", "Pooling disabled")

    @classmethod
    def enable(cls):
        """Enable pooling."""
        instance = cls.get_instance()
        instance._enabled = True
        log_info("TensorPool", "Pooling enabled")

    @classmethod
    def is_enabled(cls) -> bool:
        """Check if pooling is enabled."""
        instance = cls.get_instance()
        return instance._enabled

    def _make_key(self, shape: tuple, device: str) -> str:
        """Generate pool key from shape and device."""
        return f"{device}:{shape}"

    def acquire(self, shape: List[int], device: str = "cpu") -> Optional[object]:
        """
        Acquire a tensor from the pool or create new if not available.

        Args:
            shape: Shape of tensor needed
            device: Device for tensor ('cpu', 'cuda:0', etc.)

        Returns:
            Tensor from pool or None if not available

        Performance:
            - Pool hit: Returns immediately (~microseconds)
            - Pool miss: Caller should create new tensor
        """
        if not self._enabled:
            return None

        shape_tuple = tuple(shape)
        key = self._make_key(shape_tuple, device)

        with self._pool_lock:
            self._stats["acquired"] += 1

            if key in self._pools and len(self._pools[key]) > 0:
                tensor = self._pools[key].pop()
                # Verify tensor is still valid
                if hasattr(tensor, "_handle") and tensor._handle is not None:
                    self._stats["pool_hits"] += 1
                    log_debug("TensorPool", f"Pool HIT: {key}")
                    return tensor
                else:
                    # Tensor was freed, skip it
                    self._stats["pool_misses"] += 1

            self._stats["pool_misses"] += 1
            return None

    def release(self, tensor: object) -> bool:
        """
        Release a tensor back to the pool for reuse.

        Args:
            tensor: Tensor to release (must have valid shape/device)

        Returns:
            True if successfully released to pool, False if pool is full
        """
        if not self._enabled:
            return False

        if tensor is None:
            return False

        # Check if tensor has valid handle
        if hasattr(tensor, "_handle") and tensor._handle is None:
            return False

        # Get shape and device
        shape_tuple = tuple(tensor.shape) if hasattr(tensor, "shape") else None
        if shape_tuple is None:
            return False

        device = getattr(tensor, "device", "cpu")
        key = self._make_key(shape_tuple, device)

        with self._pool_lock:
            self._stats["released"] += 1

            if key not in self._pools:
                self._pools[key] = []

            if len(self._pools[key]) >= self._max_pool_size:
                # Pool is full, don't add more
                return False

            # Reset tensor data (fill with zeros) before returning to pool
            try:
                if hasattr(tensor, "fill"):
                    tensor.fill(0.0)
            except Exception as e:
                log_debug("TensorPool", f"Errorr resetting tensor: {e}")

            self._pools[key].append(tensor)
            log_debug("TensorPool", f"Pool RELEASE: {key} (pool size: {len(self._pools[key])})")
            return True

    def clear(self) -> int:
        """
        Clear all tensors from the pool.

        Returns:
            Number of tensors cleared
        """
        with self._pool_lock:
            total = sum(len(pool) for pool in self._pools.values())
            # Explicitly free all pooled tensors
            for key, pool in self._pools.items():
                for tensor in pool:
                    try:
                        if hasattr(tensor, "free"):
                            tensor.free()
                    except Exception:
                        pass
            self._pools.clear()
            log_info("TensorPool", f"Pool cleared: {total} tensors freed")
            return total

    def get_stats(self) -> Dict[str, int]:
        """
        Get pool statistics.

        Returns:
            Dictionary with pool statistics
        """
        with self._pool_lock:
            stats = self._stats.copy()
            stats["pool_size"] = sum(len(pool) for pool in self._pools.values())
            stats["pool_buckets"] = len(self._pools)

            # Calculateste hit rate
            if stats["acquired"] > 0:
                stats["hit_rate"] = stats["pool_hits"] / stats["acquired"]
            else:
                stats["hit_rate"] = 0.0

            return stats

    def reset_stats(self):
        """Reset pool statistics."""
        with self._pool_lock:
            self._stats = {"acquired": 0, "released": 0, "pool_hits": 0, "pool_misses": 0}

    def __len__(self) -> int:
        """Return total number of tensors in pool."""
        with self._pool_lock:
            return sum(len(pool) for pool in self._pools.values())

    def __repr__(self) -> str:
        """String representation of pool."""
        stats = self.get_stats()
        return (
            f"TensorPool(enabled={self._enabled}, "
            f"size={stats['pool_size']}, "
            f"hit_rate={stats['hit_rate']:.2%})"
        )


@contextmanager
def pool_disabled():
    """
    Context manager to temporarily disable pooling.

    Usage:
        with pool_disabled():
            # All tensors allocated here will not be pooled
            tensor = Tensor(...)
    """
    was_enabled = TensorPool.is_enabled()
    if was_enabled:
        TensorPool.disable()
    try:
        yield
    finally:
        if was_enabled:
            TensorPool.enable()


@contextmanager
def pool_stats_context():
    """
    Context manager to measure pool statistics during execution.

    Usage:
        with pool_stats_context() as stats:
            # Run some operations
            pass
        print(f"Pool hits: {stats['pool_hits']}")
    """
    pool = TensorPool.get_instance()
    initial_stats = pool.get_stats()
    try:
        yield initial_stats
    finally:
        final_stats = pool.get_stats()
        delta = {key: final_stats[key] - initial_stats[key] for key in initial_stats}
        log_info("TensorPool", f"Stats delta: {delta}")


# Backward compatibility - export for imports from backend
__all__ = ["TensorPool", "pool_disabled", "pool_stats_context"]
