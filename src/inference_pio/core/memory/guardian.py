#!/usr/bin/env python3
"""
Memory Guardian - Core Module

Memory monitoring and protection utilities.
This is the core generic module for memory management.

Features:
- Process memory monitoring
- Allocation safety checks
- Adaptive batch sizing
- Memory pressure detection
- Hardware-aware limits

Usage:
    from inference_pio.core.memory import MemoryGuardian, get_memory_guardian

    # Get singleton
    guardian = get_memory_guardian()

    # Check memory
    current_mb = guardian.get_memory_mb()
    if guardian.is_critical():
        print("Memory critical!")

    # Check allocation safety
    if guardian.is_allocation_safe(1024 * 1024 * 100):  # 100MB
        print("Safe to allocate")

    # Get adaptive batch size
    batch_size = guardian.get_adaptive_batch_size(max_batch=16)
"""

import ctypes
import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class MemoryStats:
    """Memory statistics dataclass."""

    process_memory_mb: int = 0
    total_ram_mb: int = 0
    available_ram_mb: int = 0
    memory_limit_mb: int = 0
    is_critical: bool = False
    hardware_class: int = 0


class MemoryGuardian:
    """
    Memory guardian for monitoring and protection.

    Provides memory monitoring, safety checks, and adaptive limits
    based on hardware capabilities.

    Example:
        >>> guardian = MemoryGuardian()
        >>> print(f"Memory usage: {guardian.get_memory_mb()} MB")
        >>> if guardian.is_allocation_safe(1024 * 1024 * 500):
        ...     print("Safe to allocate 500MB")
    """

    def __init__(self):
        """Initialize memory guardian."""
        self._lib: Optional[ctypes.CDLL] = None
        self._stats = MemoryStats()
        self._initialized = False
        self._load_library()

    def _load_library(self) -> None:
        """Load memory_guardian.dll if available."""
        lib_dir = Path(__file__).parent.parent.parent / "plugins" / "common"
        lib_path = lib_dir / "memory_guardian.dll"

        if lib_path.exists():
            try:
                self._lib = ctypes.CDLL(str(lib_path))
                self._setup_signatures()
                self._initialized = True
            except Exception as e:
                print(f"[WARN] Failed to load memory_guardian.dll: {e}")
                self._lib = None
        else:
            print(f"[WARN] memory_guardian.dll not found at {lib_path}")
            self._lib = None

    def _setup_signatures(self) -> None:
        """Setup ctypes function signatures."""
        if not self._lib:
            return

        try:
            # Core functions
            self._lib.get_process_memory_mb.argtypes = []
            self._lib.get_process_memory_mb.restype = ctypes.c_uint64

            self._lib.is_allocation_safe.argtypes = [ctypes.c_uint64]
            self._lib.is_allocation_safe.restype = ctypes.c_int

            self._lib.print_memory_status.argtypes = []
            self._lib.print_memory_status.restype = None

            self._lib.force_gc.argtypes = []
            self._lib.force_gc.restype = None

            self._lib.is_memory_critical.argtypes = []
            self._lib.is_memory_critical.restype = ctypes.c_int

            # Advanced functions
            self._lib.get_total_system_ram_mb.argtypes = []
            self._lib.get_total_system_ram_mb.restype = ctypes.c_uint64

            self._lib.get_available_ram_mb.argtypes = []
            self._lib.get_available_ram_mb.restype = ctypes.c_uint64

            self._lib.get_memory_limit_mb.argtypes = []
            self._lib.get_memory_limit_mb.restype = ctypes.c_uint64

            self._lib.get_hardware_class.argtypes = []
            self._lib.get_hardware_class.restype = ctypes.c_int

            self._lib.get_adaptive_batch_size.argtypes = [ctypes.c_int]
            self._lib.get_adaptive_batch_size.restype = ctypes.c_int
        except Exception as e:
            print(f"[WARN] Failed to setup signatures: {e}")

    def get_memory_mb(self) -> int:
        """Get current process memory usage in MB."""
        if self._lib:
            try:
                return self._lib.get_process_memory_mb()
            except Exception:
                pass

        # Fallback: use psutil or os
        try:
            import psutil
            return int(psutil.Process().memory_info().rss / (1024 * 1024))
        except Exception:
            return 0

    def is_allocation_safe(self, size_bytes: int) -> bool:
        """
        Check if allocation is safe.

        Args:
            size_bytes: Size of allocation in bytes

        Returns:
            True if allocation is safe
        """
        if self._lib:
            try:
                return self._lib.is_allocation_safe(size_bytes) == 1
            except Exception:
                pass

        # Fallback: simple heuristic
        available = self.get_available_ram_mb()
        size_mb = size_bytes / (1024 * 1024)
        return size_mb < (available * 0.5)  # Use max 50% of available

    def is_critical(self) -> bool:
        """Check if memory is critical."""
        if self._lib:
            try:
                return self._lib.is_memory_critical() == 1
            except Exception:
                pass

        # Fallback: check if using > 90% of RAM
        stats = self.get_stats()
        if stats.total_ram_mb > 0:
            return (stats.process_memory_mb / stats.total_ram_mb) > 0.9
        return False

    def print_status(self) -> None:
        """Print memory status."""
        if self._lib:
            try:
                self._lib.print_memory_status()
                return
            except Exception:
                pass

        # Fallback: print basic info
        stats = self.get_stats()
        print(f"Memory Status:")
        print(f"  Process: {stats.process_memory_mb} MB")
        print(f"  Total RAM: {stats.total_ram_mb} MB")
        print(f"  Available: {stats.available_ram_mb} MB")
        print(f"  Limit: {stats.memory_limit_mb} MB")
        print(f"  Critical: {stats.is_critical}")

    def force_gc(self) -> None:
        """Force garbage collection."""
        if self._lib:
            try:
                self._lib.force_gc()
                return
            except Exception:
                pass

        # Fallback: Python gc
        gc.collect()

    def get_adaptive_batch_size(self, max_batch: int = 16) -> int:
        """
        Get adaptive batch size based on memory pressure.

        Args:
            max_batch: Maximum batch size

        Returns:
            Recommended batch size
        """
        if self._lib:
            try:
                return self._lib.get_adaptive_batch_size(max_batch)
            except Exception:
                pass

        # Fallback: simple heuristic
        stats = self.get_stats()
        if stats.available_ram_mb < 2048:
            return max(1, max_batch // 4)
        elif stats.available_ram_mb < 4096:
            return max(1, max_batch // 2)
        return max_batch

    def get_total_ram_mb(self) -> int:
        """Get total system RAM in MB."""
        if self._lib:
            try:
                return self._lib.get_total_system_ram_mb()
            except Exception:
                pass

        # Fallback
        try:
            import psutil
            return int(psutil.virtual_memory().total / (1024 * 1024))
        except Exception:
            return 16384

    def get_available_ram_mb(self) -> int:
        """Get available system RAM in MB."""
        if self._lib:
            try:
                return self._lib.get_available_ram_mb()
            except Exception:
                pass

        # Fallback
        try:
            import psutil
            return int(psutil.virtual_memory().available / (1024 * 1024))
        except Exception:
            return 8192

    def get_memory_limit_mb(self) -> int:
        """Get memory limit in MB (hardware-aware)."""
        if self._lib:
            try:
                return self._lib.get_memory_limit_mb()
            except Exception:
                pass

        # Fallback: 75% of total RAM
        total = self.get_total_ram_mb()
        return int(total * 0.75)

    def get_hardware_class(self) -> int:
        """
        Get hardware class.

        Returns:
            0: Low-end (< 8GB RAM)
            1: Mid-range (8-16GB RAM)
            2: High-end (> 16GB RAM)
        """
        if self._lib:
            try:
                return self._lib.get_hardware_class()
            except Exception:
                pass

        # Fallback
        total = self.get_total_ram_mb()
        if total < 8192:
            return 0
        elif total < 16384:
            return 1
        return 2

    def get_stats(self) -> MemoryStats:
        """Get memory statistics."""
        self._stats.process_memory_mb = self.get_memory_mb()
        self._stats.total_ram_mb = self.get_total_ram_mb()
        self._stats.available_ram_mb = self.get_available_ram_mb()
        self._stats.memory_limit_mb = self.get_memory_limit_mb()
        self._stats.is_critical = self.is_critical()
        self._stats.hardware_class = self.get_hardware_class()
        return self._stats

    def __repr__(self) -> str:
        """String representation."""
        stats = self.get_stats()
        return (
            f"MemoryGuardian(process_mb={stats.process_memory_mb}, "
            f"available_mb={stats.available_ram_mb}, "
            f"critical={stats.is_critical})"
        )


# Singleton
_memory_guardian: Optional[MemoryGuardian] = None


def get_memory_guardian() -> MemoryGuardian:
    """
    Get or create memory guardian singleton.

    Returns:
        MemoryGuardian instance
    """
    global _memory_guardian
    if _memory_guardian is None:
        _memory_guardian = MemoryGuardian()
    return _memory_guardian


def reset_memory_guardian() -> None:
    """Reset memory guardian singleton."""
    global _memory_guardian
    _memory_guardian = None


__all__ = [
    "MemoryGuardian",
    "MemoryStats",
    "get_memory_guardian",
    "reset_memory_guardian",
]
