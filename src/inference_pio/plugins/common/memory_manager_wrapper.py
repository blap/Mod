"""
Memory Manager Wrapper - Usa memory_manager.dll existente.

ZERO dependências externas.
Wrapper para memory_manager.dll.

Usage:
    from inference_pio.plugins.common.memory_manager_wrapper import (
        check_memory_pressure,
        free_low_priority,
        get_memory_stats
    )

    # Verificar pressão de memória
    pressure = check_memory_pressure()

    # Liberar tensores de baixa prioridade
    free_low_priority()

    # Obter estatísticas
    stats = get_memory_stats()
"""

import ctypes
from pathlib import Path
from typing import Any, Dict

# Get the directory of this file
_lib_dir = Path(__file__).parent
_memory_manager = None


def _load_memory_manager():
    """Carregar memory_manager.dll."""
    global _memory_manager
    lib_path = _lib_dir / "memory_manager.dll"
    if lib_path.exists():
        try:
            _memory_manager = ctypes.CDLL(str(lib_path))

            # Setup function signatures
            _memory_manager.memory_manager_check_pressure.argtypes = [ctypes.c_void_p]
            _memory_manager.memory_manager_check_pressure.restype = ctypes.c_int

            _memory_manager.memory_manager_free_low_priority.argtypes = [ctypes.c_void_p]
            _memory_manager.memory_manager_free_low_priority.restype = None

            _memory_manager.memory_manager_get_stats.argtypes = [ctypes.c_void_p]
            _memory_manager.memory_manager_get_stats.restype = ctypes.c_void_p

            return True
        except Exception as e:
            print(f"[WARN] Failed to load memory_manager.dll: {e}")
    return False


# Try to load on import
_load_memory_manager()


def check_memory_pressure() -> int:
    """
    Verificar pressão de memória.

    Returns:
        0 = NORMAL (< 80%)
        1 = HIGH (80-90%)
        2 = CRITICAL (90-95%)
        3 = SEVERE (> 95%)
    """
    if _memory_manager:
        return _memory_manager.memory_manager_check_pressure(None)
    return 0


def free_low_priority():
    """Liberar tensores de baixa prioridade."""
    if _memory_manager:
        _memory_manager.memory_manager_free_low_priority(None)


def get_memory_stats() -> Dict[str, Any]:
    """
    Obter estatísticas de memória.

    Returns:
        Dictionary with memory statistics
    """
    if _memory_manager:
        try:
            _memory_manager.memory_manager_get_stats(None)
            return {"available": True}
        except Exception:
            pass
    return {"available": False}


__all__ = [
    "check_memory_pressure",
    "free_low_priority",
    "get_memory_stats",
]
