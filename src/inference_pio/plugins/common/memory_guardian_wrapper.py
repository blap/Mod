#!/usr/bin/env python3
"""
Memory Guardian Wrapper - Python interface for C++ memory monitoring.

SEM FALLBACK - DLL e OBRIGATORIA.
"""

import ctypes
import os

_lib = None
_DLL_PATH = None


def _load_library():
    """
    Load memory_guardian.dll - SEM FALLBACK.

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    global _lib, _DLL_PATH

    if _lib is not None:
        return _lib

    # Procurar DLL no diretorio atual
    lib_path = os.path.join(os.path.dirname(__file__), "memory_guardian.dll")

    if not os.path.exists(lib_path):
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== MEMORY ERROR - DLL NAO ENCONTRADA                      ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Required DLL not found: memory_guardian.dll\n"
            f"\n"
            f"Expected path: {lib_path}\n"
            f"\n"
            f"This DLL is REQUIRED for memory monitoring and protection.\n"
            f"Cannot continue without memory_guardian.dll.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Ensure all DLLs are built and in:\n"
            f"     {os.path.dirname(__file__)}\n"
            f"  2. Run build script: python scripts/build_dlls.py\n"
            f"  3. Check that C++ build completed successfully\n"
            f"\n"
            f"{'=' * 70}\n"
        )

    try:
        _lib = ctypes.CDLL(lib_path)
        _DLL_PATH = lib_path

        # Setup function signatures
        _lib.get_process_memory_mb.argtypes = []
        _lib.get_process_memory_mb.restype = ctypes.c_uint64

        _lib.is_allocation_safe.argtypes = [ctypes.c_uint64]
        _lib.is_allocation_safe.restype = ctypes.c_int

        _lib.print_memory_status.argtypes = []
        _lib.print_memory_status.restype = None

        _lib.force_gc.argtypes = []
        _lib.force_gc.restype = None

        _lib.get_adaptive_batch_size.argtypes = [ctypes.c_int]
        _lib.get_adaptive_batch_size.restype = ctypes.c_int

        _lib.is_memory_critical.argtypes = []
        _lib.is_memory_critical.restype = ctypes.c_int

        _lib.raise_memory_error.argtypes = [ctypes.c_char_p]
        _lib.raise_memory_error.restype = None

        # Novas funcoes - Protecao de Memoria Dinamica
        _lib.get_total_system_ram_mb.argtypes = []
        _lib.get_total_system_ram_mb.restype = ctypes.c_uint64

        _lib.get_available_ram_mb.argtypes = []
        _lib.get_available_ram_mb.restype = ctypes.c_uint64

        _lib.get_hardware_class.argtypes = []
        _lib.get_hardware_class.restype = ctypes.c_int

        _lib.get_memory_limit_mb.argtypes = []
        _lib.get_memory_limit_mb.restype = ctypes.c_uint64

        _lib.get_adaptive_batch_size.argtypes = [ctypes.c_int]
        _lib.get_adaptive_batch_size.restype = ctypes.c_int

        _lib.print_hardware_info.argtypes = []
        _lib.print_hardware_info.restype = None

        _lib.initialize_memory_guardian.argtypes = []
        _lib.initialize_memory_guardian.restype = None

        return _lib
    except OSError as e:
        raise RuntimeError(
            f"\n{'=' * 70}\n"
            f"=== MEMORY ERROR - FALHA AO CARREGAR DLL                   ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Failed to load memory_guardian.dll\n"
            f"\n"
            f"Path: {lib_path}\n"
            f"Error: {e}\n"
            f"\n"
            f"This DLL is REQUIRED for memory monitoring and protection.\n"
            f"Cannot continue without memory_guardian.dll.\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Check if DLL is corrupted - rebuild if necessary\n"
            f"  2. Ensure all dependencies are installed\n"
            f"  3. Run: python scripts/build_dlls.py\n"
            f"\n"
            f"{'=' * 70}\n"
        )


def get_memory_mb():
    """Get current process memory usage in MB."""
    lib = _load_library()  # SEM FALLBACK - erro se DLL faltar
    return lib.get_process_memory_mb()


def is_allocation_safe(size_bytes):
    """
    Check if allocation is safe - SEM FALLBACK.

    Raises:
        RuntimeError: Se DLL nao estiver disponivel
    """
    lib = _load_library()  # SEM FALLBACK
    return lib.is_allocation_safe(size_bytes) == 1


def print_status():
    """Print memory status."""
    lib = _load_library()  # SEM FALLBACK
    lib.print_memory_status()


def force_gc():
    """Force garbage collection."""
    lib = _load_library()  # SEM FALLBACK
    lib.force_gc()


def is_critical():
    """Check if memory usage is critical."""
    lib = _load_library()  # SEM FALLBACK
    return lib.is_memory_critical() == 1


def raise_memory_error(context: str):
    """
    Raise memory error from C++ - SEM FALLBACK.

    Args:
        context: Error context description
    """
    lib = _load_library()  # SEM FALLBACK
    lib.raise_memory_error(context.encode("utf-8"))


# =============================================================================
# NOVAS FUNCOES - Protecao de Memoria Dinamica e Adaptativa
# =============================================================================


def get_total_ram_mb():
    """
    Obter RAM total do sistema em MB.

    Returns:
        int: RAM total em MB, ou 0 se indisponivel
    """
    lib = _load_library()
    if lib:
        return lib.get_total_system_ram_mb()
    return 0


def get_available_ram_mb():
    """
    Obter RAM disponível atual em MB.

    Returns:
        int: RAM disponível em MB, ou 0 se indisponivel
    """
    lib = _load_library()
    if lib:
        return lib.get_available_ram_mb()
    return 0


def get_hardware_class():
    """
    Classificar hardware: 0=baixo, 1=médio, 2=alto.

    Returns:
        int: Classe de hardware
            - 0: baixo (2-4GB RAM)
            - 1: médio (4-8GB RAM)
            - 2: alto (8GB+ RAM)
    """
    lib = _load_library()
    if lib:
        return lib.get_hardware_class()
    return 1  # Fallback: médio


def get_memory_limit_mb():
    """
    Obter limite de memória dinâmico baseado em hardware.

    Returns:
        int: Limite de memória em MB
            - Baixo hardware: 30% da RAM total
            - Médio hardware: 50% da RAM total
            - Alto hardware: 70% da RAM total
            - Fallback: 1500 MB
    """
    lib = _load_library()
    if lib:
        return lib.get_memory_limit_mb()
    return 1500  # Fallback


def get_adaptive_batch_size(base_size):
    """
    Obter batch size ajustado baseado em memória disponível.

    Ajusta em tempo real:
        - <10% disponível: batch size = 1 (crítico)
        - <30% disponível: batch size = base / 4
        - <50% disponível: batch size = base / 2
        - >=50% disponível: batch size = base (completo)

    Args:
        base_size: Batch size base desejado

    Returns:
        int: Batch size ajustado
    """
    lib = _load_library()
    if lib:
        return lib.get_adaptive_batch_size(base_size)
    return base_size


def print_hardware_info():
    """
    Imprimir informações completas de hardware e memória.

    Inclui:
        - RAM total do sistema
        - RAM disponível atual
        - Uso atual do processo
        - Classe de hardware
        - Limite de memória dinâmico
        - Status (OK/CRITICAL)
    """
    lib = _load_library()
    if lib:
        lib.print_hardware_info()


def initialize():
    """
    Inicializar Memory Guardian com detecção de hardware.

    Deve ser chamado uma vez no startup da aplicação.
    Imprime informações de hardware e configura limites dinâmicos.
    """
    lib = _load_library()
    if lib:
        lib.initialize_memory_guardian()


# Auto-check on import - SEM FALLBACK
if __name__ == "__main__":
    print("=== Memory Guardian Test - Dynamic Memory Protection ===")
    print()

    # Inicializar
    initialize()

    # Testar novas funcoes
    print("Testing new functions:")
    print(f"  Total RAM: {get_total_ram_mb()} MB ({get_total_ram_mb() / 1024:.1f} GB)")
    print(f"  Available RAM: {get_available_ram_mb()} MB")
    print(f"  Hardware Class: {get_hardware_class()} (0=low, 1=medium, 2=high)")
    print(f"  Memory Limit: {get_memory_limit_mb()} MB")
    print(f"  Current Memory: {get_memory_mb()} MB")
    print(f"  Is Critical: {is_critical()}")
    print(f"  Adaptive Batch (base=16): {get_adaptive_batch_size(16)}")
    print()
    print_status()
