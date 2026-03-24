#!/usr/bin/env python3
"""
Memory Guardian - Sistema de Prevencao de Estouro de Memoria

Monitora uso de memoria e previne alocacoes que possam causar estouro.
"""

import gc
import os
import platform
import sys
from typing import Optional

# Limites de memoria (em MB)
MEMORY_LIMIT_MB = 1500  # Limite seguro para GPU 2GB
MEMORY_WARNING_MB = 1000
MEMORY_CHECK_INTERVAL = 10  # Checar a cada 10 operacoes

# Estado global
_memory_allocations = []
_operation_count = 0


class MemoryGuard:
    """
    Context manager para monitoramento e protecao de memoria.
    
    Usage:
        with MemoryGuard(max_memory_mb='auto') as guard:
            # operacoes que usam memoria
            result = heavy_computation()
            
            if guard.violation_occurred:
                logger.warning("Violacao de memoria detectada")
    
    Attributes:
        max_memory_mb: Limite de memoria em MB ('auto' para deteccao automatica)
        violation_occurred: True se violacao foi detectada
        current_usage_mb: Uso atual de memoria em MB
    """
    
    def __init__(self, max_memory_mb: str = 'auto'):
        """
        Inicializar MemoryGuard.
        
        Args:
            max_memory_mb: Limite de memoria em MB ou 'auto' para deteccao automatica
        """
        self.max_memory_mb = max_memory_mb
        self.violation_occurred = False
        self.current_usage_mb = 0.0
        self._initial_usage_mb = 0.0
        self._check_count = 0
        
        if max_memory_mb == 'auto':
            self.max_memory_mb = self._detect_auto_limit()
    
    def _detect_auto_limit(self) -> float:
        """
        Detectar limite de memoria automatico baseado em hardware.
        
        Returns:
            Limite de memoria em MB
        """
        try:
            # Tentar obter memoria total do sistema
            if platform.system() == 'Windows':
                import ctypes
                kernel32 = ctypes.windll.kernel32
                c_ulonglong = ctypes.c_ulonglong
                
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ('dwLength', ctypes.c_ulong),
                        ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', c_ulonglong),
                        ('ullAvailPhys', c_ulonglong),
                        ('ullTotalPageFile', c_ulonglong),
                        ('ullAvailPageFile', c_ulonglong),
                        ('ullTotalVirtual', c_ulonglong),
                        ('ullAvailVirtual', c_ulonglong),
                        ('ullAvailExtendedVirtual', c_ulonglong),
                    ]
                
                mem_status = MEMORYSTATUSEX()
                mem_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status))
                
                total_ram_mb = mem_status.ullTotalPhys / (1024 * 1024)
                # Usar 50% da RAM total como limite seguro
                return min(total_ram_mb * 0.5, 4000)  # Max 4GB
            else:
                # Linux/Mac
                import resource
                usage = resource.getrusage(resource.RUSAGE_SELF)
                # Limitar baseado em memoria disponivel
                return 2000  # Default 2GB para sistemas Unix
        except Exception:
            return 1500  # Default seguro
    
    def __enter__(self):
        """Entrar no context manager - capturar uso inicial de memoria."""
        self._initial_usage_mb = get_memory_usage_mb()
        self.current_usage_mb = self._initial_usage_mb
        self.violation_occurred = False
        self._check_count = 0
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Sair do context manager - cleanup se necessario."""
        if self.violation_occurred:
            gc.collect()
        
        return False  # Nao suprimir exceptions
    
    def check(self, operation_name: str = "unknown") -> bool:
        """
        Verificar uso de memoria.
        
        Args:
            operation_name: Nome da operacao para logging
        
        Returns:
            True se dentro do limite, False se violacao
        """
        self._check_count += 1
        
        # Checar periodicamente
        if self._check_count % MEMORY_CHECK_INTERVAL != 0:
            self.current_usage_mb = get_memory_usage_mb()
            return True
        
        # Forcar garbage collection antes de check
        gc.collect()
        self.current_usage_mb = get_memory_usage_mb()
        
        if self.current_usage_mb > self.max_memory_mb:
            self.violation_occurred = True
            return False
        
        return True
    
    def allocate(self, size_bytes: int, operation_name: str = "allocation") -> bool:
        """
        Verificar se alocacao e segura.
        
        Args:
            size_bytes: Tamanho em bytes a alocar
            operation_name: Nome da operacao
        
        Returns:
            True se seguro, False se perigoso
        """
        size_mb = size_bytes / (1024 * 1024)
        projected_usage = self.current_usage_mb + size_mb
        
        if projected_usage > self.max_memory_mb:
            self.violation_occurred = True
            return False
        
        return True


def get_memory_usage_mb() -> float:
    """Obter uso atual de memoria em MB."""
    try:
        # Usar resource para obter memória do processo
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        # ru_maxrss está em KB no Linux, bytes no macOS
        if platform.system() == "Darwin":
            return usage.ru_maxrss / (1024 * 1024)
        else:
            return usage.ru_maxrss / 1024  # KB para MB
    except Exception:
        # Fallback: estimativa baseada em objetos Python
        try:
            return sum(sys.getsizeof(obj) for obj in gc.get_objects()) / 1024 / 1024
        except Exception:
            return 0.0


def check_memory_limit(requested_size_bytes: int, operation_name: str = "unknown") -> bool:
    """
    Verificar se alocacao de memoria esta dentro dos limites.

    Args:
        requested_size_bytes: Tamanho solicitado em bytes
        operation_name: Nome da operacao

    Returns:
        True se seguro, False se exceder limite
    """
    global _operation_count

    requested_mb = requested_size_bytes / (1024 * 1024)
    current_usage = get_memory_usage_mb()
    projected_usage = current_usage + requested_mb

    _operation_count += 1

    # Checar periodicamente
    if _operation_count % MEMORY_CHECK_INTERVAL != 0:
        return True

    # Forcar garbage collection
    gc.collect()
    current_usage = get_memory_usage_mb()
    projected_usage = current_usage + requested_mb

    print(
        f"[MEM GUARD] {operation_name}: current={current_usage:.1f}MB, "
        f"requested={requested_mb:.1f}MB, projected={projected_usage:.1f}MB"
    )

    if projected_usage > MEMORY_LIMIT_MB:
        return False

    if projected_usage > MEMORY_WARNING_MB:
        print(f"[MEM GUARD WARNING] High memory usage: {projected_usage:.1f}MB")

    return True


def safe_allocate_list(size: int, element_size: int = 8, operation_name: str = "list_allocation") -> list:
    """
    Alocar lista com verificacao de memoria.

    Args:
        size: Numero de elementos
        element_size: Tamanho de cada elemento em bytes (default: 8 para float)
        operation_name: Nome da operacao

    Returns:
        Lista alocada

    Raises:
        MemoryError: Se alocacao for perigosa
    """
    requested_bytes = size * element_size
    if not check_memory_limit(requested_bytes, operation_name):
        raise MemoryError(
            f"Memory limit exceeded: operation={operation_name}, size={size}"
        )
    return [0.0] * size


def safe_list_comprehension(iterable, expression, operation_name: str = "list_comprehension"):
    """
    Criar lista via comprehension com verificacao de memoria.

    Args:
        iterable: Iteravel de entrada
        expression: Funcao/expression para aplicar
        operation_name: Nome da operacao

    Returns:
        Lista resultante
    """
    # Estimar tamanho
    try:
        size = len(iterable)
        check_memory_limit(size * 8, operation_name)
    except TypeError:
        pass  # Nao tem len, continuar sem check

    return [expression(item) for item in iterable]


def force_gc():
    """Forcar garbage collection."""
    gc.collect()


def memory_guard_decorator(func):
    """
    Decorator para adicionar protecao de memoria a funcoes.
    """

    def wrapper(*args, **kwargs):
        try:
            # Check memoria antes
            check_memory_limit(0, f"before_{func.__name__}")

            # Executar funcao
            result = func(*args, **kwargs)

            # Check memoria depois
            check_memory_limit(0, f"after_{func.__name__}")

            return result
        except MemoryError as e:
            print(f"[MEM GUARD ERROR] {func.__name__}: {e}")
            force_gc()
            raise

    return wrapper


# Inicializacao
print(f"[MEM GUARD] Initialized with limit {MEMORY_LIMIT_MB}MB")
