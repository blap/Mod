#!/usr/bin/env python3
"""MemoryGuard - Context Manager para Protecao de Memoria em Operacoes C++."""

import ctypes
import gc
import logging
import os
from contextlib import contextmanager
from typing import Optional

logger = logging.getLogger(__name__)

class MemoryGuard:
    @classmethod
    def get_available_memory_mb(cls):
        """Obter memória livre disponível em MB."""
        try:
            if os.name == 'nt':
                # Windows: usar ctypes para GlobalMemoryStatusEx
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ('dwLength', ctypes.c_ulong),
                        ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong),
                        ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong),
                        ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong),
                        ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                    ]
                mem = MEMORYSTATUSEX()
                mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
                return mem.ullAvailPhys / (1024 * 1024)
            else:
                # Linux/Mac: ler /proc/meminfo
                with open('/proc/meminfo', 'r') as f:
                    for line in f:
                        if line.startswith('MemAvailable:'):
                            return int(line.split()[1]) / 1024  # KB para MB
                return 0
        except:
            return 0

    @classmethod
    def calculate_auto_limit(cls, percent_of_available=50.0, max_limit_mb=4096, min_limit_mb=256):
        """
        Calcular limite automaticamente baseado na memória livre.
        
        Args:
            percent_of_available: Porcentagem da memória livre para usar (default 50%)
            max_limit_mb: Limite máximo absoluto em MB (default 4096MB = 4GB)
            min_limit_mb: Limite mínimo absoluto em MB (default 256MB)
        
        Returns:
            Limite de memória em MB
        """
        available_mb = cls.get_available_memory_mb()
        
        if available_mb <= 0:
            # Fallback se não conseguir detectar memória
            return 1024
        
        # Calcular porcentagem da memória livre
        calculated_limit = (available_mb * percent_of_available) / 100.0
        
        # Aplicar limites mínimo e máximo
        calculated_limit = max(calculated_limit, min_limit_mb)
        calculated_limit = min(calculated_limit, max_limit_mb)
        
        return int(calculated_limit)

    def __init__(self, max_memory_mb='auto', check_on_exit=True, force_gc_on_violation=True, log_violations=True):
        # Calcular limite automaticamente se 'auto' ou None
        if max_memory_mb == 'auto' or max_memory_mb is None:
            self.max_memory_mb = self.calculate_auto_limit()
            self.auto_calculated = True
        else:
            self.max_memory_mb = max_memory_mb
            self.auto_calculated = False
        
        self.max_memory_bytes = self.max_memory_mb * 1024 * 1024
        self.check_on_exit = check_on_exit
        self.force_gc_on_violation = force_gc_on_violation
        self.log_violations = log_violations
        self.initial_memory = 0
        self.final_memory = 0
        self.memory_delta = 0
        self.violation_occurred = False

    def _get_process_memory(self):
        try:
            if os.name == 'nt':
                try:
                    import psutil
                    return psutil.Process(os.getpid()).memory_info().rss
                except ImportError:
                    return 0
            else:
                import resource
                return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        except:
            return 0

    def __enter__(self):
        gc.collect()
        self.initial_memory = self._get_process_memory()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.check_on_exit:
            self.final_memory = self._get_process_memory()
            if self.initial_memory and self.final_memory:
                self.memory_delta = self.final_memory - self.initial_memory
                if self.memory_delta > self.max_memory_bytes:
                    self.violation_occurred = True
                    if self.log_violations:
                        logger.error(f'MemoryGuard VIOLATION: Used {self.memory_delta/1024**2:.1f}MB, Limit {self.max_memory_mb}MB')
                    if self.force_gc_on_violation:
                        gc.collect()
        return False

    def get_memory_usage(self):
        return {'initial_mb': self.initial_memory/1024**2, 'final_mb': self.final_memory/1024**2, 'delta_mb': self.memory_delta/1024**2, 'limit_mb': self.max_memory_mb, 'violation': self.violation_occurred}

@contextmanager
def memory_guard_context(max_memory_mb=1024, name='operation'):
    guard = MemoryGuard(max_memory_mb=max_memory_mb)
    try:
        with guard:
            yield
    finally:
        if guard.violation_occurred:
            logger.warning(f'MemoryGuard [{name}]: Memory limit exceeded.')

def protect_cpp_operation(func, max_memory_mb=1024, fallback=None):
    def wrapper(*args, **kwargs):
        with MemoryGuard(max_memory_mb=max_memory_mb):
            try:
                return func(*args, **kwargs)
            except (ImportError, OSError, AttributeError) as e:
                logger.warning(f'C++ operation failed: {e}')
                if fallback:
                    return fallback(*args, **kwargs)
                raise
    return wrapper

def get_memory_guardian_limit():
    try:
        from inference_pio.plugins.common.memory_guardian_wrapper import get_memory_limit_mb
        return get_memory_limit_mb()
    except:
        return 1024

def is_memory_critical():
    try:
        from inference_pio.plugins.common.memory_guardian_wrapper import is_critical
        return is_critical()
    except:
        return False

def adaptive_memory_guard(max_memory_mb=None):
    try:
        from inference_pio.plugins.common.memory_guardian_wrapper import get_memory_limit_mb, get_available_ram_mb
        dynamic_limit = get_memory_limit_mb()
        available = get_available_ram_mb()
        adaptive_limit = min(dynamic_limit, int(available * 0.5)) if available  else dynamic_limit
        if max_memory_mb is not None:
            adaptive_limit = min(adaptive_limit, max_memory_mb)
        return MemoryGuard(max_memory_mb=adaptive_limit)
    except:
        return MemoryGuard(max_memory_mb=max_memory_mb or 1024)

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    print('MemoryGuard Test')
    with MemoryGuard(max_memory_mb=1024) as g:
        data = [i * 2 for i in range(1000)]
    print(f'Usage: {g.get_memory_usage()}')
