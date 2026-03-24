"""
=============================================================================
CUDA CONTEXT MODULE - CUDA CONTEXT MANAGEMENT
=============================================================================

Módulo dedicado para gerenciamento de contexto CUDA.
Este arquivo foi separado do backend.py para melhor organização.

Funcionalidades:
- Gerenciamento de contexto CUDA por dispositivo
- Lazy initialization de contexto
- Suporte a múltiplos dispositivos
- Monitoramento de uso de memory

Autor: Inference PIO Team
Data: 2026-02-27
=============================================================================
"""

import ctypes
import logging
import os
import threading
from contextlib import contextmanager
from typing import Dict, List, Optional

# Import centralized logging
try:
    from ...utils.logging_utils import get_logger

    LOGGING_AVAILABLE = True
except ImportError:
    LOGGING_AVAILABLE = False

    def log_errorr(module, message, **kwargs):
        pass

    def log_warning(module, message):
        pass

    def log_info(module, message):
        pass

    def log_debug(module, message):
        pass

    def log_cuda_errorr(function, cuda_errorr, **kwargs):
        pass

    def get_logger(name):
        return logging.getLogger(name)


logger = get_logger(__name__)


class CudaContext:
    """
    Gerenciador de contexto CUDA para um dispositivo específico.

    Features:
    - Lazy initialization
    - Thread-safe
    - Memory tracking
    - Stream management integration
    """

    def __init__(self, device_id: int = 0):
        """
        Initialize CUDA context for a specific device.

        Args:
            device_id: CUDA device ID (0, 1, 2, ...)
        """
        self._device_id = device_id
        self._context = None
        self._initialized = False
        self._lock = threading.Lock()
        self._memory_allocated = 0
        self._memory_peak = 0
        self._stream_list: List = []

    @property
    def device_id(self) -> int:
        """Get device ID."""
        return self._device_id

    @property
    def is_initialized(self) -> bool:
        """Check if context is initialized."""
        return self._initialized

    @property
    def memory_allocated(self) -> int:
        """Get current memory allocated in bytes."""
        return self._memory_allocated

    @property
    def memory_peak(self) -> int:
        """Get peak memory allocated in bytes."""
        return self._memory_peak

    def initialize(self) -> bool:
        """
        Initialize CUDA context (lazy initialization).

        Returns:
            True if successful, False otherwise
        """
        if self._initialized:
            return True

        with self._lock:
            if self._initialized:
                return True

            try:
                # Import ctypes CUDA runtime
                if os.name == "nt":
                    cuda_lib = ctypes.CDLL("cudart.dll")
                else:
                    cuda_lib = ctypes.CDLL("libcudart.so")

                # Set current device
                result = cuda_lib.cudaSetDevice(self._device_id)
                if result != 0:
                    log_cuda_errorr("cudaSetDevice", f"Errorr {result}", device=self._device_id)
                    return False

                # Create context
                context_ptr = ctypes.c_void_p()
                result = cuda_lib.cudaCtxCreate(
                    ctypes.byref(context_ptr), 0, self._device_id  # Flags
                )
                if result != 0:
                    log_cuda_errorr("cudaCtxCreate", f"Errorr {result}", device=self._device_id)
                    return False

                self._context = context_ptr
                self._initialized = True

                log_info("CudaContext", f"Context initialized for device {self._device_id}")
                return True

            except Exception as e:
                log_errorr("CudaContext", f"Failed to initialize: {e}", exc_info=True)
                return False

    def destroy(self) -> bool:
        """
        Destroy CUDA context.

        Returns:
            True if successful, False otherwise
        """
        if not self._initialized:
            return True

        with self._lock:
            if not self._initialized:
                return True

            try:
                if os.name == "nt":
                    cuda_lib = ctypes.CDLL("cudart.dll")
                else:
                    cuda_lib = ctypes.CDLL("libcudart.so")

                if self._context:
                    result = cuda_lib.cudaCtxDestroy(self._context)
                    if result != 0:
                        log_cuda_errorr("cudaCtxDestroy", f"Errorr {result}")
                        return False

                self._context = None
                self._initialized = False

                log_info("CudaContext", f"Context destroyed for device {self._device_id}")
                return True

            except Exception as e:
                log_errorr("CudaContext", f"Failed to destroy: {e}", exc_info=True)
                return False

    def synchronize(self) -> bool:
        """
        Synchronize CUDA context.

        Returns:
            True if successful, False otherwise
        """
        if not self._initialized:
            return False

        try:
            if os.name == "nt":
                cuda_lib = ctypes.CDLL("cudart.dll")
            else:
                cuda_lib = ctypes.CDLL("libcudart.so")

            result = cuda_lib.cudaDeviceSynchronize()
            if result != 0:
                log_cuda_errorr("cudaDeviceSynchronize", f"Errorr {result}")
                return False

            return True

        except Exception as e:
            log_errorr("CudaContext", f"Failed to synchronize: {e}", exc_info=True)
            return False

    def get_memory_info(self) -> Dict[str, int]:
        """
        Get memory information for this context.

        Returns:
            Dictionary with 'free' and 'total' memory in bytes
        """
        if not self._initialized:
            return {"free": 0, "total": 0}

        try:
            if os.name == "nt":
                cuda_lib = ctypes.CDLL("cudart.dll")
            else:
                cuda_lib = ctypes.CDLL("libcudart.so")

            free_mem = ctypes.c_size_t()
            total_mem = ctypes.c_size_t()

            result = cuda_lib.cudaMemGetInfo(ctypes.byref(free_mem), ctypes.byref(total_mem))
            if result != 0:
                log_cuda_errorr("cudaMemGetInfo", f"Errorr {result}")
                return {"free": 0, "total": 0}

            return {
                "free": free_mem.value,
                "total": total_mem.value,
                "allocated": self._memory_allocated,
                "peak": self._memory_peak,
            }

        except Exception as e:
            log_errorr("CudaContext", f"Failed to get memory info: {e}", exc_info=True)
            return {"free": 0, "total": 0}

    def track_allocation(self, size: int):
        """Track memory allocation."""
        with self._lock:
            self._memory_allocated += size
            if self._memory_allocated > self._memory_peak:
                self._memory_peak = self._memory_allocated

    def track_free(self, size: int):
        """Track memory free."""
        with self._lock:
            self._memory_allocated = max(0, self._memory_allocated - size)

    def reset_peak_memory(self):
        """Reset peak memory tracker."""
        with self._lock:
            self._memory_peak = self._memory_allocated

    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.destroy()
        return False

    def __repr__(self) -> str:
        """String representation."""
        status = "initialized" if self._initialized else "not initialized"
        return f"CudaContext(device={self._device_id}, {status})"


class CudaContextManager:
    """
    Gerenciador global de contextos CUDA.

    Features:
    - Singleton pattern
    - Multi-device support
    - Automatic context creation
    """

    _instance: Optional["CudaContextManager"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "CudaContextManager":
        """Singleton pattern."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize context manager."""
        if self._initialized:
            return
        self._initialized = True
        self._contexts: Dict[int, CudaContext] = {}
        self._manager_lock = threading.Lock()
        self._default_device = 0

    @classmethod
    def get_instance(cls) -> "CudaContextManager":
        """Get singleton instance."""
        return cls()

    def get_context(self, device_id: int = 0) -> Optional[CudaContext]:
        """
        Get or create CUDA context for a device.

        Args:
            device_id: CUDA device ID

        Returns:
            CudaContext for the device
        """
        with self._manager_lock:
            if device_id not in self._contexts:
                context = CudaContext(device_id)
                if not context.initialize():
                    log_errorr(
                        "CudaContextManager", f"Failed to create context for device {device_id}"
                    )
                    return None
                self._contexts[device_id] = context
            return self._contexts[device_id]

    def get_device_count(self) -> int:
        """
        Get number of CUDA devices.

        Returns:
            Number of available CUDA devices
        """
        try:
            if os.name == "nt":
                cuda_lib = ctypes.CDLL("cudart.dll")
            else:
                cuda_lib = ctypes.CDLL("libcudart.so")

            count = ctypes.c_int()
            result = cuda_lib.cudaGetDeviceCount(ctypes.byref(count))
            if result != 0:
                return 0
            return count.value

        except Exception:
            return 0

    def get_all_contexts(self) -> List[CudaContext]:
        """Get all managed contexts."""
        with self._manager_lock:
            return list(self._contexts.values())

    def destroy_all(self) -> int:
        """
        Destroy all managed contexts.

        Returns:
            Number of contexts destroyed
        """
        with self._manager_lock:
            count = len(self._contexts)
            for context in self._contexts.values():
                context.destroy()
            self._contexts.clear()
            log_info("CudaContextManager", f"Destroyed {count} contexts")
            return count

    def __repr__(self) -> str:
        """String representation."""
        count = len(self._contexts)
        devices = list(self._contexts.keys())
        return f"CudaContextManager(contexts={count}, devices={devices})"


# Convenience functions
def get_cuda_context(device_id: int = 0) -> Optional[CudaContext]:
    """Get CUDA context for a device."""
    manager = CudaContextManager.get_instance()
    return manager.get_context(device_id)


def get_device_count() -> int:
    """Get number of CUDA devices."""
    manager = CudaContextManager.get_instance()
    return manager.get_device_count()


def destroy_all_contexts() -> int:
    """Destroy all CUDA contexts."""
    manager = CudaContextManager.get_instance()
    return manager.destroy_all()


@contextmanager
def cuda_context(device_id: int = 0):
    """
    Context manager for CUDA context.

    Usage:
        with cuda_context(0) as ctx:
            # Use CUDA context
            pass
    """
    ctx = get_cuda_context(device_id)
    if ctx is None:
        raise RuntimeError(f"Failed to get CUDA context for device {device_id}")
    try:
        yield ctx
    finally:
        pass  # Context is not destroyed, just released


# Backward compatibility
__all__ = [
    "CudaContext",
    "CudaContextManager",
    "get_cuda_context",
    "get_device_count",
    "destroy_all_contexts",
    "cuda_context",
]
