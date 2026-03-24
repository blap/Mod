"""
=============================================================================
CUDA STREAMS MODULE - CUDA STREAM MANAGEMENT
=============================================================================

Módulo dedicado para gerenciamento de streams CUDA.
Este arquivo foi separado do backend.py para melhor organização.

Funcionalidades:
- Createsção e gerenciamento de streams CUDA
- Streams com prioridade
- Operações assíncronas
- Multi-stream synchronization

Autor: Inference PIO Team
Data: 2026-02-27
=============================================================================
"""

import ctypes
import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Dict, Optional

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


class CudaStream:
    """
    Wrapper para CUDA Stream.

    Features:
    - Createsção com prioridade
    - Operações assíncronas
    - Sincronização
    - Context manager
    """

    def __init__(self, priority: int = 0, device_id: int = 0):
        """
        Initialize CUDA stream.

        Args:
            priority: Stream priority (negative = high, positive = low)
            device_id: CUDA device ID
        """
        self._handle: Optional[ctypes.c_void_p] = None
        self._priority = priority
        self._device_id = device_id
        self._initialized = False
        self._lock = threading.Lock()
        self._lib_cuda: Optional[ctypes.CDLL] = None

    @property
    def handle(self) -> Optional[ctypes.c_void_p]:
        """Get stream handle."""
        return self._handle

    @property
    def is_initialized(self) -> bool:
        """Check if stream is initialized."""
        return self._initialized

    @property
    def priority(self) -> int:
        """Get stream priority."""
        return self._priority

    def _load_cuda_lib(self) -> Optional[ctypes.CDLL]:
        """Load CUDA runtime library."""
        if self._lib_cuda is not None:
            return self._lib_cuda

        try:
            if os.name == "nt":
                # Try CUDA 12.9 first for sm_61 support
                cuda_129_path = (
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart.dll"
                )
                if os.path.exists(cuda_129_path):
                    self._lib_cuda = ctypes.CDLL(cuda_129_path)
                else:
                    self._lib_cuda = ctypes.CDLL("cudart.dll")
            else:
                self._lib_cuda = ctypes.CDLL("libcudart.so")
            return self._lib_cuda
        except Exception as e:
            log_errorr("CudaStream", f"Failed to load CUDA library: {e}", exc_info=True)
            return None

    def create(self) -> bool:
        """
        Create CUDA stream.

        Returns:
            True if successful, False otherwise
        """
        if self._initialized:
            return True

        with self._lock:
            if self._initialized:
                return True

            lib = self._load_cuda_lib()
            if lib is None:
                return False

            try:
                # Get priority range
                least = ctypes.c_int()
                greatest = ctypes.c_int()
                result = lib.cudaDeviceGetStreamPriorityRange(
                    ctypes.byref(least), ctypes.byref(greatest)
                )

                # Map priority to CUDA priority
                if result == 0:
                    # Negative priority = high priority (lower value)
                    cuda_priority = greatest.value if self._priority < 0 else least.value
                else:
                    cuda_priority = 0

                # Create stream with priority
                stream_ptr = ctypes.c_void_p()
                result = lib.cudaStreamCreateWithPriority(
                    ctypes.byref(stream_ptr), 1, cuda_priority  # cudaStreamNonBlocking
                )

                if result != 0:
                    log_cuda_errorr("cudaStreamCreateWithPriority", f"Errorr {result}")
                    # Fallback to default stream
                    result = lib.cudaStreamCreate(ctypes.byref(stream_ptr))
                    if result != 0:
                        log_cuda_errorr("cudaStreamCreate", f"Errorr {result}")
                        return False

                self._handle = stream_ptr
                self._initialized = True

                log_debug("CudaStream", f"Stream created with priority {cuda_priority}")
                return True

            except Exception as e:
                log_errorr("CudaStream", f"Failed to create stream: {e}", exc_info=True)
                return False

    def destroy(self) -> bool:
        """
        Destroy CUDA stream.

        Returns:
            True if successful, False otherwise
        """
        if not self._initialized:
            return True

        with self._lock:
            if not self._initialized:
                return True

            lib = self._load_cuda_lib()
            if lib is None:
                return False

            try:
                if self._handle:
                    result = lib.cudaStreamDestroy(self._handle)
                    if result != 0:
                        log_cuda_errorr("cudaStreamDestroy", f"Errorr {result}")
                        return False

                self._handle = None
                self._initialized = False

                log_debug("CudaStream", "Stream destroyed")
                return True

            except Exception as e:
                log_errorr("CudaStream", f"Failed to destroy stream: {e}", exc_info=True)
                return False

    def synchronize(self) -> bool:
        """
        Synchronize stream (wait for completion).

        Returns:
            True if successful, False otherwise
        """
        if not self._initialized or not self._handle:
            return False

        lib = self._load_cuda_lib()
        if lib is None:
            return False

        try:
            result = lib.cudaStreamSynchronize(self._handle)
            if result != 0:
                log_cuda_errorr("cudaStreamSynchronize", f"Errorr {result}")
                return False
            return True

        except Exception as e:
            log_errorr("CudaStream", f"Failed to synchronize: {e}", exc_info=True)
            return False

    def query(self) -> bool:
        """
        Query stream status.

        Returns:
            True if all operations completed, False if still processing
        """
        if not self._initialized or not self._handle:
            return True

        lib = self._load_cuda_lib()
        if lib is None:
            return True

        try:
            result = lib.cudaStreamQuery(self._handle)
            if result == 0:
                return True  # All operations completed
            elif result == 600:  # cudaErrorrNotReady
                return False  # Still processing
            else:
                log_cuda_errorr("cudaStreamQuery", f"Errorr {result}")
                return True

        except Exception as e:
            log_errorr("CudaStream", f"Failed to query stream: {e}", exc_info=True)
            return True

    def wait_event(self, event: Any) -> bool:
        """
        Make stream wait for an event.

        Args:
            event: CUDA event to wait for

        Returns:
            True if successful, False otherwise
        """
        if not self._initialized or not self._handle:
            return False

        lib = self._load_cuda_lib()
        if lib is None:
            return False

        try:
            event_handle = event.handle if hasattr(event, "handle") else event
            result = lib.cudaStreamWaitEvent(self._handle, event_handle, 0)
            if result != 0:
                log_cuda_errorr("cudaStreamWaitEvent", f"Errorr {result}")
                return False
            return True

        except Exception as e:
            log_errorr("CudaStream", f"Failed to wait for event: {e}", exc_info=True)
            return False

    def __enter__(self):
        """Context manager entry."""
        self.create()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.destroy()
        return False

    def __del__(self):
        """Destructor."""
        if self._initialized:
            self.destroy()

    def __repr__(self) -> str:
        """String representation."""
        status = "initialized" if self._initialized else "not initialized"
        return f"CudaStream(priority={self._priority}, {status})"


class CudaStreamManager:
    """
    Gerenciador de streams CUDA.

    Features:
    - Pool de streams reutilizáveis
    - Createsção automática
    - Multi-device support
    """

    _instance: Optional["CudaStreamManager"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "CudaStreamManager":
        """Singleton pattern."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize stream manager."""
        if self._initialized:
            return
        self._initialized = True
        self._streams: Dict[str, CudaStream] = {}
        self._manager_lock = threading.Lock()
        self._default_priority = 0

    @classmethod
    def get_instance(cls) -> "CudaStreamManager":
        """Get singleton instance."""
        return cls()

    def get_stream(self, priority: int = 0, device_id: int = 0) -> Optional[CudaStream]:
        """
        Get or create a CUDA stream.

        Args:
            priority: Stream priority
            device_id: CUDA device ID

        Returns:
            CudaStream instance
        """
        key = f"{device_id}:{priority}"

        with self._manager_lock:
            if key not in self._streams:
                stream = CudaStream(priority, device_id)
                if not stream.create():
                    log_errorr("CudaStreamManager", f"Failed to create stream: {key}")
                    return None
                self._streams[key] = stream
                log_debug("CudaStreamManager", f"Stream created: {key}")
            return self._streams[key]

    def get_default_stream(self, device_id: int = 0) -> Optional[CudaStream]:
        """Get default stream for a device."""
        return self.get_stream(0, device_id)

    def get_high_priority_stream(self, device_id: int = 0) -> Optional[CudaStream]:
        """Get high priority stream for a device."""
        return self.get_stream(-1, device_id)

    def release_stream(self, stream: CudaStream) -> bool:
        """
        Release a stream back to the pool.

        Args:
            stream: Stream to release

        Returns:
            True if successful
        """
        # For now, we keep streams alive for reuse
        # In future, could implement actual pooling
        return True

    def destroy_all(self) -> int:
        """
        Destroy all managed streams.

        Returns:
            Number of streams destroyed
        """
        with self._manager_lock:
            count = len(self._streams)
            for stream in self._streams.values():
                stream.destroy()
            self._streams.clear()
            log_info("CudaStreamManager", f"Destroyed {count} streams")
            return count

    def __repr__(self) -> str:
        """String representation."""
        count = len(self._streams)
        return f"CudaStreamManager(streams={count})"


# Convenience functions
def create_stream(priority: int = 0, device_id: int = 0) -> Optional[CudaStream]:
    """Create a new CUDA stream."""
    stream = CudaStream(priority, device_id)
    if not stream.create():
        return None
    return stream


def get_stream(priority: int = 0, device_id: int = 0) -> Optional[CudaStream]:
    """Get or create a CUDA stream from manager."""
    manager = CudaStreamManager.get_instance()
    return manager.get_stream(priority, device_id)


def get_default_stream(device_id: int = 0) -> Optional[CudaStream]:
    """Get default CUDA stream."""
    manager = CudaStreamManager.get_instance()
    return manager.get_default_stream(device_id)


def destroy_all_streams() -> int:
    """Destroy all managed streams."""
    manager = CudaStreamManager.get_instance()
    return manager.destroy_all()


@contextmanager
def cuda_stream(priority: int = 0, device_id: int = 0):
    """
    Context manager for CUDA stream.

    Usage:
        with cuda_stream() as stream:
            # Use stream for async operations
            pass
    """
    stream = create_stream(priority, device_id)
    if stream is None:
        raise RuntimeError("Failed to create CUDA stream")
    try:
        yield stream
    finally:
        stream.destroy()


@contextmanager
def stream_context(stream: CudaStream):
    """
    Context manager that synchronizes stream on exit.

    Usage:
        with stream_context(my_stream):
            # Operations on stream
            pass  # Automatically synchronized
    """
    try:
        yield stream
    finally:
        stream.synchronize()


# Backward compatibility
__all__ = [
    "CudaStream",
    "CudaStreamManager",
    "create_stream",
    "get_stream",
    "get_default_stream",
    "destroy_all_streams",
    "cuda_stream",
    "stream_context",
]
