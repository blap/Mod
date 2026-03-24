"""
Dynamic Batch Scheduler Wrapper - Python Interface

Wrapper Python para dynamic_batch_scheduler.dll
Funcionalidades:
- Request batching for high throughput
- Timeout-based triggering
- Statistics tracking

Usage:
    from inference_pio.plugins.common.batch_scheduler_wrapper import (
        BatchScheduler,
        create_scheduler,
        add_request,
        process_batch
    )

    # Create scheduler
    scheduler = create_scheduler(max_batch_size=4, timeout_ms=10)

    # Add requests
    add_request(scheduler, request_data, length)

    # Process when ready
    if is_ready(scheduler):
        process_batch(scheduler)
"""

import ctypes
from pathlib import Path

# Get the directory of this file
_lib_dir = Path(__file__).parent

# Load dynamic_batch_scheduler.dll
_batch_scheduler = None


def _load_library():
    """Load dynamic_batch_scheduler.dll if it exists."""
    global _batch_scheduler
    lib_path = _lib_dir / "dynamic_batch_scheduler.dll"
    if lib_path.exists():
        try:
            _batch_scheduler = ctypes.CDLL(str(lib_path))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load dynamic_batch_scheduler.dll: {e}")
            return False
    return False


# Try to load on import
_load_library()


# Opaque pointer for scheduler
class BatchScheduler(ctypes.c_void_p):
    """Opaque handle to batch scheduler."""


def create_scheduler(max_batch_size=4, timeout_ms=10):
    """
    Create batch scheduler.

    Args:
        max_batch_size: Maximum batch size (default: 4)
        timeout_ms: Timeout in milliseconds (default: 10)

    Returns:
        Scheduler handle, or None on error
    """
    if not _batch_scheduler:
        return None

    _batch_scheduler.batch_scheduler_create.argtypes = [ctypes.c_int, ctypes.c_int]
    _batch_scheduler.batch_scheduler_create.restype = ctypes.c_void_p

    handle = _batch_scheduler.batch_scheduler_create(max_batch_size, timeout_ms)
    return BatchScheduler(handle) if handle else None


def destroy_scheduler(scheduler):
    """
    Destroy batch scheduler.

    Args:
        scheduler: Scheduler handle
    """
    if _batch_scheduler and scheduler:
        _batch_scheduler.batch_scheduler_destroy.argtypes = [ctypes.c_void_p]
        _batch_scheduler.batch_scheduler_destroy(scheduler)


def add_request(scheduler, request_data, length):
    """
    Add request to batch.

    Args:
        scheduler: Scheduler handle
        request_data: Request data (list of floats)
        length: Request length

    Returns:
        1 if batch is ready to process, 0 otherwise
    """
    if not _batch_scheduler or not scheduler or not request_data:
        return 0

    # Convert to ctypes array
    arr = (ctypes.c_float * len(request_data))(*request_data)

    _batch_scheduler.batch_scheduler_add.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    _batch_scheduler.batch_scheduler_add.restype = ctypes.c_int

    return _batch_scheduler.batch_scheduler_add(scheduler, arr, length)


def is_ready(scheduler):
    """
    Check if batch is ready to process.

    Args:
        scheduler: Scheduler handle

    Returns:
        1 if ready, 0 otherwise
    """
    if not _batch_scheduler or not scheduler:
        return 0

    _batch_scheduler.batch_scheduler_is_ready.argtypes = [ctypes.c_void_p]
    _batch_scheduler.batch_scheduler_is_ready.restype = ctypes.c_int

    return _batch_scheduler.batch_scheduler_is_ready(scheduler)


def process_batch(scheduler):
    """
    Process batch.

    Args:
        scheduler: Scheduler handle

    Returns:
        Number of requests processed
    """
    if not _batch_scheduler or not scheduler:
        return 0

    _batch_scheduler.batch_scheduler_process.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,  # context (not used)
    ]
    _batch_scheduler.batch_scheduler_process.restype = ctypes.c_int

    return _batch_scheduler.batch_scheduler_process(scheduler, None)


def get_size(scheduler):
    """
    Get current batch size.

    Args:
        scheduler: Scheduler handle

    Returns:
        Current batch size
    """
    if not _batch_scheduler or not scheduler:
        return 0

    _batch_scheduler.batch_scheduler_get_size.argtypes = [ctypes.c_void_p]
    _batch_scheduler.batch_scheduler_get_size.restype = ctypes.c_int

    return _batch_scheduler.batch_scheduler_get_size(scheduler)


def get_stats(scheduler):
    """
    Get scheduler statistics.

    Args:
        scheduler: Scheduler handle

    Returns:
        Dictionary with total_processed, total_batches, avg_batch_size
    """
    if not _batch_scheduler or not scheduler:
        return {"total_processed": 0, "total_batches": 0, "avg_batch_size": 0.0}

    total_processed = ctypes.c_int()
    total_batches = ctypes.c_int()
    avg_batch_size = ctypes.c_float()

    _batch_scheduler.batch_scheduler_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]

    _batch_scheduler.batch_scheduler_stats(
        scheduler,
        ctypes.byref(total_processed),
        ctypes.byref(total_batches),
        ctypes.byref(avg_batch_size),
    )

    return {
        "total_processed": total_processed.value,
        "total_batches": total_batches.value,
        "avg_batch_size": avg_batch_size.value,
    }


def reset(scheduler):
    """
    Reset scheduler.

    Args:
        scheduler: Scheduler handle
    """
    if _batch_scheduler and scheduler:
        _batch_scheduler.batch_scheduler_reset.argtypes = [ctypes.c_void_p]
        _batch_scheduler.batch_scheduler_reset(scheduler)


def version():
    """Get version string."""
    if _batch_scheduler:
        _batch_scheduler.batch_scheduler_version.restype = ctypes.c_char_p
        return _batch_scheduler.batch_scheduler_version().decode("utf-8")
    return "N/A"


# Export all functions
__all__ = [
    "BatchScheduler",
    "create_scheduler",
    "destroy_scheduler",
    "add_request",
    "is_ready",
    "process_batch",
    "get_size",
    "get_stats",
    "reset",
    "version",
]
