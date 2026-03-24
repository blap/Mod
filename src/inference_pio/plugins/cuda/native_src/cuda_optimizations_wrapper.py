"""
Python Wrapper for CUDA Optimizations

Provides Python bindings for:
1. CUDA Stream Manager - optimized synchronization
2. Async Prefetch Manager - overlapping compute/transfer
3. Multi-Stream Pipeline - true async execution
4. Fused Kernels - reduced memory transfers

Author: Inference-PIO Team
License: MIT

Note: Zero external dependencies - uses ctypes only.
"""

import ctypes
import os
import sys
from typing import Any, List, Optional, Tuple

# =============================================================================
# ARRAY UTILITIES (NUMPY-FREE)
# =============================================================================


def array_to_ctypes_array(arr, dtype=ctypes.c_float):
    """Converter lista ou array para ctypes array."""
    if hasattr(arr, "ctypes"):
        return arr.ctypes.data_as(ctypes.POINTER(dtype))
    elif isinstance(arr, list):
        flat = arr
        return (dtype * len(flat))(*flat)
    elif hasattr(arr, "to_list"):
        flat = arr.to_list()
        return (dtype * len(flat))(*flat)
    else:
        raise ValueError(f"Unsupported array type: {type(arr)}")


def get_shape(arr) -> Tuple[int, ...]:
    """Obter shape de lista ou array."""
    if hasattr(arr, "shape"):
        return tuple(arr.shape)
    elif isinstance(arr, list):
        shape = []
        current = arr
        while isinstance(current, list):
            shape.append(len(current))
            current = current[0] if current else 0
        return tuple(shape)
    else:
        raise ValueError(f"Cannot get shape of {type(arr)}")


def zeros_flat(size: int) -> List[float]:
    """Createsr lista de zeros."""
    return [0.0] * size


# ============================================================================
# Library Loading
# ============================================================================


def _find_library(name: str) -> Optional[ctypes.CDLL]:
    """Find and load CUDA optimizations library."""
    # Possible library names and locations
    lib_names = [
        f"lib{name}.dll",  # Windows
        f"{name}.dll",  # Windows (alternative)
        f"lib{name}.so",  # Linux
        f"{name}.so",  # Linux (alternative)
    ]

    # Get the directory where this file is located
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Search paths - include parent directory where DLL is located
    search_paths = [
        current_dir,  # native_src directory
        os.path.dirname(current_dir),  # parent (cuda) directory - where DLL is
        os.path.join(current_dir, "build"),  # build subdirectory
        os.getcwd(),  # current working directory
    ]

    # Add system paths
    if sys.platform == "win32":
        search_paths.extend(
            [
                os.path.join(os.environ.get("SYSTEMROOT", ""), "System32"),
                os.path.join(
                    os.environ.get("PROGRAMFILES", ""), "NVIDIA GPU Computing Toolkit\\CUDA\\bin"
                ),
            ]
        )

    for lib_name in lib_names:
        for search_path in search_paths:
            lib_path = os.path.join(search_path, lib_name)
            if os.path.exists(lib_path):
                try:
                    return ctypes.CDLL(lib_path)
                except OSError as e:
                    print(f"Failed to load {lib_path}: {e}")

    # Try loading by name only (system search)
    try:
        return ctypes.CDLL(name)
    except OSError:
        pass

    return None


# Load the CUDA optimizations library
_lib = _find_library("cuda_optimizations")

if _lib is None:
    print("Warning: CUDA optimizations library not found. Some features will be unavailable.")
    print("Expected: libcuda_optimizations.dll (Windows) or libcuda_optimizations.so (Linux)")


# ============================================================================
# CUDA Types
# ============================================================================

cudaStream_t = ctypes.c_void_p
cudaEvent_t = ctypes.c_void_p
cudaErrorr_t = ctypes.c_int


# ============================================================================
# Stream Manager
# ============================================================================


class CudaStreamManager:
    """
    CUDA Stream Manager for optimized synchronization.

    Reduces sync points by:
    1. Using non-blocking streams
    2. Batch operations before sync
    3. Async memory transfers
    """

    def __init__(self, num_streams: int = 4, device_id: int = -1):
        """
        Initialize CUDA stream manager.

        Args:
            num_streams: Number of streams to create (default: 4)
            device_id: CUDA device ID (-1 for current device)
        """
        self.num_streams = num_streams
        self._device_id = device_id  # Use private attribute
        self._initialized = False

        if _lib is not None:
            self._init_library()

    def _init_library(self):
        """Initialize library function bindings."""
        if self._initialized:
            return

        # cuda_stream_manager_init
        _lib.cuda_stream_manager_init.argtypes = [ctypes.c_int]
        _lib.cuda_stream_manager_init.restype = cudaErrorr_t

        # cuda_stream_manager_init_with_device
        _lib.cuda_stream_manager_init_with_device.argtypes = [ctypes.c_int, ctypes.c_int]
        _lib.cuda_stream_manager_init_with_device.restype = cudaErrorr_t

        # cuda_get_next_stream
        _lib.cuda_get_next_stream.argtypes = []
        _lib.cuda_get_next_stream.restype = cudaStream_t

        # cuda_get_stream
        _lib.cuda_get_stream.argtypes = [ctypes.c_int]
        _lib.cuda_get_stream.restype = cudaStream_t

        # cuda_get_event
        _lib.cuda_get_event.argtypes = [ctypes.c_int]
        _lib.cuda_get_event.restype = cudaEvent_t

        # cuda_sync_all_streams
        _lib.cuda_sync_all_streams.argtypes = []
        _lib.cuda_sync_all_streams.restype = cudaErrorr_t

        # cuda_async_sync
        _lib.cuda_async_sync.argtypes = [ctypes.c_int]
        _lib.cuda_async_sync.restype = cudaEvent_t

        # cuda_check_sync
        _lib.cuda_check_sync.argtypes = [cudaEvent_t]
        _lib.cuda_check_sync.restype = cudaErrorr_t

        # cuda_wait_for_event
        _lib.cuda_wait_for_event.argtypes = [cudaEvent_t]
        _lib.cuda_wait_for_event.restype = cudaErrorr_t

        # cuda_get_num_streams
        _lib.cuda_get_num_streams.argtypes = []
        _lib.cuda_get_num_streams.restype = ctypes.c_int

        # cuda_is_stream_manager_initialized
        _lib.cuda_is_stream_manager_initialized.argtypes = []
        _lib.cuda_is_stream_manager_initialized.restype = ctypes.c_int

        # cuda_get_device_id
        _lib.cuda_get_device_id.argtypes = []
        _lib.cuda_get_device_id.restype = ctypes.c_int

        # cuda_stream_manager_destroy
        _lib.cuda_stream_manager_destroy.argtypes = []
        _lib.cuda_stream_manager_destroy.restype = cudaErrorr_t

        # Initialize
        if self.device_id >= 0:
            err = _lib.cuda_stream_manager_init_with_device(self.num_streams, self.device_id)
        else:
            err = _lib.cuda_stream_manager_init(self.num_streams)

        if err == 0:  # cudaSuccess
            self._initialized = True

    def get_next_stream(self) -> cudaStream_t:
        """Get next CUDA stream (round-robin)."""
        if not self._initialized or _lib is None:
            return cudaStream_t(0)
        return _lib.cuda_get_next_stream()

    def get_stream(self, index: int) -> cudaStream_t:
        """Get CUDA stream by index."""
        if not self._initialized or _lib is None:
            return cudaStream_t(0)
        return _lib.cuda_get_stream(index)

    def get_event(self, index: int) -> cudaEvent_t:
        """Get CUDA event by index."""
        if not self._initialized or _lib is None:
            return cudaEvent_t(0)
        return _lib.cuda_get_event(index)

    def sync_all(self) -> cudaErrorr_t:
        """Sync all CUDA streams."""
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)  # cudaErrorrInvalidValue
        return _lib.cuda_sync_all_streams()

    def async_sync(self, stream_index: int = -1) -> cudaEvent_t:
        """Async sync - record event without blocking."""
        if not self._initialized or _lib is None:
            return cudaEvent_t(0)
        return _lib.cuda_async_sync(stream_index)

    def check_sync(self, event: cudaEvent_t) -> cudaErrorr_t:
        """Check if sync is complete (non-blocking)."""
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)
        return _lib.cuda_check_sync(event)

    def wait_for_event(self, event: cudaEvent_t) -> cudaErrorr_t:
        """Wait for event to complete (blocking)."""
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)
        return _lib.cuda_wait_for_event(event)

    @property
    def is_initialized(self) -> bool:
        """Check if stream manager is initialized."""
        if _lib is None:
            return False
        return bool(_lib.cuda_is_stream_manager_initialized())

    @property
    def device_id(self) -> int:
        """Get current device ID."""
        if not self._initialized or _lib is None:
            return -1
        return _lib.cuda_get_device_id()

    def destroy(self):
        """Destroy stream manager."""
        if self._initialized and _lib is not None:
            _lib.cuda_stream_manager_destroy()
            self._initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.destroy()


# ============================================================================
# Async Prefetch Manager
# ============================================================================


class CudaAsyncPrefetch:
    """
    CUDA Async Prefetch Manager for overlapping compute and transfer.

    Features:
    1. Pinned memory for fast transfers
    2. Async memcpy in separate stream
    3. Double buffering
    """

    def __init__(self, max_buffer_size: int = 100 * 1024 * 1024, device_id: int = -1):
        """
        Initialize async prefetch manager.

        Args:
            max_buffer_size: Maximum buffer size in bytes (default: 100MB)
            device_id: CUDA device ID (-1 for current device)
        """
        self.max_buffer_size = max_buffer_size
        self.device_id = device_id
        self._initialized = False

        if _lib is not None:
            self._init_library()

    def _init_library(self):
        """Initialize library function bindings."""
        if self._initialized:
            return

        # cuda_prefetch_init
        _lib.cuda_prefetch_init.argtypes = [ctypes.c_size_t]
        _lib.cuda_prefetch_init.restype = cudaErrorr_t

        # cuda_prefetch_init_with_device
        _lib.cuda_prefetch_init_with_device.argtypes = [ctypes.c_size_t, ctypes.c_int]
        _lib.cuda_prefetch_init_with_device.restype = cudaErrorr_t

        # cuda_prefetch_async
        _lib.cuda_prefetch_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.cuda_prefetch_async.restype = cudaErrorr_t

        # cuda_prefetch_async_with_stream
        _lib.cuda_prefetch_async_with_stream.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            cudaStream_t,
        ]
        _lib.cuda_prefetch_async_with_stream.restype = cudaErrorr_t

        # cuda_prefetch_via_buffer
        _lib.cuda_prefetch_via_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _lib.cuda_prefetch_via_buffer.restype = cudaErrorr_t

        # cuda_prefetch_get_active_buffer
        _lib.cuda_prefetch_get_active_buffer.argtypes = []
        _lib.cuda_prefetch_get_active_buffer.restype = ctypes.c_void_p

        # cuda_prefetch_get_active_stream
        _lib.cuda_prefetch_get_active_stream.argtypes = []
        _lib.cuda_prefetch_get_active_stream.restype = cudaStream_t

        # cuda_prefetch_get_active_event
        _lib.cuda_prefetch_get_active_event.argtypes = []
        _lib.cuda_prefetch_get_active_event.restype = cudaEvent_t

        # cuda_prefetch_swap_buffers
        _lib.cuda_prefetch_swap_buffers.argtypes = []
        _lib.cuda_prefetch_swap_buffers.restype = None

        # cuda_prefetch_is_buffer_a_active
        _lib.cuda_prefetch_is_buffer_a_active.argtypes = []
        _lib.cuda_prefetch_is_buffer_a_active.restype = ctypes.c_int

        # cuda_prefetch_get_buffer_size
        _lib.cuda_prefetch_get_buffer_size.argtypes = []
        _lib.cuda_prefetch_get_buffer_size.restype = ctypes.c_size_t

        # cuda_prefetch_wait_for_task
        _lib.cuda_prefetch_wait_for_task.argtypes = [ctypes.c_int]
        _lib.cuda_prefetch_wait_for_task.restype = cudaErrorr_t

        # cuda_prefetch_destroy
        _lib.cuda_prefetch_destroy.argtypes = []
        _lib.cuda_prefetch_destroy.restype = cudaErrorr_t

        # cuda_malloc_pinned
        _lib.cuda_malloc_pinned.argtypes = [ctypes.c_size_t]
        _lib.cuda_malloc_pinned.restype = ctypes.c_void_p

        # cuda_free_pinned
        _lib.cuda_free_pinned.argtypes = [ctypes.c_void_p]
        _lib.cuda_free_pinned.restype = cudaErrorr_t

        # cuda_memcpy_async_h2d
        _lib.cuda_memcpy_async_h2d.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            cudaStream_t,
        ]
        _lib.cuda_memcpy_async_h2d.restype = cudaErrorr_t

        # cuda_memcpy_async_d2h
        _lib.cuda_memcpy_async_d2h.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            cudaStream_t,
        ]
        _lib.cuda_memcpy_async_d2h.restype = cudaErrorr_t

        # Initialize
        if self.device_id >= 0:
            err = _lib.cuda_prefetch_init_with_device(self.max_buffer_size, self.device_id)
        else:
            err = _lib.cuda_prefetch_init(self.max_buffer_size)

        if err == 0:
            self._initialized = True

    def prefetch(self, host_ptr: Any, device_ptr: Any, size: int) -> cudaErrorr_t:
        """
        Queue async prefetch.

        Args:
            host_ptr: Source host pointer (numpy array or ctypes pointer)
            device_ptr: Destination device pointer
            size: Size in bytes
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        if hasattr(host_ptr, "ctypes"):
            host_ptr = host_ptr.ctypes.data
        elif hasattr(host_ptr, "data_ptr"):
            host_ptr = host_ptr.data_ptr()

        if hasattr(device_ptr, "ctypes"):
            device_ptr = device_ptr.ctypes.data
        elif hasattr(device_ptr, "data_ptr"):
            device_ptr = device_ptr.data_ptr()

        return _lib.cuda_prefetch_async(
            ctypes.c_void_p(host_ptr), ctypes.c_void_p(device_ptr), ctypes.c_size_t(size)
        )

    def prefetch_via_buffer(self, host_ptr: Any, device_ptr: Any, size: int) -> cudaErrorr_t:
        """Queue async prefetch using internal pinned buffer."""
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        if hasattr(host_ptr, "ctypes"):
            host_ptr = host_ptr.ctypes.data

        if hasattr(device_ptr, "ctypes"):
            device_ptr = device_ptr.ctypes.data

        return _lib.cuda_prefetch_via_buffer(
            ctypes.c_void_p(host_ptr), ctypes.c_void_p(device_ptr), ctypes.c_size_t(size)
        )

    def get_active_buffer(self) -> Optional[int]:
        """Get active pinned buffer pointer."""
        if not self._initialized or _lib is None:
            return None
        ptr = _lib.cuda_prefetch_get_active_buffer()
        return ptr if ptr else None

    def get_active_stream(self) -> cudaStream_t:
        """Get active stream."""
        if not self._initialized or _lib is None:
            return cudaStream_t(0)
        return _lib.cuda_prefetch_get_active_stream()

    def get_active_event(self) -> cudaEvent_t:
        """Get active event."""
        if not self._initialized or _lib is None:
            return cudaEvent_t(0)
        return _lib.cuda_prefetch_get_active_event()

    def swap_buffers(self):
        """Swap buffers for double buffering."""
        if self._initialized and _lib is not None:
            _lib.cuda_prefetch_swap_buffers()

    def is_buffer_a_active(self) -> bool:
        """Check if buffer A is active."""
        if not self._initialized or _lib is None:
            return False
        return bool(_lib.cuda_prefetch_is_buffer_a_active())

    def get_buffer_size(self) -> int:
        """Get buffer size in bytes."""
        if not self._initialized or _lib is None:
            return 0
        return _lib.cuda_prefetch_get_buffer_size()

    def wait_for_task(self, task_id: int) -> cudaErrorr_t:
        """Wait for prefetch task to complete."""
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)
        return _lib.cuda_prefetch_wait_for_task(task_id)

    @staticmethod
    def malloc_pinned(size: int) -> Optional[int]:
        """Allocate pinned host memory."""
        if _lib is None:
            return None
        return _lib.cuda_malloc_pinned(ctypes.c_size_t(size))

    @staticmethod
    def free_pinned(ptr: int) -> cudaErrorr_t:
        """Free pinned host memory."""
        if _lib is None:
            return cudaErrorr_t(1)
        return _lib.cuda_free_pinned(ctypes.c_void_p(ptr))

    def destroy(self):
        """Destroy prefetch manager."""
        if self._initialized and _lib is not None:
            _lib.cuda_prefetch_destroy()
            self._initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.destroy()


# ============================================================================
# Multi-Stream Pipeline
# ============================================================================


class CudaMultiStreamPipeline:
    """
    CUDA Multi-Stream Pipeline for true async execution.

    Uses multiple CUDA streams to overlap:
    1. Layer N compute in stream 0
    2. Layer N+1 transfer in stream 1
    3. Layer N+2 transfer in stream 2
    """

    def __init__(
        self, num_layers: int = 32, layer_buffer_size: int = 100 * 1024 * 1024, device_id: int = -1
    ):
        """
        Initialize multi-stream pipeline.

        Args:
            num_layers: Number of layers in the model
            layer_buffer_size: Buffer size per layer in bytes
            device_id: CUDA device ID (-1 for current device)
        """
        self.num_layers = num_layers
        self.layer_buffer_size = layer_buffer_size
        self.device_id = device_id
        self._initialized = False

        if _lib is not None:
            self._init_library()

    def _init_library(self):
        """Initialize library function bindings."""
        if self._initialized:
            return

        # cuda_pipeline_init
        _lib.cuda_pipeline_init.argtypes = [ctypes.c_int, ctypes.c_size_t]
        _lib.cuda_pipeline_init.restype = cudaErrorr_t

        # cuda_pipeline_init_with_device
        _lib.cuda_pipeline_init_with_device.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
        _lib.cuda_pipeline_init_with_device.restype = cudaErrorr_t

        # cuda_pipeline_transfer
        _lib.cuda_pipeline_transfer.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        _lib.cuda_pipeline_transfer.restype = cudaErrorr_t

        # cuda_pipeline_get_buffer
        _lib.cuda_pipeline_get_buffer.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_get_buffer.restype = ctypes.c_void_p

        # cuda_pipeline_get_buffer_size
        _lib.cuda_pipeline_get_buffer_size.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_get_buffer_size.restype = ctypes.c_size_t

        # cuda_pipeline_wait
        _lib.cuda_pipeline_wait.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_wait.restype = cudaErrorr_t

        # cuda_pipeline_check_ready
        _lib.cuda_pipeline_check_ready.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_check_ready.restype = cudaErrorr_t

        # cuda_pipeline_get_compute_stream
        _lib.cuda_pipeline_get_compute_stream.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_get_compute_stream.restype = cudaStream_t

        # cuda_pipeline_get_transfer_stream
        _lib.cuda_pipeline_get_transfer_stream.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_get_transfer_stream.restype = cudaStream_t

        # cuda_pipeline_get_compute_event
        _lib.cuda_pipeline_get_compute_event.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_get_compute_event.restype = cudaEvent_t

        # cuda_pipeline_get_transfer_event
        _lib.cuda_pipeline_get_transfer_event.argtypes = [ctypes.c_int]
        _lib.cuda_pipeline_get_transfer_event.restype = cudaEvent_t

        # cuda_pipeline_get_current_layer
        _lib.cuda_pipeline_get_current_layer.argtypes = []
        _lib.cuda_pipeline_get_current_layer.restype = ctypes.c_int

        # cuda_pipeline_get_next_layer
        _lib.cuda_pipeline_get_next_layer.argtypes = []
        _lib.cuda_pipeline_get_next_layer.restype = ctypes.c_int

        # cuda_pipeline_get_num_layers
        _lib.cuda_pipeline_get_num_layers.argtypes = []
        _lib.cuda_pipeline_get_num_layers.restype = ctypes.c_int

        # cuda_pipeline_is_initialized
        _lib.cuda_pipeline_is_initialized.argtypes = []
        _lib.cuda_pipeline_is_initialized.restype = ctypes.c_int

        # cuda_pipeline_destroy
        _lib.cuda_pipeline_destroy.argtypes = []
        _lib.cuda_pipeline_destroy.restype = cudaErrorr_t

        # Initialize
        if self.device_id >= 0:
            err = _lib.cuda_pipeline_init_with_device(
                self.num_layers, self.layer_buffer_size, self.device_id
            )
        else:
            err = _lib.cuda_pipeline_init(self.num_layers, self.layer_buffer_size)

        if err == 0:
            self._initialized = True

    def transfer(self, layer_idx: int, host_data: Any, size: int) -> cudaErrorr_t:
        """
        Start async transfer for a layer.

        Args:
            layer_idx: Layer index
            host_data: Source host data (numpy array or pointer)
            size: Size in bytes
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        if hasattr(host_data, "ctypes"):
            host_data = host_data.ctypes.data
        elif hasattr(host_data, "data_ptr"):
            host_data = host_data.data_ptr()

        return _lib.cuda_pipeline_transfer(
            ctypes.c_int(layer_idx), ctypes.c_void_p(host_data), ctypes.c_size_t(size)
        )

    def get_buffer(self, layer_idx: int) -> Optional[int]:
        """Get device buffer for a layer."""
        if not self._initialized or _lib is None:
            return None
        return _lib.cuda_pipeline_get_buffer(ctypes.c_int(layer_idx))

    def get_buffer_size(self, layer_idx: int) -> int:
        """Get buffer size for a layer."""
        if not self._initialized or _lib is None:
            return 0
        return _lib.cuda_pipeline_get_buffer_size(ctypes.c_int(layer_idx))

    def wait(self, layer_idx: int) -> cudaErrorr_t:
        """Wait for layer compute to complete."""
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)
        return _lib.cuda_pipeline_wait(ctypes.c_int(layer_idx))

    def check_ready(self, layer_idx: int) -> cudaErrorr_t:
        """Check if layer is ready (non-blocking)."""
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)
        return _lib.cuda_pipeline_check_ready(ctypes.c_int(layer_idx))

    def get_compute_stream(self, layer_idx: int) -> cudaStream_t:
        """Get compute stream for a layer."""
        if not self._initialized or _lib is None:
            return cudaStream_t(0)
        return _lib.cuda_pipeline_get_compute_stream(ctypes.c_int(layer_idx))

    def get_transfer_stream(self, layer_idx: int) -> cudaStream_t:
        """Get transfer stream for a layer."""
        if not self._initialized or _lib is None:
            return cudaStream_t(0)
        return _lib.cuda_pipeline_get_transfer_stream(ctypes.c_int(layer_idx))

    def get_compute_event(self, layer_idx: int) -> cudaEvent_t:
        """Get compute complete event for a layer."""
        if not self._initialized or _lib is None:
            return cudaEvent_t(0)
        return _lib.cuda_pipeline_get_compute_event(ctypes.c_int(layer_idx))

    def get_transfer_event(self, layer_idx: int) -> cudaEvent_t:
        """Get transfer complete event for a layer."""
        if not self._initialized or _lib is None:
            return cudaEvent_t(0)
        return _lib.cuda_pipeline_get_transfer_event(ctypes.c_int(layer_idx))

    def get_current_layer(self) -> int:
        """Get current layer index."""
        if not self._initialized or _lib is None:
            return 0
        return _lib.cuda_pipeline_get_current_layer()

    def get_next_layer(self) -> int:
        """Get next layer index (round-robin)."""
        if not self._initialized or _lib is None:
            return 0
        return _lib.cuda_pipeline_get_next_layer()

    @property
    def is_initialized(self) -> bool:
        """Check if pipeline is initialized."""
        if _lib is None:
            return False
        return bool(_lib.cuda_pipeline_is_initialized())

    def destroy(self):
        """Destroy pipeline."""
        if self._initialized and _lib is not None:
            _lib.cuda_pipeline_destroy()
            self._initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.destroy()


# ============================================================================
# Fused Kernels
# ============================================================================


class CudaFusedKernels:
    """
    CUDA Fused Kernels for reduced memory transfers.

    Provides fused operations:
    1. Linear + Activation (GELU/SiLU/ReLU)
    2. LayerNorm/RMSNorm + Linear
    3. MatMul + Bias + Activation
    4. Add + RMSNorm
    5. QKV Projection
    """

    ACTIVATION_NONE = 0
    ACTIVATION_GELU = 1
    ACTIVATION_SILU = 2
    ACTIVATION_RELU = 3
    ACTIVATION_SIGMOID = 4

    def __init__(self):
        """Initialize fused kernels."""
        self._initialized = False

        if _lib is not None:
            self._init_library()

    def _init_library(self):
        """Initialize library function bindings."""
        if self._initialized:
            return

        # cuda_fused_linear_gelu
        _lib.cuda_fused_linear_gelu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            cudaStream_t,
        ]
        _lib.cuda_fused_linear_gelu.restype = cudaErrorr_t

        # cuda_fused_linear_silu
        _lib.cuda_fused_linear_silu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            cudaStream_t,
        ]
        _lib.cuda_fused_linear_silu.restype = cudaErrorr_t

        # cuda_fused_linear_relu
        _lib.cuda_fused_linear_relu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            cudaStream_t,
        ]
        _lib.cuda_fused_linear_relu.restype = cudaErrorr_t

        # cuda_fused_layernorm_linear
        _lib.cuda_fused_layernorm_linear.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            cudaStream_t,
        ]
        _lib.cuda_fused_layernorm_linear.restype = cudaErrorr_t

        # cuda_fused_rmsnorm_linear
        _lib.cuda_fused_rmsnorm_linear.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            cudaStream_t,
        ]
        _lib.cuda_fused_rmsnorm_linear.restype = cudaErrorr_t

        # cuda_fused_matmul_bias_activation
        _lib.cuda_fused_matmul_bias_activation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            cudaStream_t,
        ]
        _lib.cuda_fused_matmul_bias_activation.restype = cudaErrorr_t

        # cuda_fused_matmul_tiled
        _lib.cuda_fused_matmul_tiled.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            cudaStream_t,
        ]
        _lib.cuda_fused_matmul_tiled.restype = cudaErrorr_t

        # cuda_fused_qkv_projection
        _lib.cuda_fused_qkv_projection.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            cudaStream_t,
        ]
        _lib.cuda_fused_qkv_projection.restype = cudaErrorr_t

        # cuda_fused_add_rmsnorm
        _lib.cuda_fused_add_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            cudaStream_t,
        ]
        _lib.cuda_fused_add_rmsnorm.restype = cudaErrorr_t

        # cuda_fused_add_rmsnorm_linear
        _lib.cuda_fused_add_rmsnorm_linear.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            cudaStream_t,
        ]
        _lib.cuda_fused_add_rmsnorm_linear.restype = cudaErrorr_t

        # cuda_get_activation_type
        _lib.cuda_get_activation_type.argtypes = [ctypes.c_char_p]
        _lib.cuda_get_activation_type.restype = ctypes.c_int

        # cuda_get_recommended_block_size
        _lib.cuda_get_recommended_block_size.argtypes = [ctypes.c_int]
        _lib.cuda_get_recommended_block_size.restype = ctypes.c_int

        self._initialized = True

    def _get_ptr(self, arr: Any) -> int:
        """Get pointer from array or tensor."""
        if hasattr(arr, "ctypes"):
            return arr.ctypes.data
        elif hasattr(arr, "data_ptr"):
            return arr.data_ptr()
        elif isinstance(arr, (list, tuple)):
            # Converter lista para ctypes e obter pointer
            arr_ctypes = (ctypes.c_float * len(arr))(*arr)
            return ctypes.addressof(arr_ctypes)
        elif isinstance(arr, int):
            return arr
        return arr

    def linear_gelu(self, input, weight, bias, output, stream: cudaStream_t = None) -> cudaErrorr_t:
        """
        Fused Linear + GELU: output = GELU(input @ weight.T + bias)

        Args:
            input: Input tensor [batch_size, in_features]
            weight: Weight matrix [out_features, in_features]
            bias: Bias vector [out_features]
            output: Output tensor [batch_size, out_features]
            stream: CUDA stream (optional)
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        shape_in = get_shape(input)
        shape_out = get_shape(output)

        return _lib.cuda_fused_linear_gelu(
            ctypes.c_void_p(self._get_ptr(input)),
            ctypes.c_void_p(self._get_ptr(weight)),
            ctypes.c_void_p(self._get_ptr(bias)),
            ctypes.c_void_p(self._get_ptr(output)),
            ctypes.c_int(shape_in[0]),
            ctypes.c_int(shape_in[1]),
            ctypes.c_int(shape_out[1]),
            stream if stream else cudaStream_t(0),
        )

    def linear_silu(self, input, weight, bias, output, stream: cudaStream_t = None) -> cudaErrorr_t:
        """
        Fused Linear + SiLU: output = SiLU(input @ weight.T + bias)
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        shape_in = get_shape(input)
        shape_out = get_shape(output)

        return _lib.cuda_fused_linear_silu(
            ctypes.c_void_p(self._get_ptr(input)),
            ctypes.c_void_p(self._get_ptr(weight)),
            ctypes.c_void_p(self._get_ptr(bias)),
            ctypes.c_void_p(self._get_ptr(output)),
            ctypes.c_int(shape_in[0]),
            ctypes.c_int(shape_in[1]),
            ctypes.c_int(shape_out[1]),
            stream if stream else cudaStream_t(0),
        )

    def linear_relu(self, input, weight, bias, output, stream: cudaStream_t = None) -> cudaErrorr_t:
        """
        Fused Linear + ReLU: output = ReLU(input @ weight.T + bias)
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        shape_in = get_shape(input)
        shape_out = get_shape(output)

        return _lib.cuda_fused_linear_relu(
            ctypes.c_void_p(self._get_ptr(input)),
            ctypes.c_void_p(self._get_ptr(weight)),
            ctypes.c_void_p(self._get_ptr(bias)),
            ctypes.c_void_p(self._get_ptr(output)),
            ctypes.c_int(shape_in[0]),
            ctypes.c_int(shape_in[1]),
            ctypes.c_int(shape_out[1]),
            stream if stream else cudaStream_t(0),
        )

    def matmul_bias_activation(
        self, A, B, bias, C, activation_type: int = 0, stream: cudaStream_t = None
    ) -> cudaErrorr_t:
        """
        Fused MatMul + Bias + Activation: C = Activation(A @ B + bias)

        Args:
            A: Input matrix [M, K]
            B: Weight matrix [K, N]
            bias: Bias vector [N]
            C: Output matrix [M, N]
            activation_type: 0=none, 1=gelu, 2=silu, 3=relu, 4=sigmoid
            stream: CUDA stream (optional)
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        shape_A = get_shape(A)
        shape_B = get_shape(B)

        return _lib.cuda_fused_matmul_bias_activation(
            ctypes.c_void_p(self._get_ptr(A)),
            ctypes.c_void_p(self._get_ptr(B)),
            ctypes.c_void_p(self._get_ptr(bias)),
            ctypes.c_void_p(self._get_ptr(C)),
            ctypes.c_int(shape_A[0]),
            ctypes.c_int(shape_B[1]),
            ctypes.c_int(shape_A[1]),
            ctypes.c_int(activation_type),
            stream if stream else cudaStream_t(0),
        )

    def matmul_tiled(
        self, A, B, bias, C, activation_type: int = 0, stream: cudaStream_t = None
    ) -> cudaErrorr_t:
        """
        Fused MatMul (tiled) + Bias + Activation.
        Uses shared memory tiling for better performance.
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        shape_A = get_shape(A)
        shape_B = get_shape(B)

        return _lib.cuda_fused_matmul_tiled(
            ctypes.c_void_p(self._get_ptr(A)),
            ctypes.c_void_p(self._get_ptr(B)),
            ctypes.c_void_p(self._get_ptr(bias)),
            ctypes.c_void_p(self._get_ptr(C)),
            ctypes.c_int(shape_A[0]),
            ctypes.c_int(shape_B[1]),
            ctypes.c_int(shape_A[1]),
            ctypes.c_int(activation_type),
            stream if stream else cudaStream_t(0),
        )

    def add_rmsnorm(
        self, x, residual, weight, output, eps: float = 1e-6, stream: cudaStream_t = None
    ) -> cudaErrorr_t:
        """
        Fused Add + RMSNorm: output = RMSNorm(x + residual)
        """
        if not self._initialized or _lib is None:
            return cudaErrorr_t(1)

        shape_x = get_shape(x)
        features = shape_x[-1]
        batch_size = 1
        for dim in shape_x[:-1]:
            batch_size *= dim

        return _lib.cuda_fused_add_rmsnorm(
            ctypes.c_void_p(self._get_ptr(x)),
            ctypes.c_void_p(self._get_ptr(residual)),
            ctypes.c_void_p(self._get_ptr(weight)),
            ctypes.c_void_p(self._get_ptr(output)),
            ctypes.c_int(batch_size),
            ctypes.c_int(features),
            ctypes.c_float(eps),
            stream if stream else cudaStream_t(0),
        )

    @staticmethod
    def get_activation_type(name: str) -> int:
        """Get activation type from name."""
        if _lib is None:
            return 0
        return _lib.cuda_get_activation_type(name.encode())

    @staticmethod
    def get_recommended_block_size(problem_size: int) -> int:
        """Get recommended block size for fused kernels."""
        if _lib is None:
            return 256
        return _lib.cuda_get_recommended_block_size(problem_size)


# ============================================================================
# Convenience Functions
# ============================================================================


def init_all(
    num_streams: int = 4,
    prefetch_size: int = 100 * 1024 * 1024,
    num_layers: int = 32,
    layer_size: int = 100 * 1024 * 1024,
    device_id: int = -1,
) -> Tuple[CudaStreamManager, CudaAsyncPrefetch, CudaMultiStreamPipeline, CudaFusedKernels]:
    """
    Initialize all CUDA optimization managers.

    Args:
        num_streams: Number of CUDA streams
        prefetch_size: Prefetch buffer size in bytes
        num_layers: Number of model layers
        layer_size: Buffer size per layer in bytes
        device_id: CUDA device ID (-1 for current)

    Returns:
        Tuple of (stream_manager, prefetch_manager, pipeline, fused_kernels)
    """
    stream_manager = CudaStreamManager(num_streams, device_id)
    prefetch_manager = CudaAsyncPrefetch(prefetch_size, device_id)
    pipeline = CudaMultiStreamPipeline(num_layers, layer_size, device_id)
    fused_kernels = CudaFusedKernels()

    return stream_manager, prefetch_manager, pipeline, fused_kernels


def destroy_all(
    stream_manager: CudaStreamManager,
    prefetch_manager: CudaAsyncPrefetch,
    pipeline: CudaMultiStreamPipeline,
):
    """
    Destroy all CUDA optimization managers.

    Args:
        stream_manager: Stream manager to destroy
        prefetch_manager: Prefetch manager to destroy
        pipeline: Pipeline to destroy
    """
    if stream_manager:
        stream_manager.destroy()
    if prefetch_manager:
        prefetch_manager.destroy()
    if pipeline:
        pipeline.destroy()


# ============================================================================
# Module Exports
# ============================================================================

__all__ = [
    # Classes
    "CudaStreamManager",
    "CudaAsyncPrefetch",
    "CudaMultiStreamPipeline",
    "CudaFusedKernels",
    # Convenience functions
    "init_all",
    "destroy_all",
    # Constants
    "ACTIVATION_NONE",
    "ACTIVATION_GELU",
    "ACTIVATION_SILU",
    "ACTIVATION_RELU",
    "ACTIVATION_SIGMOID",
]

# Module-level constants
ACTIVATION_NONE = 0
ACTIVATION_GELU = 1
ACTIVATION_SILU = 2
ACTIVATION_RELU = 3
ACTIVATION_SIGMOID = 4
