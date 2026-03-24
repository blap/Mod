"""
Python Wrapper for C++ Memory Optimizations.

Provides Python interface for:
- CPU Offloading Manager (GPU↔CPU tensor transfers)
- Activation Checkpointing (memory-efficient forward pass)
- Layer-wise Executor (layer-by-layer execution)
- Dynamic Memory Manager (memory pressure monitoring)

Example:
    >>> from inference_pio.plugins.common.cpp_optimizations_wrapper import (
    ...     CpuOffloadManager,
    ...     ActivationCheckpoint,
    ...     LayerwiseExecutor,
    ...     DynamicMemoryManager,
    ...     MemoryPressure
    ... )
    >>>
    >>> # CPU Offloading
    >>> offload = CpuOffloadManager(max_cpu_memory_mb=4096)
    >>> offload.offload_to_cpu(gpu_tensor, cpu_tensor)
    >>>
    >>> # Activation Checkpointing
    >>> checkpoint = ActivationCheckpoint()
    >>> checkpoint.save("layer_0", tensor)
    >>> recovered = checkpoint.get("layer_0")
    >>>
    >>> # Memory Management
    >>> mem_mgr = DynamicMemoryManager(max_ram_mb=8192, max_gpu_mb=4096)
    >>> pressure = mem_mgr.check_pressure()
    >>> if pressure == MemoryPressure.CRITICAL:
    ...     mem_mgr.free_low_priority()
"""

import ctypes
import os
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, List, Optional

# ============================================================================
# ENUMS
# ============================================================================


class MemoryPressure(IntEnum):
    """Memory pressure levels."""

    NORMAL = 0  # < 80% usage
    HIGH = 1  # 80-90% usage
    CRITICAL = 2  # 90-95% usage
    SEVERE = 3  # > 95% usage


class AllocationPriority(IntEnum):
    """Allocation priority levels."""

    LOW = 0  # First to be freed
    NORMAL = 1  # Default priority
    HIGH = 2  # Only freed under severe pressure
    CRITICAL = 3  # Never freed automatically


# ============================================================================
# DATA CLASSES
# ============================================================================


@dataclass
class OffloadStats:
    """CPU offloading statistics."""

    total_transfers: int = 0
    gpu_to_cpu_count: int = 0
    cpu_to_gpu_count: int = 0
    total_bytes_transferred: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    current_cpu_memory: int = 0
    max_cpu_memory: int = 0
    cache_evictions: int = 0
    avg_transfer_time_ms: float = 0.0


@dataclass
class CheckpointStats:
    """Activation checkpoint statistics."""

    total_checkpoints: int = 0
    active_checkpoints: int = 0
    released_checkpoints: int = 0
    total_saves: int = 0
    total_gets: int = 0
    total_releases: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    total_memory_bytes: int = 0


@dataclass
class ExecutorStats:
    """Layer-wise executor statistics."""

    total_layers_executed: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    disk_loads: int = 0
    disk_saves: int = 0
    current_cached_layers: int = 0
    total_memory_bytes: int = 0
    avg_layer_time_ms: float = 0.0


@dataclass
class MemoryStats:
    """Memory manager statistics."""

    ram_used: int = 0
    ram_max: int = 0
    ram_total: int = 0
    ram_available: int = 0
    ram_usage_percent: float = 0.0
    gpu_used: int = 0
    gpu_max: int = 0
    gpu_total: int = 0
    gpu_usage_percent: float = 0.0
    total_allocations: int = 0
    active_allocations: int = 0
    total_frees: int = 0
    evictions: int = 0
    current_pressure: int = 0
    peak_ram_usage: int = 0
    peak_gpu_usage: int = 0


# ============================================================================
# TENSOR WRAPPER
# ============================================================================


class Tensor:
    """
    Tensor wrapper for C++ tensor operations.

    Provides interface to C++ Tensor structure.
    """

    def __init__(self, shape: List[int], device_id: int = -1, data_ptr: Optional[int] = None):
        """
        Initialize tensor.

        Args:
            shape: Tensor shape
            device_id: -1 for CPU, >= 0 for GPU
            data_ptr: Optional pointer to existing data
        """
        self.shape = shape
        self.ndim = len(shape)
        self.size = 1
        for dim in shape:
            self.size *= dim
        self.device_id = device_id
        self._handle = data_ptr
        self._data = None

    @classmethod
    def from_handle(cls, handle: int, shape: Optional[List[int]] = None):
        """Create tensor from C++ handle."""
        if shape is None:
            # Would need to query C++ for shape
            shape = [1]
        return cls(shape=shape, data_ptr=handle)

    @property
    def handle(self) -> Optional[int]:
        """Get C++ handle."""
        return self._handle

    def load_data(self, data: List[float]):
        """Load data into tensor."""
        self._data = data

    def get_data(self) -> Optional[List[float]]:
        """Get data from tensor."""
        return self._data


# ============================================================================
# TYPE DEFINITIONS
# ============================================================================


class OffloadStatsStruct(ctypes.Structure):
    """Statistics from CPU offload manager."""

    _fields_ = [
        ("total_offloads", ctypes.c_size_t),
        ("total_loads", ctypes.c_size_t),
        ("total_memory_bytes", ctypes.c_size_t),
        ("cache_hits", ctypes.c_size_t),
        ("cache_misses", ctypes.c_size_t),
        ("offload_time_ms", ctypes.c_double),
        ("load_time_ms", ctypes.c_double),
    ]


# ============================================================================
# CPU OFFLOAD MANAGER
# ============================================================================


class CpuOffloadManager:
    """
    CPU Offloading Manager for GPU↔CPU tensor transfers.

    Manages LRU cache of tensors in CPU memory and provides
    efficient transfer between GPU and CPU.

    Example:
        >>> offload = CpuOffloadManager(max_cpu_memory_mb=4096)
        >>>
        >>> # Offload from GPU to CPU
        >>> cpu_tensor = Tensor(shape, device_id=-1)
        >>> offload.offload_to_cpu(gpu_tensor, cpu_tensor)
        >>>
        >>> # Load back to GPU
        >>> offload.load_to_gpu(cpu_tensor, gpu_tensor)
        >>>
        >>> # Check stats
        >>> stats = offload.get_stats()
        >>> print(f"Cache hits: {stats.cache_hits}")
    """

    def __init__(self, max_cpu_memory_mb: int = 4096):
        """
        Initialize CPU offload manager.

        Args:
            max_cpu_memory_mb: Maximum CPU memory in MB
        """
        self._lib = self._load_library("cpu_offload_manager")
        self._max_memory = max_cpu_memory_mb * 1024 * 1024

        if self._lib:
            self._lib.cpu_offload_manager_create.argtypes = [ctypes.c_size_t]
            self._lib.cpu_offload_manager_create.restype = ctypes.c_void_p

            self._lib.cpu_offload_manager_destroy.argtypes = [ctypes.c_void_p]
            self._lib.cpu_offload_manager_destroy.restype = None

            self._lib.cpu_offload_manager_offload_to_cpu.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self._lib.cpu_offload_manager_offload_to_cpu.restype = ctypes.c_int

            self._lib.cpu_offload_manager_load_to_gpu.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self._lib.cpu_offload_manager_load_to_gpu.restype = ctypes.c_int

            self._lib.cpu_offload_manager_get_stats.argtypes = [ctypes.c_void_p]
            self._lib.cpu_offload_manager_get_stats.restype = OffloadStatsStruct

            self._handle = self._lib.cpu_offload_manager_create(self._max_memory)
        else:
            self._handle = None

    def _load_library(self, name: str):
        """Load C++ library."""
        if os.name == "nt":
            lib_name = f"{name}.dll"
        else:
            lib_name = f"lib{name}.so"

        lib_paths = [
            os.path.join(os.path.dirname(__file__), lib_name),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "common", lib_name),
            lib_name,
        ]

        for lib_path in lib_paths:
            if os.path.exists(lib_path):
                try:
                    return ctypes.CDLL(
                        lib_path, winmode=ctypes.RTLD_GLOBAL if os.name == "nt" else 0
                    )
                except OSError:
                    pass

        return None

    def offload_to_cpu(self, gpu_tensor: Tensor, cpu_tensor: Tensor) -> bool:
        """
        Offload tensor from GPU to CPU.

        Args:
            gpu_tensor: Tensor on GPU
            cpu_tensor: Tensor on CPU (destination)

        Returns:
            True if successful
        """
        if not self._handle or not self._lib:
            return False

        result = self._lib.cpu_offload_manager_offload_to_cpu(
            self._handle, ctypes.c_void_p(gpu_tensor.handle), ctypes.c_void_p(cpu_tensor.handle)
        )
        return result == 0

    def load_to_gpu(self, cpu_tensor: Tensor, gpu_tensor: Tensor) -> bool:
        """
        Load tensor from CPU to GPU.

        Args:
            cpu_tensor: Tensor on CPU
            gpu_tensor: Tensor on GPU (destination)

        Returns:
            True if successful
        """
        if not self._handle or not self._lib:
            return False

        result = self._lib.cpu_offload_manager_load_to_gpu(
            self._handle, ctypes.c_void_p(cpu_tensor.handle), ctypes.c_void_p(gpu_tensor.handle)
        )
        return result == 0

    def cache_tensor(self, gpu_tensor: Tensor, tensor_id: str) -> bool:
        """
        Cache tensor in CPU memory.

        Args:
            gpu_tensor: Tensor on GPU
            tensor_id: Unique identifier for the tensor

        Returns:
            True if successful
        """
        if not self._handle or not self._lib:
            return False

        self._lib.cpu_offload_manager_cache_tensor.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._lib.cpu_offload_manager_cache_tensor.restype = ctypes.c_int

        result = self._lib.cpu_offload_manager_cache_tensor(
            self._handle, ctypes.c_void_p(gpu_tensor.handle), tensor_id.encode("utf-8")
        )
        return result == 0

    def load_from_cache(self, gpu_tensor: Tensor, tensor_id: str) -> bool:
        """
        Load tensor from CPU cache to GPU.

        Args:
            gpu_tensor: Tensor on GPU (destination)
            tensor_id: Unique identifier for the tensor

        Returns:
            True if successful
        """
        if not self._handle or not self._lib:
            return False

        self._lib.cpu_offload_manager_load_from_cache.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._lib.cpu_offload_manager_load_from_cache.restype = ctypes.c_int

        result = self._lib.cpu_offload_manager_load_from_cache(
            self._handle, ctypes.c_void_p(gpu_tensor.handle), tensor_id.encode("utf-8")
        )
        return result == 0

    def is_cached(self, tensor_id: str) -> bool:
        """Check if tensor is in cache."""
        if not self._handle or not self._lib:
            return False

        self._lib.cpu_offload_manager_is_cached.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.cpu_offload_manager_is_cached.restype = ctypes.c_bool

        return self._lib.cpu_offload_manager_is_cached(self._handle, tensor_id.encode("utf-8"))

    def remove_from_cache(self, tensor_id: str) -> bool:
        """Remove tensor from cache."""
        if not self._handle or not self._lib:
            return False

        self._lib.cpu_offload_manager_remove_from_cache.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._lib.cpu_offload_manager_remove_from_cache.restype = ctypes.c_int

        result = self._lib.cpu_offload_manager_remove_from_cache(
            self._handle, tensor_id.encode("utf-8")
        )
        return result == 0

    def clear_cache(self):
        """Clear entire cache."""
        if self._handle and self._lib:
            self._lib.cpu_offload_manager_clear_cache.argtypes = [ctypes.c_void_p]
            self._lib.cpu_offload_manager_clear_cache(self._handle)

    def get_stats(self) -> OffloadStats:
        """Get offloading statistics."""
        if not self._handle or not self._lib:
            return OffloadStats()

        # Define struct type
        class OffloadStatsStruct(ctypes.Structure):
            _fields_ = [
                ("total_transfers", ctypes.c_size_t),
                ("gpu_to_cpu_count", ctypes.c_size_t),
                ("cpu_to_gpu_count", ctypes.c_size_t),
                ("total_bytes_transferred", ctypes.c_size_t),
                ("cache_hits", ctypes.c_size_t),
                ("cache_misses", ctypes.c_size_t),
                ("current_cpu_memory", ctypes.c_size_t),
                ("max_cpu_memory", ctypes.c_size_t),
                ("cache_evictions", ctypes.c_size_t),
                ("avg_transfer_time_ms", ctypes.c_double),
            ]

        stats = self._lib.cpu_offload_manager_get_stats(self._handle)

        return OffloadStats(
            total_transfers=stats.total_offloads + stats.total_loads,
            gpu_to_cpu_count=stats.total_offloads,
            cpu_to_gpu_count=stats.total_loads,
            total_bytes_transferred=stats.total_memory_bytes,
            cache_hits=stats.cache_hits,
            cache_misses=stats.cache_misses,
            current_cpu_memory=stats.total_memory_bytes,
            max_cpu_memory=self._max_memory,
            cache_evictions=0,
            avg_transfer_time_ms=(
                (stats.offload_time_ms + stats.load_time_ms) / 2
                if (stats.offload_time_ms + stats.load_time_ms) > 0
                else 0.0
            ),
        )

    def __del__(self):
        """Cleanup."""
        if self._handle and self._lib:
            self._lib.cpu_offload_manager_destroy(self._handle)


# ============================================================================
# ACTIVATION CHECKPOINT
# ============================================================================


class ActivationCheckpoint:
    """
    Activation Checkpointing for memory-efficient forward pass.

    Saves intermediate activations and allows recovery or
    recomputation as needed.

    Example:
        >>> checkpoint = ActivationCheckpoint()
        >>>
        >>> # Save activation
        >>> checkpoint.save("layer_0_output", tensor)
        >>>
        >>> # Release memory (but keep metadata)
        >>> checkpoint.release("layer_0_output")
        >>>
        >>> # Get activation (returns None if released)
        >>> recovered = checkpoint.get("layer_0_output")
        >>>
        >>> # Check stats
        >>> stats = checkpoint.get_stats()
        >>> print(f"Active checkpoints: {stats.active_checkpoints}")
    """

    def __init__(self):
        """Initialize activation checkpoint."""
        self._lib = self._load_library("activation_checkpoint")
        self._handle = None

        if self._lib:
            self._lib.activation_checkpoint_create.argtypes = []
            self._lib.activation_checkpoint_create.restype = ctypes.c_void_p

            self._lib.activation_checkpoint_destroy.argtypes = [ctypes.c_void_p]
            self._lib.activation_checkpoint_destroy.restype = None

            self._lib.activation_checkpoint_save.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_void_p,
            ]
            self._lib.activation_checkpoint_save.restype = ctypes.c_int

            self._lib.activation_checkpoint_get.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._lib.activation_checkpoint_get.restype = ctypes.c_void_p

            self._lib.activation_checkpoint_release.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._lib.activation_checkpoint_release.restype = ctypes.c_int

            self._handle = self._lib.activation_checkpoint_create()

    def _load_library(self, name: str):
        """Load C++ library."""
        if os.name == "nt":
            lib_name = f"{name}.dll"
        else:
            lib_name = f"lib{name}.so"

        lib_paths = [
            os.path.join(os.path.dirname(__file__), lib_name),
            lib_name,
        ]

        for lib_path in lib_paths:
            if os.path.exists(lib_path):
                try:
                    return ctypes.CDLL(
                        lib_path, winmode=ctypes.RTLD_GLOBAL if os.name == "nt" else 0
                    )
                except OSError:
                    pass

        return None

    def save(self, name: str, tensor: Tensor) -> bool:
        """
        Save activation to checkpoint.

        Args:
            name: Unique name for the checkpoint
            tensor: Tensor to save

        Returns:
            True if successful
        """
        if not self._handle or not self._lib:
            return False

        result = self._lib.activation_checkpoint_save(
            self._handle,
            name.encode("utf-8"),
            ctypes.c_void_p(tensor.handle) if tensor.handle else ctypes.c_void_p(0),
        )
        return result == 0

    def get(self, name: str) -> Optional[Tensor]:
        """
        Get activation from checkpoint.

        Args:
            name: Name of the checkpoint

        Returns:
            Tensor if found and active, None otherwise
        """
        if not self._handle or not self._lib:
            return None

        handle = self._lib.activation_checkpoint_get(self._handle, name.encode("utf-8"))

        if handle:
            return Tensor.from_handle(handle)
        return None

    def release(self, name: str) -> bool:
        """
        Release checkpoint memory.

        Args:
            name: Name of the checkpoint to release

        Returns:
            True if successful
        """
        if not self._handle or not self._lib:
            return False

        result = self._lib.activation_checkpoint_release(self._handle, name.encode("utf-8"))
        return result == 0

    def exists(self, name: str) -> bool:
        """Check if checkpoint exists and is active."""
        if not self._handle or not self._lib:
            return False

        self._lib.activation_checkpoint_exists.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.activation_checkpoint_exists.restype = ctypes.c_bool

        return self._lib.activation_checkpoint_exists(self._handle, name.encode("utf-8"))

    def checkpointed_forward(
        self,
        forward_fn: Callable[[Tensor], Tensor],
        input: Tensor,
        name: str,
        should_save: bool = True,
    ) -> Optional[Tensor]:
        """
        Execute forward with checkpointing.

        Args:
            forward_fn: Forward function to execute
            input: Input tensor
            name: Name for the checkpoint
            should_save: Whether to save result

        Returns:
            Output tensor
        """
        # Check if checkpoint exists
        if should_save and self.exists(name):
            result = self.get(name)
            if result:
                return result

        # Execute forward
        output = forward_fn(input)

        # Save if requested
        if should_save and output:
            self.save(name, output)

        return output

    def get_stats(self) -> CheckpointStats:
        """Get checkpoint statistics."""
        if not self._handle or not self._lib:
            return CheckpointStats()

        class CheckpointStatsStruct(ctypes.Structure):
            _fields_ = [
                ("total_checkpoints", ctypes.c_size_t),
                ("active_checkpoints", ctypes.c_size_t),
                ("released_checkpoints", ctypes.c_size_t),
                ("total_saves", ctypes.c_size_t),
                ("total_gets", ctypes.c_size_t),
                ("total_releases", ctypes.c_size_t),
                ("cache_hits", ctypes.c_size_t),
                ("cache_misses", ctypes.c_size_t),
                ("total_memory_bytes", ctypes.c_size_t),
            ]

        self._lib.activation_checkpoint_get_stats.argtypes = [ctypes.c_void_p]
        self._lib.activation_checkpoint_get_stats.restype = CheckpointStatsStruct

        stats = self._lib.activation_checkpoint_get_stats(self._handle)

        return CheckpointStats(
            total_checkpoints=stats.total_checkpoints,
            active_checkpoints=stats.active_checkpoints,
            released_checkpoints=stats.released_checkpoints,
            total_saves=stats.total_saves,
            total_gets=stats.total_gets,
            total_releases=stats.total_releases,
            cache_hits=stats.cache_hits,
            cache_misses=stats.cache_misses,
            total_memory_bytes=stats.total_memory_bytes,
        )

    def clear(self):
        """Clear all checkpoints."""
        if self._handle and self._lib:
            self._lib.activation_checkpoint_clear.argtypes = [ctypes.c_void_p]
            self._lib.activation_checkpoint_clear(self._handle)

    def get_memory_usage(self) -> int:
        """Get total memory usage in bytes."""
        if not self._handle or not self._lib:
            return 0

        self._lib.activation_checkpoint_get_memory_usage.argtypes = [ctypes.c_void_p]
        self._lib.activation_checkpoint_get_memory_usage.restype = ctypes.c_size_t

        return self._lib.activation_checkpoint_get_memory_usage(self._handle)

    def __del__(self):
        """Cleanup."""
        if self._handle and self._lib:
            self._lib.activation_checkpoint_destroy(self._handle)


# ============================================================================
# LAYERWISE EXECUTOR
# ============================================================================


class LayerwiseExecutor:
    """
    Layer-wise Executor for memory-efficient model execution.

    Executes model layer-by-layer, loading/unloading weights
    from disk as needed.

    Example:
        >>> executor = LayerwiseExecutor(cache_dir="./layer_cache")
        >>>
        >>> # Execute layer-by-layer
        >>> output = executor.execute_layerwise(input_ids, layers)
        >>>
        >>> # Check stats
        >>> stats = executor.get_stats()
        >>> print(f"Disk loads: {stats.disk_loads}")
    """

    def __init__(self, cache_dir: str = "./layer_cache", auto_detect_ssd: bool = True):
        """
        Initialize layer-wise executor.

        Args:
            cache_dir: Directory for layer cache
            auto_detect_ssd: Auto-detect best SSD directory
        """
        self._lib = self._load_library("layerwise_executor")
        self._handle = None

        # Auto-detect best SSD if cache_dir is None or auto_detect_ssd is True
        if cache_dir == "./layer_cache" and auto_detect_ssd:
            cache_dir = self._detect_best_ssd()

        if self._lib:
            self._lib.layerwise_executor_create.argtypes = [ctypes.c_char_p]
            self._lib.layerwise_executor_create.restype = ctypes.c_void_p

            self._lib.layerwise_executor_destroy.argtypes = [ctypes.c_void_p]
            self._lib.layerwise_executor_destroy.restype = None

            self._lib.layerwise_executor_execute_layerwise.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
            ]
            self._lib.layerwise_executor_execute_layerwise.restype = ctypes.c_void_p

            self._handle = self._lib.layerwise_executor_create(cache_dir.encode("utf-8"))

    def _detect_best_ssd(self):
        """
        Detectar melhor SSD disponível baseado em velocidade de escrita.

        Testa diretórios candidatos e retorna o mais rápido.

        Returns:
            Melhor diretório de cache
        """
        import time

        # Candidatos em ordem de prioridade
        candidates = ["./layer_cache_nvme", "./layer_cache_ssd", "./layer_cache", "./cache/layers"]

        best_dir = "./layer_cache_ssd"  # Fallback
        best_speed = 0

        for candidate in candidates:
            try:
                os.makedirs(candidate, exist_ok=True)

                # Testar velocidade de escrita
                test_file = os.path.join(candidate, ".speed_test")
                start = time.time()
                with open(test_file, "wb") as f:
                    f.write(b"x" * 1024 * 1024)  # 1MB
                elapsed = time.time() - start
                os.remove(test_file)

                # Calcular velocidade em MB/s
                if elapsed > 0:
                    speed_mbps = 1.0 / elapsed

                    if speed_mbps > best_speed:
                        best_speed = speed_mbps
                        best_dir = candidate

            except Exception:
                continue

        return best_dir

    def _load_library(self, name: str):
        """Load C++ library."""
        if os.name == "nt":
            lib_name = f"{name}.dll"
        else:
            lib_name = f"lib{name}.so"

        lib_paths = [
            os.path.join(os.path.dirname(__file__), lib_name),
            lib_name,
        ]

        for lib_path in lib_paths:
            if os.path.exists(lib_path):
                try:
                    return ctypes.CDLL(
                        lib_path, winmode=ctypes.RTLD_GLOBAL if os.name == "nt" else 0
                    )
                except OSError:
                    pass

        return None

    def execute_layerwise(self, input_ids: Tensor, layers: List[Any]) -> Optional[Tensor]:
        """
        Execute model layer-by-layer.

        Args:
            input_ids: Input tensor
            layers: List of layer configurations

        Returns:
            Output tensor (logits)
        """
        if not self._handle or not self._lib:
            return None

        # Create array of layer pointers
        LayerArray = ctypes.c_void_p * len(layers)
        layer_array = LayerArray()

        for i, layer in enumerate(layers):
            if hasattr(layer, "_handle") and layer._handle:
                layer_array[i] = layer._handle
            else:
                layer_array[i] = 0

        handle = self._lib.layerwise_executor_execute_layerwise(
            self._handle,
            ctypes.c_void_p(input_ids.handle) if input_ids.handle else ctypes.c_void_p(0),
            layer_array,
            len(layers),
        )

        if handle:
            return Tensor.from_handle(handle)
        return None

    def get_stats(self) -> ExecutorStats:
        """Get executor statistics."""
        if not self._handle or not self._lib:
            return ExecutorStats()

        class ExecutorStatsStruct(ctypes.Structure):
            _fields_ = [
                ("total_layers_executed", ctypes.c_size_t),
                ("cache_hits", ctypes.c_size_t),
                ("cache_misses", ctypes.c_size_t),
                ("disk_loads", ctypes.c_size_t),
                ("disk_saves", ctypes.c_size_t),
                ("current_cached_layers", ctypes.c_size_t),
                ("total_memory_bytes", ctypes.c_size_t),
                ("avg_layer_time_ms", ctypes.c_double),
            ]

        self._lib.layerwise_executor_get_stats.argtypes = [ctypes.c_void_p]
        self._lib.layerwise_executor_get_stats.restype = ExecutorStatsStruct

        stats = self._lib.layerwise_executor_get_stats(self._handle)

        return ExecutorStats(
            total_layers_executed=stats.total_layers_executed,
            cache_hits=stats.cache_hits,
            cache_misses=stats.cache_misses,
            disk_loads=stats.disk_loads,
            disk_saves=stats.disk_saves,
            current_cached_layers=stats.current_cached_layers,
            total_memory_bytes=stats.total_memory_bytes,
            avg_layer_time_ms=stats.avg_layer_time_ms,
        )

    def __del__(self):
        """Cleanup."""
        if self._handle and self._lib:
            self._lib.layerwise_executor_destroy(self._handle)


# ============================================================================
# DYNAMIC MEMORY MANAGER
# ============================================================================


class DynamicMemoryManager:
    """
    Dynamic Memory Manager with pressure monitoring.

    Monitors memory usage and provides automatic management
    under pressure.

    Example:
        >>> mem_mgr = DynamicMemoryManager(max_ram_mb=8192, max_gpu_mb=4096)
        >>>
        >>> # Check pressure
        >>> pressure = mem_mgr.check_pressure()
        >>> if pressure == MemoryPressure.CRITICAL:
        ...     mem_mgr.free_low_priority()
        >>>
        >>> # Allocate tensor with priority
        >>> tensor = mem_mgr.allocate_tensor([1, 768], priority=AllocationPriority.HIGH)
        >>>
        >>> # Get stats
        >>> stats = mem_mgr.get_stats()
        >>> print(f"RAM usage: {stats.ram_usage_percent:.1f}%")
    """

    def __init__(self, max_ram_mb: int = 8192, max_gpu_mb: int = 4096):
        """
        Initialize memory manager.

        Args:
            max_ram_mb: Maximum RAM in MB
            max_gpu_mb: Maximum GPU memory in MB
        """
        self._lib = self._load_library("memory_manager")
        self._handle = None

        if self._lib:
            self._lib.memory_manager_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
            self._lib.memory_manager_create.restype = ctypes.c_void_p

            self._lib.memory_manager_destroy.argtypes = [ctypes.c_void_p]
            self._lib.memory_manager_destroy.restype = None

            self._lib.memory_manager_check_pressure.argtypes = [ctypes.c_void_p]
            self._lib.memory_manager_check_pressure.restype = ctypes.c_int

            self._lib.memory_manager_allocate_tensor.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self._lib.memory_manager_allocate_tensor.restype = ctypes.c_void_p

            self._handle = self._lib.memory_manager_create(
                max_ram_mb * 1024 * 1024, max_gpu_mb * 1024 * 1024
            )

    def _load_library(self, name: str):
        """Load C++ library."""
        if os.name == "nt":
            lib_name = f"{name}.dll"
        else:
            lib_name = f"lib{name}.so"

        lib_paths = [
            os.path.join(os.path.dirname(__file__), lib_name),
            lib_name,
        ]

        for lib_path in lib_paths:
            if os.path.exists(lib_path):
                try:
                    return ctypes.CDLL(
                        lib_path, winmode=ctypes.RTLD_GLOBAL if os.name == "nt" else 0
                    )
                except OSError:
                    pass

        return None

    def check_pressure(self) -> MemoryPressure:
        """
        Check memory pressure.

        Returns:
            Current memory pressure level
        """
        if not self._handle or not self._lib:
            return MemoryPressure.NORMAL

        pressure_level = self._lib.memory_manager_check_pressure(self._handle)
        return MemoryPressure(pressure_level)

    def allocate_tensor(
        self,
        shape: List[int],
        priority: AllocationPriority = AllocationPriority.NORMAL,
        device_id: int = -1,
    ) -> Optional[Tensor]:
        """
        Allocate tensor with priority.

        Args:
            shape: Tensor shape
            priority: Allocation priority
            device_id: -1 for CPU, >= 0 for GPU

        Returns:
            Allocated tensor or None if failed
        """
        if not self._handle or not self._lib:
            return None

        # Create shape array
        IntArray = ctypes.c_int * len(shape)
        shape_array = IntArray(*shape)

        handle = self._lib.memory_manager_allocate_tensor(
            self._handle, shape_array, len(shape), int(priority), device_id
        )

        if handle:
            return Tensor(shape, device_id, handle)
        return None

    def free_tensor(self, tensor: Tensor) -> bool:
        """
        Free tensor.

        Args:
            tensor: Tensor to free

        Returns:
            True if successful
        """
        if not self._handle or not self._lib:
            return False

        self._lib.memory_manager_free_tensor.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._lib.memory_manager_free_tensor.restype = ctypes.c_int

        result = self._lib.memory_manager_free_tensor(
            self._handle, ctypes.c_void_p(tensor.handle) if tensor.handle else ctypes.c_void_p(0)
        )
        return result == 0

    def set_memory_limits(self, max_ram_mb: int, max_gpu_mb: int):
        """Set memory limits."""
        if self._handle and self._lib:
            self._lib.memory_manager_set_limits.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            self._lib.memory_manager_set_limits(
                self._handle, max_ram_mb * 1024 * 1024, max_gpu_mb * 1024 * 1024
            )

    def get_stats(self) -> MemoryStats:
        """Get memory statistics."""
        if not self._handle or not self._lib:
            return MemoryStats()

        class MemoryStatsStruct(ctypes.Structure):
            _fields_ = [
                ("ram_used", ctypes.c_size_t),
                ("ram_max", ctypes.c_size_t),
                ("ram_total", ctypes.c_size_t),
                ("ram_available", ctypes.c_size_t),
                ("ram_usage_percent", ctypes.c_double),
                ("gpu_used", ctypes.c_size_t),
                ("gpu_max", ctypes.c_size_t),
                ("gpu_total", ctypes.c_size_t),
                ("gpu_usage_percent", ctypes.c_double),
                ("total_allocations", ctypes.c_size_t),
                ("active_allocations", ctypes.c_size_t),
                ("total_frees", ctypes.c_size_t),
                ("evictions", ctypes.c_size_t),
                ("current_pressure", ctypes.c_int),
                ("peak_ram_usage", ctypes.c_size_t),
                ("peak_gpu_usage", ctypes.c_size_t),
            ]

        self._lib.memory_manager_get_stats.argtypes = [ctypes.c_void_p]
        self._lib.memory_manager_get_stats.restype = MemoryStatsStruct

        stats = self._lib.memory_manager_get_stats(self._handle)

        return MemoryStats(
            ram_used=stats.ram_used,
            ram_max=stats.ram_max,
            ram_total=stats.ram_total,
            ram_available=stats.ram_available,
            ram_usage_percent=stats.ram_usage_percent,
            gpu_used=stats.gpu_used,
            gpu_max=stats.gpu_max,
            gpu_total=stats.gpu_total,
            gpu_usage_percent=stats.gpu_usage_percent,
            total_allocations=stats.total_allocations,
            active_allocations=stats.active_allocations,
            total_frees=stats.total_frees,
            evictions=stats.evictions,
            current_pressure=stats.current_pressure,
            peak_ram_usage=stats.peak_ram_usage,
            peak_gpu_usage=stats.peak_gpu_usage,
        )

    def free_low_priority(self, target_bytes: int = 0) -> int:
        """
        Free low priority tensors.

        Args:
            target_bytes: Bytes to free (0 = free as much as possible)

        Returns:
            Number of tensors freed
        """
        if not self._handle or not self._lib:
            return 0

        self._lib.memory_manager_free_low_priority.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._lib.memory_manager_free_low_priority.restype = ctypes.c_size_t

        return self._lib.memory_manager_free_low_priority(self._handle, target_bytes)

    def lock_tensor(self, tensor: Tensor) -> bool:
        """Lock tensor (prevent automatic freeing)."""
        if not self._handle or not self._lib:
            return False

        self._lib.memory_manager_lock_tensor.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._lib.memory_manager_lock_tensor.restype = ctypes.c_int

        result = self._lib.memory_manager_lock_tensor(
            self._handle, ctypes.c_void_p(tensor.handle) if tensor.handle else ctypes.c_void_p(0)
        )
        return result == 0

    def unlock_tensor(self, tensor: Tensor) -> bool:
        """Unlock tensor."""
        if not self._handle or not self._lib:
            return False

        self._lib.memory_manager_unlock_tensor.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._lib.memory_manager_unlock_tensor.restype = ctypes.c_int

        result = self._lib.memory_manager_unlock_tensor(
            self._handle, ctypes.c_void_p(tensor.handle) if tensor.handle else ctypes.c_void_p(0)
        )
        return result == 0

    def get_ram_usage(self) -> int:
        """Get current RAM usage in bytes."""
        if not self._handle or not self._lib:
            return 0

        self._lib.memory_manager_get_ram_usage.argtypes = [ctypes.c_void_p]
        self._lib.memory_manager_get_ram_usage.restype = ctypes.c_size_t

        return self._lib.memory_manager_get_ram_usage(self._handle)

    def get_gpu_usage(self) -> int:
        """Get current GPU usage in bytes."""
        if not self._handle or not self._lib:
            return 0

        self._lib.memory_manager_get_gpu_usage.argtypes = [ctypes.c_void_p]
        self._lib.memory_manager_get_gpu_usage.restype = ctypes.c_size_t

        return self._lib.memory_manager_get_gpu_usage(self._handle)

    def get_allocation_count(self) -> int:
        """Get number of active allocations."""
        if not self._handle or not self._lib:
            return 0

        self._lib.memory_manager_get_allocation_count.argtypes = [ctypes.c_void_p]
        self._lib.memory_manager_get_allocation_count.restype = ctypes.c_size_t

        return self._lib.memory_manager_get_allocation_count(self._handle)

    def clear(self):
        """Clear all allocations."""
        if self._handle and self._lib:
            self._lib.memory_manager_clear.argtypes = [ctypes.c_void_p]
            self._lib.memory_manager_clear(self._handle)

    def __del__(self):
        """Cleanup."""
        if self._handle and self._lib:
            self._lib.memory_manager_destroy(self._handle)


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def get_system_ram() -> tuple:
    """
    Get system RAM info.

    Returns:
        Tuple of (total_bytes, available_bytes)
    """
    if os.name == "nt":
        import ctypes.wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.wintypes.DWORD),
                ("dwMemoryLoad", ctypes.wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)

        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (status.ullTotalPhys, status.ullAvailPhys)

    return (0, 0)


# ============================================================================
# __all__
# ============================================================================

__all__ = [
    # Enums
    "MemoryPressure",
    "AllocationPriority",
    # Data classes
    "OffloadStats",
    "CheckpointStats",
    "ExecutorStats",
    "MemoryStats",
    # Tensor
    "Tensor",
    # Managers
    "CpuOffloadManager",
    "ActivationCheckpoint",
    "LayerwiseExecutor",
    "DynamicMemoryManager",
    # Convenience
    "get_system_ram",
]
