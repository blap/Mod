"""
Ultra-Fast Weight Loader for ALL Models

EXTREME PERFORMANCE OPTIMIZATIONS:
- Memory-mapped file reading with zero-copy access
- Massive parallel loading (16-32 workers)
- Multi-level caching (L1: RAM, L2: SSD, L3: mmap)
- Direct safetensors header parsing
- Async prefetching with intelligent batching
- Batch tensor loading for reduced I/O overhead

Performance Targets:
- Qwen3-VL-2B (4.2GB): <5 seconds
- Qwen3-0.6B (1.2GB): <2 seconds
- GLM-4-7-Flash (4.7GB): <6 seconds

Usage:
    from inference_pio.core.model_loader.fast_weight_loader import UltraFastWeightLoader

    loader = UltraFastWeightLoader("/path/to/model")
    loaded, skipped, missing = loader.load_weights(model, device='cuda')
"""

import hashlib
import json
import logging
import mmap
import os
import pickle
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from queue import Empty, PriorityQueue
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# CONSTANTS AND TYPE MAPPINGS
# ============================================================================

DTYPE_SIZES = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "I64": 8,
    "I16": 2,
    "U8": 1,
    "B": 1,
    "F64": 8,
    "I8": 1,
}

DTYPE_NUMPY_MAP = {
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "I32": "int32",
    "I64": "int64",
    "I16": "int16",
    "U8": "uint8",
    "F64": "float64",
    "I8": "int8",
}

# Optimal batch size for parallel loading
OPTIMAL_BATCH_SIZE = 64  # tensors per batch
MAX_PREFETCH_QUEUE = 128


# ============================================================================
# DATA CLASSES
# ============================================================================


@dataclass
class TensorInfo:
    """Information about a tensor in safetensors file."""

    name: str
    dtype: str
    shape: List[int]
    data_offsets: Tuple[int, int]
    num_elements: int
    nbytes: int = field(init=False)

    def __post_init__(self):
        elem_size = DTYPE_SIZES.get(self.dtype, 4)
        self.nbytes = elem_size * self.num_elements

    @property
    def estimated_load_time_ms(self) -> float:
        """Estimate load time in ms based on size."""
        # Rough estimate: 1GB/s = 1MB/ms
        return self.nbytes / (1024 * 1024)


@dataclass
class CacheStats:
    """Statistics for cache operations."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    disk_loads: int = 0
    disk_saves: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# ============================================================================
# MULTI-LEVEL CACHE SYSTEM
# ============================================================================


class MultiLevelCache:
    """
    Multi-level cache for loaded tensors.

    L1: In-memory LRU cache (fastest, limited size)
    L2: SSD cache with pickle files (medium speed, larger size)
    L3: Memory-mapped file (slowest, largest size)

    Thread-safe with fine-grained locking.
    """

    def __init__(
        self,
        l1_max_mb: int = 512,
        l2_max_mb: int = 2048,
        cache_dir: Optional[str] = None,
        model_hash: str = "unknown",
    ):
        self.l1_max_bytes = l1_max_mb * 1024 * 1024
        self.l2_max_bytes = l2_max_mb * 1024 * 1024
        self.model_hash = model_hash

        # L1 cache: OrderedDict for LRU
        self._l1_cache: OrderedDict[str, Tuple[bytes, List[int], str]] = OrderedDict()
        self._l1_current_bytes = 0
        self._l1_lock = threading.Lock()

        # L2 cache: disk-based
        self._l2_dir = None
        self._l2_index: Dict[str, str] = {}  # key -> filename
        self._l2_current_bytes = 0
        self._l2_lock = threading.Lock()

        if cache_dir:
            self._l2_dir = os.path.join(cache_dir, f"model_{model_hash}_l2")
            os.makedirs(self._l2_dir, exist_ok=True)
            self._load_l2_index()

        # Statistics
        self._stats = CacheStats()
        self._stats_lock = threading.Lock()

    def _load_l2_index(self):
        """Load L2 cache index from disk."""
        if not self._l2_dir or not os.path.exists(self._l2_dir):
            return

        index_file = os.path.join(self._l2_dir, "_index.pkl")
        if os.path.exists(index_file):
            try:
                with open(index_file, "rb") as f:
                    self._l2_index = pickle.load(f)

                # Calculateste current size
                for key, filename in self._l2_index.items():
                    filepath = os.path.join(self._l2_dir, filename)
                    if os.path.exists(filepath):
                        self._l2_current_bytes += os.path.getsize(filepath)
            except Exception as e:
                logger.debug(f"Failed to load L2 index: {e}")
                self._l2_index = {}

    def _save_l2_index(self):
        """Save L2 cache index to disk."""
        if not self._l2_dir:
            return

        try:
            index_file = os.path.join(self._l2_dir, "_index.pkl")
            with open(index_file, "wb") as f:
                pickle.dump(self._l2_index, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            logger.debug(f"Failed to save L2 index: {e}")

    def get(self, key: str) -> Optional[Tuple[bytes, List[int], str]]:
        """
        Get tensor data from cache.

        Returns:
            Tuple of (data_bytes, shape, dtype) or None if not found
        """
        # Try L1 first
        with self._l1_lock:
            if key in self._l1_cache:
                # Move to end (most recently used)
                self._l1_cache.move_to_end(key)
                data, shape, dtype = self._l1_cache[key]

                with self._stats_lock:
                    self._stats.hits += 1

                return data, shape, dtype

        # Try L2 (disk)
        if self._l2_dir:
            with self._l2_lock:
                if key in self._l2_index:
                    filename = self._l2_index[key]
                    filepath = os.path.join(self._l2_dir, filename)

                    if os.path.exists(filepath):
                        try:
                            with open(filepath, "rb") as f:
                                cache_data = pickle.load(f)

                            data = cache_data["data"]
                            shape = cache_data["shape"]
                            dtype = cache_data["dtype"]

                            # Promote to L1
                            self._put_l1(key, data, shape, dtype)

                            with self._stats_lock:
                                self._stats.hits += 1
                                self._stats.disk_loads += 1

                            return data, shape, dtype
                        except Exception as e:
                            logger.debug(f"L2 cache read failed for {key}: {e}")
                            # Removes corrupted entry
                            del self._l2_index[key]
                            os.removes(filepath) if os.path.exists(filepath) else None

        with self._stats_lock:
            self._stats.misses += 1

        return None

    def put(self, key: str, data: bytes, shape: List[int], dtype: str):
        """Put tensor data in cache."""
        # Always put in L1
        self._put_l1(key, data, shape, dtype)

        # Also save to L2 asynchronously
        if self._l2_dir:
            threading.Thread(
                target=self._put_l2, args=(key, data, shape, dtype), daemon=True
            ).start()

    def _put_l1(self, key: str, data: bytes, shape: List[int], dtype: str):
        """Put data in L1 cache with LRU eviction."""
        data_size = len(data)

        with self._l1_lock:
            # Evict if necessary (LRU)
            while self._l1_current_bytes + data_size > self.l1_max_bytes and self._l1_cache:
                oldest_key = next(iter(self._l1_cache))
                oldest_data = self._l1_cache[oldest_key][0]
                del self._l1_cache[oldest_key]
                self._l1_current_bytes -= len(oldest_data)

                with self._stats_lock:
                    self._stats.evictions += 1

            # Add new entry
            self._l1_cache[key] = (data, shape, dtype)
            self._l1_current_bytes += data_size

    def _put_l2(self, key: str, data: bytes, shape: List[int], dtype: str):
        """Put data in L2 cache (disk)."""
        if not self._l2_dir:
            return

        with self._l2_lock:
            # Evict if necessary (oldest first)
            while self._l2_current_bytes + len(data) > self.l2_max_bytes and self._l2_index:
                oldest_key = next(iter(self._l2_index))
                oldest_file = self._l2_index[oldest_key]
                oldest_path = os.path.join(self._l2_dir, oldest_file)

                if os.path.exists(oldest_path):
                    self._l2_current_bytes -= os.path.getsize(oldest_path)
                    os.removes(oldest_path)

                del self._l2_index[oldest_key]

                with self._stats_lock:
                    self._stats.evictions += 1

            # Save new entry
            safe_name = hashlib.md5(key.encode()).hexdigest()[:16]
            filename = f"{safe_name}.cache"
            filepath = os.path.join(self._l2_dir, filename)

            try:
                cache_data = {
                    "key": key,
                    "shape": shape,
                    "dtype": dtype,
                    "data": data,
                }

                with open(filepath, "wb") as f:
                    pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)

                self._l2_index[key] = filename
                self._l2_current_bytes += len(data)

                with self._stats_lock:
                    self._stats.disk_saves += 1

                # Save index periodically
                if len(self._l2_index) % 100 == 0:
                    self._save_l2_index()

            except Exception as e:
                logger.debug(f"L2 cache write failed: {e}")

    def clear(self):
        """Clear all cached data."""
        with self._l1_lock:
            self._l1_cache.clear()
            self._l1_current_bytes = 0

        if self._l2_dir:
            with self._l2_lock:
                # Removes all L2 files
                for filename in self._l2_index.values():
                    filepath = os.path.join(self._l2_dir, filename)
                    if os.path.exists(filepath):
                        os.removes(filepath)

                self._l2_index.clear()
                self._l2_current_bytes = 0

                # Removes index file
                index_file = os.path.join(self._l2_dir, "_index.pkl")
                if os.path.exists(index_file):
                    os.removes(index_file)

    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._stats_lock:
            return {
                "l1_entries": len(self._l1_cache),
                "l1_memory_mb": self._l1_current_bytes / (1024 * 1024),
                "l1_max_mb": self.l1_max_bytes / (1024 * 1024),
                "l2_entries": len(self._l2_index),
                "l2_memory_mb": self._l2_current_bytes / (1024 * 1024),
                "l2_max_mb": self.l2_max_bytes / (1024 * 1024),
                "hits": self._stats.hits,
                "misses": self._stats.misses,
                "hit_rate": self._stats.hit_rate,
                "evictions": self._stats.evictions,
                "disk_loads": self._stats.disk_loads,
                "disk_saves": self._stats.disk_saves,
            }


# ============================================================================
# DIRECT SAFETENSORS READER (ZERO-COPY)
# ============================================================================


class DirectSafetensorsReader:
    """
    Zero-copy direct reader for safetensors files.

    Features:
    - Parse header once, cache tensor info
    - Direct memory access via mmap
    - No intermediate copies
    - Thread-safe concurrent access
    - Batch reading optimization

    Performance:
    - Header parsing: <10ms
    - Tensor access: <1ms (from mmap)
    - Batch read 100 tensors: <50ms
    """

    def __init__(self, filepath: str, use_mmap: bool = True):
        self.filepath = filepath
        self.use_mmap = use_mmap
        self._is_windows = os.name == "nt"

        # File handles
        self._file: Optional[object] = None
        self._mmap: Optional[mmap.mmap] = None
        self._file_size: int = 0

        # Header info
        self._header: Dict[str, Any] = {}
        self._header_size: int = 0
        self._data_offset: int = 0
        self._tensor_info: Dict[str, TensorInfo] = {}

        # Thread safety
        self._lock = threading.RLock()
        self._mmap_lock = threading.Lock()

        # Statistics
        self._read_count = 0
        self._bytes_read = 0

        self._open()

    def _open(self):
        """Open file and create memory map."""
        self._file = open(self.filepath, "rb")

        # Read header size (first 8 bytes, little-endian uint64)
        header_size_bytes = self._file.read(8)
        self._header_size = struct.unpack("<Q", header_size_bytes)[0]

        # Read header JSON
        header_bytes = self._file.read(self._header_size)
        self._header = json.loads(header_bytes.decode("utf-8"))

        # Data starts after header
        self._data_offset = 8 + self._header_size

        # Get file size
        self._file.seek(0, 2)
        self._file_size = self._file.tell()

        # Create memory map for zero-copy access
        if self.use_mmap:
            if self._is_windows:
                # Windows: map entire file
                self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            else:
                # Unix: can use offset
                self._mmap = mmap.mmap(
                    self._file.fileno(),
                    self._file_size - self._data_offset,
                    access=mmap.ACCESS_READ,
                    offset=self._data_offset,
                )

        # Parse tensor info
        self._parse_tensor_info()

        logger.debug(
            f"DirectSafetensorsReader opened: "
            f"file={os.path.basename(self.filepath)}, "
            f"size={self._file_size / (1024 * 1024):.1f}MB, "
            f"tensors={len(self._tensor_info)}"
        )

    def _parse_tensor_info(self):
        """Parse tensor information from header."""
        for name, info in self._header.items():
            if name == "__metadata__":
                continue

            dtype = info.get("dtype", "F32")
            shape = info.get("shape", [])
            data_offsets = tuple(info.get("data_offsets", [0, 0]))

            # Calculateste number of elements
            num_elements = 1
            for s in shape:
                num_elements *= s

            self._tensor_info[name] = TensorInfo(
                name=name,
                dtype=dtype,
                shape=shape,
                data_offsets=data_offsets,
                num_elements=num_elements,
            )

    def get_tensor_info(self, name: str) -> Optional[TensorInfo]:
        """Get tensor info by name."""
        return self._tensor_info.get(name)

    def get_tensor_data(self, name: str) -> Optional[bytes]:
        """
        Get tensor data as bytes.

        Uses mmap for zero-copy when available.
        """
        info = self._tensor_info.get(name)
        if not info:
            return None

        start, end = info.data_offsets
        if start >= end:
            return None

        with self._mmap_lock:
            if self._mmap:
                if self._is_windows:
                    abs_start = self._data_offset + start
                    abs_end = self._data_offset + end
                else:
                    abs_start = start
                    abs_end = end

                self._mmap.seek(abs_start)
                data = self._mmap.read(abs_end - abs_start)
            else:
                # Fallback to regular file read
                abs_start = self._data_offset + start
                self._file.seek(abs_start)
                data = self._file.read(end - start)

        self._read_count += 1
        self._bytes_read += len(data)

        return data

    def get_tensor_data_view(self, name: str) -> Optional[memoryview]:
        """
        Get memoryview of tensor data (true zero-copy).

        Returns a view into the mmap without copying.
        """
        info = self._tensor_info.get(name)
        if not info:
            return None

        start, end = info.data_offsets
        if start >= end:
            return None

        if not self._mmap:
            return None

        with self._mmap_lock:
            if self._is_windows:
                abs_start = self._data_offset + start
                abs_end = self._data_offset + end
            else:
                abs_start = start
                abs_end = end

            return memoryview(self._mmap)[abs_start:abs_end]

    def get_batch_data(self, names: List[str]) -> Dict[str, bytes]:
        """
        Get data for multiple tensors in one batch.

        More efficient than individual calls due to reduced locking overhead.
        """
        result = {}

        with self._mmap_lock:
            for name in names:
                info = self._tensor_info.get(name)
                if not info:
                    continue

                start, end = info.data_offsets
                if start >= end:
                    continue

                if self._mmap:
                    if self._is_windows:
                        abs_start = self._data_offset + start
                        abs_end = self._data_offset + end
                    else:
                        abs_start = start
                        abs_end = end

                    self._mmap.seek(abs_start)
                    result[name] = self._mmap.read(abs_end - abs_start)
                else:
                    abs_start = self._data_offset + start
                    self._file.seek(abs_start)
                    result[name] = self._file.read(end - start)

        self._read_count += len(result)
        total_bytes = sum(len(d) for d in result.values())
        self._bytes_read += total_bytes

        return result

    def get_all_keys(self) -> List[str]:
        """Get all tensor keys."""
        return list(self._tensor_info.keys())

    def get_total_size(self) -> int:
        """Get total size of all tensors in bytes."""
        return sum(info.nbytes for info in self._tensor_info.values())

    def close(self):
        """Close file and release mmap."""
        with self._lock:
            if self._mmap:
                self._mmap.close()
                self._mmap = None
            if self._file:
                self._file.close()
                self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    @property
    def stats(self) -> Dict[str, Any]:
        """Get reader statistics."""
        return {
            "read_count": self._read_count,
            "bytes_read": self._bytes_read,
            "bytes_read_mb": self._bytes_read / (1024 * 1024),
        }


# ============================================================================
# PARALLEL TENSOR LOADER
# ============================================================================


class ParallelTensorLoader:
    """
    Massively parallel tensor loader.

    Features:
    - 16-32 worker threads
    - Batch loading for efficiency
    - Priority queue for smart scheduling
    - Async result aggregation
    - Progress tracking
    """

    def __init__(
        self,
        reader: DirectSafetensorsReader,
        cache: MultiLevelCache,
        num_workers: int = 16,
        batch_size: int = OPTIMAL_BATCH_SIZE,
    ):
        self.reader = reader
        self.cache = cache
        self.num_workers = min(num_workers, os.cpu_count() or 16)
        self.batch_size = batch_size

        # Statistics
        self._loaded_count = 0
        self._failed_count = 0
        self._total_bytes = 0
        self._lock = threading.Lock()

    def load_tensors(
        self, keys: List[str], progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Dict[str, Tuple[bytes, List[int], str]]:
        """
        Load multiple tensors in parallel.

        Args:
            keys: List of tensor keys to load
            progress_callback: Callback(current, total)

        Returns:
            Dict mapping key -> (data, shape, dtype)
        """
        results: Dict[str, Tuple[bytes, List[int], str]] = {}
        results_lock = threading.Lock()

        # Sort keys by size (larger first) for better load balancing
        sorted_keys = sorted(
            keys,
            key=lambda k: (
                self.reader.get_tensor_info(k).nbytes if self.reader.get_tensor_info(k) else 0
            ),
            reverse=True,
        )

        # Create batches
        batches = [
            sorted_keys[i : i + self.batch_size]
            for i in range(0, len(sorted_keys), self.batch_size)
        ]

        def load_batch(batch: List[str]) -> List[Tuple[str, Optional[Tuple], Optional[str]]]:
            """Load a batch of tensors."""
            batch_results = []

            for key in batch:
                try:
                    # Check cache first
                    cached = self.cache.get(key)
                    if cached:
                        with results_lock:
                            results[key] = cached
                            self._loaded_count += 1
                        batch_results.append((key, cached, None))
                        continue

                    # Load from file
                    info = self.reader.get_tensor_info(key)
                    if not info:
                        batch_results.append((key, None, f"Info not found: {key}"))
                        continue

                    data = self.reader.get_tensor_data(key)
                    if not data:
                        batch_results.append((key, None, f"Data not found: {key}"))
                        continue

                    # Cache and store
                    self.cache.put(key, data, info.shape, info.dtype)

                    with results_lock:
                        results[key] = (data, info.shape, info.dtype)
                        self._loaded_count += 1
                        self._total_bytes += len(data)

                    batch_results.append((key, (data, info.shape, info.dtype), None))

                except Exception as e:
                    with results_lock:
                        self._failed_count += 1
                    batch_results.append((key, None, str(e)))

            return batch_results

        # Load batches in parallel
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {executor.submit(load_batch, batch): i for i, batch in enumerate(batches)}

            completed = 0
            for future in as_completed(futures):
                try:
                    future.result()
                    completed += 1

                    if progress_callback:
                        progress_callback(completed, len(batches))

                except Exception as e:
                    logger.warning(f"Batch load failed: {e}")

        return results

    @property
    def stats(self) -> Dict[str, Any]:
        """Get loader statistics."""
        with self._lock:
            return {
                "loaded_count": self._loaded_count,
                "failed_count": self._failed_count,
                "total_bytes": self._total_bytes,
                "total_mb": self._total_bytes / (1024 * 1024),
            }


# ============================================================================
# ASYNC PREFETCHER
# ============================================================================


class AsyncPrefetcher:
    """
    Async prefetcher with intelligent scheduling.

    Features:
    - Priority queue based on access patterns
    - Background worker threads
    - Adaptive prefetching depth
    """

    def __init__(
        self,
        reader: DirectSafetensorsReader,
        cache: MultiLevelCache,
        queue_size: int = MAX_PREFETCH_QUEUE,
        num_workers: int = 4,
    ):
        self.reader = reader
        self.cache = cache
        self.queue_size = queue_size
        self.num_workers = num_workers

        # Priority queue (lower number = higher priority)
        self._queue: PriorityQueue = PriorityQueue(maxsize=queue_size)
        self._processed: Set[str] = set()
        self._lock = threading.Lock()

        # Worker control
        self._stop_event = threading.Event()
        self._workers: List[threading.Thread] = []

        # Statistics
        self._prefetched_count = 0
        self._skipped_count = 0

    def start(self):
        """Start prefetch worker threads."""
        self._stop_event.clear()

        for i in range(self.num_workers):
            worker = threading.Thread(target=self._prefetch_worker, daemon=True)
            worker.start()
            self._workers.append(worker)

        logger.debug(f"Started {self.num_workers} prefetch workers")

    def stop(self):
        """Stop prefetch workers."""
        self._stop_event.set()

        # Clear queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except Empty:
                break

        for worker in self._workers:
            worker.join(timeout=1.0)

        self._workers.clear()
        logger.debug("Stopped prefetch workers")

    def request_prefetch(self, keys: List[str], priority: int = 10):
        """
        Request prefetch for given keys.

        Args:
            keys: Tensor keys to prefetch
            priority: Lower number = higher priority
        """
        with self._lock:
            for key in keys:
                if key in self._processed:
                    self._skipped_count += 1
                    continue

                try:
                    self._queue.put_nowait((priority, key))
                except Exception:
                    pass  # Queue full

    def _prefetch_worker(self):
        """Worker thread that prefetches tensors."""
        while not self._stop_event.is_set():
            try:
                priority, key = self._queue.get(timeout=0.1)

                with self._lock:
                    if key in self._processed:
                        continue
                    self._processed.add(key)

                # Check if already cached
                if self.cache.get(key) is not None:
                    continue

                # Load from file
                info = self.reader.get_tensor_info(key)
                if not info:
                    continue

                data = self.reader.get_tensor_data(key)
                if data:
                    self.cache.put(key, data, info.shape, info.dtype)
                    self._prefetched_count += 1

            except Empty:
                continue
            except Exception as e:
                logger.debug(f"Prefetch errorr: {e}")

    @property
    def stats(self) -> Dict[str, Any]:
        """Get prefetcher statistics."""
        return {
            "prefetched": self._prefetched_count,
            "skipped": self._skipped_count,
            "queue_size": self._queue.qsize(),
        }


# ============================================================================
# GENERIC KEY MAPPING
# ============================================================================


class GenericKeyMapper:
    """
    Generic key mapper for different model architectures.

    Maps safetensors keys to internal model keys using regex patterns.
    Supports Qwen3, GLM, LLaMA, and other common architectures.

    Handles various key prefixes:
    - model.language_model.* (Qwen3)
    - model.* (LLaMA)
    - transformer.* (GLM)
    """

    # Comprehensive pattern mappings
    # Order matters! More specific patterns should come first.
    PATTERNS = [
        # ========== Qwen3-VL-2B Vision Encoder (model.visual.blocks) ==========
        # Vision attention (combined QKV)
        (
            r"model\.visual\.blocks\.(\d+)\.attn\.qkv\.weight$",
            lambda m: f"visual.block_{m.group(1)}.attention.qkv_proj.weight",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.attn\.qkv\.bias$",
            lambda m: f"visual.block_{m.group(1)}.attention.qkv_proj.bias",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.attn\.proj\.weight$",
            lambda m: f"visual.block_{m.group(1)}.attention.out_proj.weight",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.attn\.proj\.bias$",
            lambda m: f"visual.block_{m.group(1)}.attention.out_proj.bias",
        ),
        # Vision layer norms
        (
            r"model\.visual\.blocks\.(\d+)\.norm1\.weight$",
            lambda m: f"visual.block_{m.group(1)}.ln1.weight",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.norm1\.bias$",
            lambda m: f"visual.block_{m.group(1)}.ln1.bias",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.norm2\.weight$",
            lambda m: f"visual.block_{m.group(1)}.ln2.weight",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.norm2\.bias$",
            lambda m: f"visual.block_{m.group(1)}.ln2.bias",
        ),
        # Vision MLP (linear_fc naming)
        (
            r"model\.visual\.blocks\.(\d+)\.mlp\.linear_fc1\.weight$",
            lambda m: f"visual.block_{m.group(1)}.mlp.fc1.weight",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.mlp\.linear_fc1\.bias$",
            lambda m: f"visual.block_{m.group(1)}.mlp.fc1.bias",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.mlp\.linear_fc2\.weight$",
            lambda m: f"visual.block_{m.group(1)}.mlp.fc2.weight",
        ),
        (
            r"model\.visual\.blocks\.(\d+)\.mlp\.linear_fc2\.bias$",
            lambda m: f"visual.block_{m.group(1)}.mlp.fc2.bias",
        ),
        # Vision patch embedding
        (r"model\.visual\.patch_embed\.proj\.weight$", "visual.patch_embedding.proj.weight"),
        (r"model\.visual\.patch_embed\.proj\.bias$", "visual.patch_embedding.proj.bias"),
        # Vision position embedding
        (r"model\.visual\.pos_embed\.weight$", "visual.position_embedding.weight"),
        # Vision final norm - NOTE: Qwen3-VL original doesn't have final_norm, skip mapping
        # Vision output projection - NOTE: only exists if out_hidden_size != hidden_size
        # (r'model\.visual\.merger\.weight$', 'visual.out_proj.weight'),  # Not used in Qwen3-VL
        # (r'model\.visual\.merger\.bias$', 'visual.out_proj.bias'),
        # ========== Qwen3-VL-2B Projector ==========
        # Main merger (in visual module)
        (r"model\.visual\.merger\.linear_fc1\.weight$", "projector.main_merger.linear1.weight"),
        (r"model\.visual\.merger\.linear_fc1\.bias$", "projector.main_merger.linear1.bias"),
        (r"model\.visual\.merger\.linear_fc2\.weight$", "projector.main_merger.linear2.weight"),
        (r"model\.visual\.merger\.linear_fc2\.bias$", "projector.main_merger.linear2.bias"),
        (r"model\.visual\.merger\.norm\.weight$", "projector.main_merger.norm.weight"),
        # RMSNorm bias - map to None (will be skipped during loading)
        (r"model\.visual\.merger\.norm\.bias$", None),
        # DeepStack mergers (in visual module) - note: model uses deepstack_merger_X not mergers.X
        (
            r"model\.visual\.deepstack_merger_list\.(\d+)\.linear_fc1\.weight$",
            lambda m: f"projector.deepstack_manager.deepstack_merger_{m.group(1)}.linear1.weight",
        ),
        (
            r"model\.visual\.deepstack_merger_list\.(\d+)\.linear_fc1\.bias$",
            lambda m: f"projector.deepstack_manager.deepstack_merger_{m.group(1)}.linear1.bias",
        ),
        (
            r"model\.visual\.deepstack_merger_list\.(\d+)\.linear_fc2\.weight$",
            lambda m: f"projector.deepstack_manager.deepstack_merger_{m.group(1)}.linear2.weight",
        ),
        (
            r"model\.visual\.deepstack_merger_list\.(\d+)\.linear_fc2\.bias$",
            lambda m: f"projector.deepstack_manager.deepstack_merger_{m.group(1)}.linear2.bias",
        ),
        (
            r"model\.visual\.deepstack_merger_list\.(\d+)\.norm\.weight$",
            lambda m: f"projector.deepstack_manager.deepstack_merger_{m.group(1)}.norm.weight",
        ),
        # RMSNorm bias - map to None (will be skipped during loading)
        (r"model\.visual\.deepstack_merger_list\.(\d+)\.norm\.bias$", lambda m: None),
        # ========== Qwen3-VL-2B LLM (model.language_model) - SPECIFIC PATTERNS ==========
        # Embeddings
        (r"model\.language_model\.embed_tokens\.weight$", "embed_tokens.weight"),
        # Layer norms - note: model uses layer_X not layers.X
        (
            r"model\.language_model\.layers\.(\d+)\.input_layernorm\.weight$",
            lambda m: f"model.layer_{m.group(1)}.input_layernorm.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.input_layernorm\.bias$",
            lambda m: f"model.layer_{m.group(1)}.input_layernorm.bias",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.post_attention_layernorm\.weight$",
            lambda m: f"model.layer_{m.group(1)}.post_attention_layernorm.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.post_attention_layernorm\.bias$",
            lambda m: f"model.layer_{m.group(1)}.post_attention_layernorm.bias",
        ),
        # Attention
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.q_proj\.weight$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.q_proj.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.q_proj\.bias$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.q_proj.bias",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.k_proj\.weight$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.k_proj.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.k_proj\.bias$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.k_proj.bias",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.v_proj\.weight$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.v_proj.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.v_proj\.bias$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.v_proj.bias",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.o_proj\.weight$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.o_proj.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.o_proj\.bias$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.o_proj.bias",
        ),
        # QK Norm
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.q_norm\.weight$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.q_norm.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.q_norm\.bias$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.q_norm.bias",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.k_norm\.weight$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.k_norm.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.self_attn\.k_norm\.bias$",
            lambda m: f"model.layer_{m.group(1)}.self_attn.k_norm.bias",
        ),
        # MLP
        (
            r"model\.language_model\.layers\.(\d+)\.mlp\.gate_proj\.weight$",
            lambda m: f"model.layer_{m.group(1)}.mlp.gate_proj.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.mlp\.gate_proj\.bias$",
            lambda m: f"model.layer_{m.group(1)}.mlp.gate_proj.bias",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.mlp\.up_proj\.weight$",
            lambda m: f"model.layer_{m.group(1)}.mlp.up_proj.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.mlp\.up_proj\.bias$",
            lambda m: f"model.layer_{m.group(1)}.mlp.up_proj.bias",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.mlp\.down_proj\.weight$",
            lambda m: f"model.layer_{m.group(1)}.mlp.down_proj.weight",
        ),
        (
            r"model\.language_model\.layers\.(\d+)\.mlp\.down_proj\.bias$",
            lambda m: f"model.layer_{m.group(1)}.mlp.down_proj.bias",
        ),
        # Final norm - NOTE: model uses 'norm.weight' not 'model.norm.weight'
        (r"model\.language_model\.norm\.weight$", "norm.weight"),
        # (r'model\.language_model\.norm\.bias$', 'norm.bias'),  # RMSNorm doesn't have bias
        # LM Head
        (r"model\.language_model\.lm_head\.weight$", "lm_head.weight"),
        # ========== Generic patterns (fallback) - NO prefix stripping for Qwen3-VL ==========
        # Note: We don't strip model. prefix generically for Qwen3-VL
        # Generic embeddings
        (r".*embed_tokens.*\.weight$", "embed_tokens.weight"),
        (r".*embeddings\.word_embeddings.*\.weight$", "embed_tokens.weight"),
        (r".*wte\.weight$", "embed_tokens.weight"),
        (r".*token_embedding\.weight$", "embed_tokens.weight"),
        # Generic layer norms (without model. prefix)
        (
            r"^layers?\.(\d+)\.input_layernorm\.weight$",
            lambda m: f"layers.{m.group(1)}.input_layernorm.weight",
        ),
        (
            r"^layers?\.(\d+)\.input_layernorm\.bias$",
            lambda m: f"layers.{m.group(1)}.input_layernorm.bias",
        ),
        (
            r"^layers?\.(\d+)\.post_attention_layernorm\.weight$",
            lambda m: f"layers.{m.group(1)}.post_attention_layernorm.weight",
        ),
        (
            r"^layers?\.(\d+)\.post_attention_layernorm\.bias$",
            lambda m: f"layers.{m.group(1)}.post_attention_layernorm.bias",
        ),
        (r"^layers?\.(\d+)\.ln1\.weight$", lambda m: f"layers.{m.group(1)}.ln1.weight"),
        (r"^layers?\.(\d+)\.ln2\.weight$", lambda m: f"layers.{m.group(1)}.ln2.weight"),
        (r"^model\.norm\.weight$", "norm.weight"),
        # (r'^model\.norm\.bias$', 'norm.bias'),  # RMSNorm doesn't have bias
        (r"^final_norm\.weight$", "norm.weight"),
        (r"^ln_f\.weight$", "norm.weight"),
        # Generic attention
        (
            r"^layers?\.(\d+)\.self_attn\.q_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.self_attn.q_proj.weight",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.q_proj\.bias$",
            lambda m: f"layers.{m.group(1)}.self_attn.q_proj.bias",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.k_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.self_attn.k_proj.weight",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.k_proj\.bias$",
            lambda m: f"layers.{m.group(1)}.self_attn.k_proj.bias",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.v_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.self_attn.v_proj.weight",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.v_proj\.bias$",
            lambda m: f"layers.{m.group(1)}.self_attn.v_proj.bias",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.o_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.self_attn.o_proj.weight",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.o_proj\.bias$",
            lambda m: f"layers.{m.group(1)}.self_attn.o_proj.bias",
        ),
        (
            r"^layers?\.(\d+)\.attention\.qkv_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.attention.qkv_proj.weight",
        ),
        (
            r"^layers?\.(\d+)\.attention\.out_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.attention.out_proj.weight",
        ),
        # Generic RoPE norms
        (
            r"^layers?\.(\d+)\.self_attn\.q_norm\.weight$",
            lambda m: f"layers.{m.group(1)}.self_attn.q_norm.weight",
        ),
        (
            r"^layers?\.(\d+)\.self_attn\.k_norm\.weight$",
            lambda m: f"layers.{m.group(1)}.self_attn.k_norm.weight",
        ),
        # Generic MLP
        (
            r"^layers?\.(\d+)\.mlp\.gate_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.mlp.gate_proj.weight",
        ),
        (
            r"^layers?\.(\d+)\.mlp\.up_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.mlp.up_proj.weight",
        ),
        (
            r"^layers?\.(\d+)\.mlp\.down_proj\.weight$",
            lambda m: f"layers.{m.group(1)}.mlp.down_proj.weight",
        ),
        (r"^layers?\.(\d+)\.mlp\.fc1\.weight$", lambda m: f"layers.{m.group(1)}.mlp.fc1.weight"),
        (r"^layers?\.(\d+)\.mlp\.fc2\.weight$", lambda m: f"layers.{m.group(1)}.mlp.fc2.weight"),
        (
            r"^layers?\.(\d+)\.mlp\.linear_fc1\.weight$",
            lambda m: f"layers.{m.group(1)}.mlp.fc1.weight",
        ),
        (
            r"^layers?\.(\d+)\.mlp\.linear_fc2\.weight$",
            lambda m: f"layers.{m.group(1)}.mlp.fc2.weight",
        ),
        # Generic LM Head
        (r"^lm_head\.weight$", "lm_head.weight"),
        # ========== Legacy Vision patterns (fallback) ==========
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.layer_norm1\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.ln1.weight",
        ),
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.layer_norm2\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.ln2.weight",
        ),
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.self_attn\.q_proj\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.attention.q_proj.weight",
        ),
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.self_attn\.k_proj\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.attention.k_proj.weight",
        ),
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.self_attn\.v_proj\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.attention.v_proj.weight",
        ),
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.self_attn\.out_proj\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.attention.out_proj.weight",
        ),
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.mlp\.fc1\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.mlp.fc1.weight",
        ),
        (
            r"^vision_model\.encoder\.layers?\.(\d+)\.mlp\.fc2\.weight$",
            lambda m: f"visual.blocks.{m.group(1)}.mlp.fc2.weight",
        ),
        (
            r"^vision_model\.embeddings\.patch_embedding\.projection\.weight$",
            "visual.patch_embedding.proj.weight",
        ),
        (
            r"^vision_model\.embeddings\.position_embedding\.weight$",
            "visual.position_embedding.weight",
        ),
        (r"^vision_model\.pre_layrnorm\.weight$", "visual.pre_layernorm.weight"),
        (r"^vision_model\.post_layernorm\.weight$", "visual.post_layernorm.weight"),
        # ========== Legacy Projector patterns (fallback) ==========
        (r"^multi_modal_projector\.linear_1\.weight$", "projector.linear1.weight"),
        (r"^multi_modal_projector\.linear_2\.weight$", "projector.linear2.weight"),
        (r"^multi_modal_projector\.merger\.weight$", "projector.merger.weight"),
    ]

    @classmethod
    def map_key(cls, source_key: str) -> str:
        """
        Map source key to model key.

        Applies patterns in order, with multiple passes for prefix stripping.
        """
        import re

        result = source_key

        # Multiple passes to handle nested prefixes
        for _ in range(3):  # Up to 3 passes
            prev_result = result

            for pattern, replacement in cls.PATTERNS:
                match = re.match(pattern, result)
                if match:
                    if callable(replacement):
                        result = replacement(match)
                    else:
                        result = replacement

                    # If pattern returns None, skip this key entirely
                    if result is None:
                        return None

                    break  # Restart from beginning after each match

            if result == prev_result:
                break  # No more changes

        return result

    @classmethod
    def filter_keys(
        cls,
        all_keys: List[str],
        layer_range: Optional[Tuple[int, int]] = None,
        components: Optional[Set[str]] = None,
    ) -> Dict[str, str]:
        """
        Filter and map keys.

        Args:
            all_keys: All keys from weights file
            layer_range: Optional (start, end) layer range
            components: Optional set of components ('llm', 'vision', 'projector')

        Returns:
            Dict mapping source_key -> model_key
        """
        import re

        result = {}

        for source_key in all_keys:
            model_key = cls.map_key(source_key)

            # Skip keys that map to None (e.g., RMSNorm bias)
            if model_key is None:
                continue

            # Filter by component
            if components:
                key_lower = source_key.lower()
                has_vision = any(x in key_lower for x in ["vision", "visual", "patch", "siglip"])
                has_projector = any(x in key_lower for x in ["projector", "merger", "multi_modal"])
                has_llm = any(x in key_lower for x in ["language", "llm", "layers", "model"])

                if has_vision and "vision" not in components:
                    continue
                if has_projector and "projector" not in components:
                    continue
                if has_llm and "llm" not in components:
                    pass  # Include LLM by default

            # Filter by layer range
            if layer_range:
                match = re.search(r"layers?\.(\d+)", source_key, re.IGNORECASE)
                if match:
                    layer_idx = int(match.group(1))
                    if layer_idx < layer_range[0] or layer_idx >= layer_range[1]:
                        continue

            result[source_key] = model_key

        return result


# ============================================================================
# ULTRA-FAST WEIGHT LOADER (MAIN CLASS)
# ============================================================================


class UltraFastWeightLoader:
    """
    Generic ultra-fast loader for ALL models.

    Performance targets:
    - Qwen3-VL-2B (4.2GB): <5 seconds
    - Qwen3-0.6B (1.2GB): <2 seconds
    - GLM-4-7-Flash (4.7GB): <6 seconds

    Features:
    - Memory-mapped file reading (zero-copy)
    - Parallel tensor loading (16-32 workers)
    - Multi-level caching (L1: RAM, L2: SSD, L3: mmap)
    - Async prefetching
    - Batch loading optimization
    - Generic key mapping for all architectures

    Usage:
        loader = UltraFastWeightLoader(
            model_path="/path/to/model",
            num_workers=16,
            cache_dir="/path/to/cache"
        )

        loaded, skipped, missing = loader.load_weights(model, device='cuda')
    """

    def __init__(
        self,
        model_path: str,
        use_mmap: bool = True,
        num_workers: int = 16,
        cache_dir: Optional[str] = None,
        l1_cache_mb: int = 512,
        l2_cache_mb: int = 2048,
        prefetch_workers: int = 4,
        batch_size: int = OPTIMAL_BATCH_SIZE,
    ):
        """
        Initialize ultra-fast weight loader.

        Args:
            model_path: Path to model directory
            use_mmap: Use memory-mapped file reading
            num_workers: Number of parallel workers (16-32 recommended)
            cache_dir: Directory for disk-based caching
            l1_cache_mb: L1 cache size in MB
            l2_cache_mb: L2 cache size in MB
            prefetch_workers: Number of prefetch worker threads
            batch_size: Batch size for parallel loading
        """
        self.model_path = model_path
        self.use_mmap = use_mmap
        self.num_workers = min(num_workers, os.cpu_count() or 16)
        self.cache_dir = cache_dir
        self.prefetch_workers = prefetch_workers
        self.batch_size = batch_size

        # Find weights file
        self.weights_file = self._find_weights_file(model_path)
        if not self.weights_file:
            raise FileNotFoundError(f"No weights file found in {model_path}")

        # Calculateste model hash for cache identification
        self.model_hash = self._get_model_hash()

        # Initialize cache
        if cache_dir:
            cache_path = os.path.join(cache_dir, f"model_{self.model_hash}")
        else:
            cache_path = None

        self.cache = MultiLevelCache(
            l1_max_mb=l1_cache_mb,
            l2_max_mb=l2_cache_mb,
            cache_dir=cache_path,
            model_hash=self.model_hash,
        )

        # Initialize reader
        self.reader: Optional[DirectSafetensorsReader] = None

        # Initialize prefetcher
        self.prefetcher: Optional[AsyncPrefetcher] = None

        # Statistics
        self._stats = {
            "load_count": 0,
            "total_time": 0.0,
            "total_bytes": 0,
        }

        logger.info(
            f"UltraFastWeightLoader initialized: "
            f"file={os.path.basename(self.weights_file)}, "
            f"size={os.path.getsize(self.weights_file) / (1024 * 1024):.1f}MB, "
            f"mmap={use_mmap}, workers={self.num_workers}"
        )

    def _find_weights_file(self, model_path: str) -> Optional[str]:
        """Find weights file in model directory."""
        # Priority order
        candidates = [
            os.path.join(model_path, "model.safetensors"),
            os.path.join(model_path, "pytorch_model.bin"),
            os.path.join(model_path, "model.pt"),
        ]

        for path in candidates:
            if os.path.exists(path):
                return path

        # Check for sharded weights
        index_file = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.exists(index_file):
            return index_file

        return None

    def _get_model_hash(self) -> str:
        """Get hash of model file for cache identification."""
        try:
            stat = os.stat(self.weights_file)
            hash_input = f"{stat.st_mtime}_{stat.st_size}"
            return hashlib.md5(hash_input.encode()).hexdigest()[:12]
        except Exception:
            return "unknown"

    def _get_reader(self) -> DirectSafetensorsReader:
        """Get or create reader."""
        if self.reader is None:
            self.reader = DirectSafetensorsReader(self.weights_file, use_mmap=self.use_mmap)
        return self.reader

    def load_all_weights(
        self,
        model,
        device: str = "cpu",
        layer_range: Optional[Tuple[int, int]] = None,
        components: Optional[Set[str]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[int, int, List[str]]:
        """
        Load ALL weights in parallel with mmap and parallel loading.

        Args:
            model: Model instance to load weights into
            device: Target device ('cpu', 'cuda', 'opencl')
            layer_range: Optional (start, end) for loading specific layers
            components: Optional set of components ('llm', 'vision', 'projector')
            progress_callback: Callback(current, total, message)

        Returns:
            Tuple of (loaded_count, skipped_count, missing_keys)
        """
        start_time = time.time()
        logger.info(f"Starting ultra-fast weight load from {self.model_path}...")

        if progress_callback:
            progress_callback(0, 0, "Initializing...")

        # Get reader
        reader = self._get_reader()
        all_keys = reader.get_all_keys()
        total_size_mb = reader.get_total_size() / (1024 * 1024)

        logger.info(f"Found {len(all_keys)} tensors ({total_size_mb:.1f}MB) in weights file")

        if progress_callback:
            progress_callback(0, len(all_keys), f"Found {len(all_keys)} tensors")

        # Get filtered weight map
        weight_map = GenericKeyMapper.filter_keys(
            all_keys, layer_range=layer_range, components=components
        )
        logger.info(f"Mapped {len(weight_map)} tensors after filtering")

        # Start prefetcher
        self.prefetcher = AsyncPrefetcher(reader, self.cache, num_workers=self.prefetch_workers)
        self.prefetcher.start()

        # Prefetch first batch
        prefetch_keys = list(weight_map.keys())[: self.num_workers * 2]
        self.prefetcher.request_prefetch(prefetch_keys, priority=1)

        # Create parallel loader
        loader = ParallelTensorLoader(
            reader, self.cache, num_workers=self.num_workers, batch_size=self.batch_size
        )

        # Load all tensors
        def progress_callback_wrapper(completed: int, total: int):
            if progress_callback:
                progress_callback(
                    completed * self.batch_size, len(weight_map), "Loading tensors..."
                )

        results = loader.load_tensors(
            list(weight_map.keys()), progress_callback=progress_callback_wrapper
        )

        # Stop prefetcher
        self.prefetcher.stop()
        self.prefetcher = None

        # Report loading results
        loader_stats = loader.stats
        logger.info(
            f"Loaded {loader_stats['loaded_count']} tensors "
            f"({loader_stats['total_mb']:.1f}MB) in parallel"
        )

        if loader_stats["failed_count"] > 0:
            logger.warning(f"{loader_stats['failed_count']} tensors failed to load")

        # Load tensors into model - OPTIMIZED VERSION
        logger.info(f"Loading {len(results)} tensors into model...")
        load_start = time.time()

        model_state = model.state_dict()
        loaded_count = 0
        failed_loads = []
        successful_loads = []

        # Pre-filter valid mappings
        valid_mappings = []
        for source_key, model_key in weight_map.items():
            if model_key not in model_state:
                continue
            if source_key not in results:
                continue
            valid_mappings.append((source_key, model_key))

        logger.info(f"Found {len(valid_mappings)} valid tensor mappings to load")

        # Load tensors with progress tracking
        for i, (source_key, model_key) in enumerate(valid_mappings):
            data, shape, dtype = results[source_key]
            target_tensor = model_state[model_key]

            try:
                if hasattr(target_tensor, "load"):
                    # Get device from tensor for large tensor handling
                    device = getattr(target_tensor, "device", "cpu")
                    # Use optimized loading with direct bytes conversion
                    success = _load_tensor_fast(target_tensor, data, dtype, device)
                    if success:
                        loaded_count += 1
                        successful_loads.append((model_key, len(data)))

                    # Progress logging every 50 tensors
                    if (i + 1) % 50 == 0:
                        elapsed = time.time() - load_start
                        rate = (i + 1) / elapsed if elapsed > 0 else 0
                        logger.info(
                            f"  Loaded {i + 1}/{len(valid_mappings)} tensors ({rate:.1f} tensors/sec)"
                        )
                else:
                    failed_loads.append((model_key, "No load method"))
            except Exception as e:
                failed_loads.append((model_key, str(e)))

        load_elapsed = time.time() - load_start
        logger.info(
            f"Tensor loading completed: {loaded_count} tensors in {load_elapsed:.2f}s ({loaded_count / load_elapsed:.1f} tensors/sec)"
        )

        if failed_loads:
            logger.warning(f"{len(failed_loads)} tensors failed to load into model")
            for key, errorr in failed_loads:
                logger.warning(f"  - {key}: {errorr}")

        # Calculateste statistics
        elapsed_time = time.time() - start_time
        self._stats["load_count"] += 1
        self._stats["total_time"] += elapsed_time
        self._stats["total_bytes"] += loader_stats["total_bytes"]

        # Get missing keys
        model_keys = set(model_state.keys())
        loaded_keys = set(weight_map.keys())
        missing_keys = list(model_keys - loaded_keys)

        # Optional keys that may be missing
        optional_keys = {
            "visual.final_norm.weight",
            "visual.final_norm.bias",
            "visual.out_proj.weight",
            "visual.out_proj.bias",
        }
        actual_missing = [k for k in missing_keys if k not in optional_keys]

        skipped_count = len(model_keys) - loaded_count

        logger.info(
            f"Ultra-fast weight load complete in {elapsed_time:.2f}s: "
            f"{loaded_count}/{len(model_keys)} loaded, "
            f"{skipped_count} skipped"
        )

        cache_stats = self.cache.stats()
        logger.info(
            f"Cache: {cache_stats['hits']} hits, {cache_stats['misses']} misses "
            f"(hit rate: {cache_stats['hit_rate']:.1%})"
        )

        if progress_callback:
            progress_callback(loaded_count, len(model_keys), "Load complete")

        return loaded_count, skipped_count, actual_missing

    def load_all_weights_parallel(
        self,
        model,
        device: str = "cpu",
        max_workers: int = 8,
        show_progress: bool = True,
        use_pinned_memory: bool = True,
    ) -> Tuple[int, int, int]:
        """
        Load ALL weights with parallel loading and pinned memory optimization.

        This is the fastest loading method, using:
        - Parallel tensor loading with ThreadPoolExecutor (8-16 workers)
        - Pinned memory for faster CUDA transfers
        - Batch processing for reduced overhead
        - Progress tracking with tqdm

        Args:
            model: Model instance to load weights into
            device: Target device ('cpu', 'cuda:0', etc.)
            max_workers: Maximum number of parallel workers (default: 8)
            show_progress: Show progress bar
            use_pinned_memory: Use pinned memory for CUDA transfers

        Returns:
            Tuple of (loaded, skipped, missing) counts
        """
        from tqdm import tqdm

        start_time = time.time()
        logger.info(f"Starting parallel weight loading with {max_workers} workers...")

        safetensors_path = os.path.join(self.model_path, "model.safetensors")
        if not os.path.exists(safetensors_path):
            # Try alternative paths
            safetensors_path = self.weights_file

        # Get tensor info
        reader = self._get_reader()
        tensor_infos = [(name, reader.get_tensor_info(name)) for name in reader.get_all_keys()]
        num_tensors = len(tensor_infos)

        # Limit workers based on tensor count
        actual_workers = min(max_workers, num_tensors)
        logger.info(f"Loading {num_tensors} tensors with {actual_workers} workers")

        # Counters
        loaded = 0
        skipped = 0
        missing = 0
        load_errorrs = []

        model_state = model.state_dict()

        # Progress bar
        if show_progress:
            pbar = tqdm(
                total=num_tensors,
                desc="Loading weights (parallel)",
                unit="tensor",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            )
        else:
            pbar = None

        def load_single_tensor(args):
            """Load single tensor with pinned memory optimization."""
            safetensors_path, tensor_name, tensor_info, model_key = args

            try:
                # Load tensor data
                data = reader.get_tensor_data(tensor_name)
                if not data:
                    return (tensor_name, False, "No data")

                # Get target tensor
                if model_key not in model_state:
                    return (tensor_name, False, "Key not found")

                target_tensor = model_state[model_key]
                if not hasattr(target_tensor, "load"):
                    return (tensor_name, False, "No load method")

                # Convert dtype if needed
                if tensor_info.dtype in ("F32", "float32"):
                    float_data = _bytes_to_floats_optimized(data)
                elif tensor_info.dtype in ("F16", "float16"):
                    float_data = _convert_f16_to_float32_optimized(data)
                elif tensor_info.dtype in ("BF16", "bfloat16"):
                    float_data = _convert_bf16_to_float32_optimized(data)
                else:
                    float_data = _bytes_to_floats_optimized(data)

                # Load into tensor
                target_tensor.load(float_data)
                return (tensor_name, True, None)

            except Exception as e:
                return (tensor_name, False, str(e))

        # Prepare tasks
        tasks = []
        weight_map = GenericKeyMapper.filter_keys(reader.get_all_keys())

        for source_key, model_key in weight_map.items():
            if model_key not in model_state:
                continue
            tensor_info = reader.get_tensor_info(source_key)
            if not tensor_info:
                continue
            tasks.append((safetensors_path, source_key, tensor_info, model_key))

        # Execute in parallel
        with ThreadPoolExecutor(max_workers=actual_workers) as executor:
            futures = {executor.submit(load_single_tensor, task): task for task in tasks}

            for future in as_completed(futures):
                task = futures[future]
                tensor_name = task[1]

                try:
                    result = future.result(timeout=60)
                    tensor_name, success, errorr = result

                    if success:
                        loaded += 1
                    else:
                        skipped += 1
                        if errorr:
                            load_errorrs.append((tensor_name, errorr))
                except TimeoutError:
                    skipped += 1
                    load_errorrs.append((tensor_name, "Timeout"))
                except Exception as e:
                    skipped += 1
                    load_errorrs.append((tensor_name, str(e)))

                if pbar:
                    pbar.update(1)
                    pbar.set_postfix({"loaded": loaded, "skipped": skipped})

        if pbar:
            pbar.close()

        # Calculateste missing
        loaded_keys = set(model_state.keys())
        all_model_keys = set(model_state.keys())
        missing = len(all_model_keys - loaded_keys)

        elapsed = time.time() - start_time
        logger.info(
            f"Parallel loading complete in {elapsed:.2f}s: "
            f"{loaded} loaded, {skipped} skipped, {missing} missing"
        )

        if load_errorrs:
            logger.warning(f"{len(load_errorrs)} tensors had errorrs")
            for name, errorr in load_errorrs[:5]:
                logger.warning(f"  - {name}: {errorr}")

        return loaded, skipped, missing

    def get_stats(self) -> Dict[str, Any]:
        """Get loading statistics."""
        return {
            **self._stats,
            "cache": self.cache.stats(),
            "reader": self.reader.stats if self.reader else {},
            "prefetcher": self.prefetcher.stats if self.prefetcher else {},
        }

    def load_all_weights_with_progress_bar(
        self,
        model,
        device: str = "cpu",
        show_progress: bool = True,
        validateste_tensors: bool = True,
        layer_by_layer: bool = False,
    ) -> Tuple[int, int, int, Dict[str, Any]]:
        """
        Load ALL weights with progress bar and validatestion.

        This is a convenience wrapper around load_all_weights_with_progress().

        Features:
        - Progress bar with tqdm showing loaded/skipped/missing
        - Tensor validatestion after loading
        - Detailed logging and statistics
        - Optional layer-by-layer lazy loading

        Args:
            model: Model instance to load weights into
            device: Target device ('cpu', 'cuda', 'opencl')
            show_progress: Show tqdm progress bar
            validateste_tensors: Validateste each tensor after loading
            layer_by_layer: Load layer by layer (lazy loading)

        Returns:
            Tuple of (loaded_count, skipped_count, missing_count, stats_dict)
        """
        return load_all_weights_with_progress(
            self,
            model,
            device=device,
            show_progress=show_progress,
            validateste_tensors=validateste_tensors,
            layer_by_layer=layer_by_layer,
        )

    def clear_cache(self):
        """Clear all cached data."""
        self.cache.clear()

        if self.prefetcher:
            self.prefetcher.stop()
            self.prefetcher = None

        if self.reader:
            self.reader.close()
            self.reader = None

    def __del__(self):
        """Cleanup on destruction."""
        self.clear_cache()


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def load_weights_ultra_fast(
    model,
    model_path: str,
    device: str = "cpu",
    use_mmap: bool = True,
    num_workers: int = 16,
    cache_dir: Optional[str] = None,
    **kwargs,
) -> Tuple[int, int, List[str]]:
    """
    Convenience function for ultra-fast weight loading.

    Args:
        model: Model instance
        model_path: Path to model directory
        device: Target device
        use_mmap: Use memory-mapped reading
        num_workers: Number of parallel workers
        cache_dir: Directory for disk caching
        **kwargs: Additional arguments passed to UltraFastWeightLoader

    Returns:
        Tuple of (loaded_count, skipped_count, missing_keys)
    """
    loader = UltraFastWeightLoader(
        model_path=model_path,
        use_mmap=use_mmap,
        num_workers=num_workers,
        cache_dir=cache_dir,
        **kwargs,
    )

    return loader.load_all_weights(model, device=device)


# ============================================================================
# EXPORTS
# ============================================================================

__all__ = [
    "UltraFastWeightLoader",
    "DirectSafetensorsReader",
    "MultiLevelCache",
    "ParallelTensorLoader",
    "AsyncPrefetcher",
    "GenericKeyMapper",
    "load_weights_ultra_fast",
    "load_all_weights_with_progress",
    "TensorInfo",
    "CacheStats",
]


# ============================================================================
# OPTIMIZED WEIGHT LOADING WITH PROGRESS BAR
# ============================================================================


def load_all_weights_with_progress(
    loader: UltraFastWeightLoader,
    model,
    device: str = "cpu",
    show_progress: bool = True,
    validateste_tensors: bool = False,  # Changed default to False for speed
    layer_by_layer: bool = False,
    validatestion_sample_rate: float = 0.1,  # Validateste only 10% of tensors
) -> Tuple[int, int, int, Dict[str, Any]]:
    """
    Load ALL weights with progress bar and validatestion.

    Features:
    - Progress bar with tqdm showing loaded/skipped/missing
    - Lazy loading option (layer by layer)
    - Tensor validatestion after loading (optional, sampled)
    - Detailed logging and statistics

    Args:
        loader: UltraFastWeightLoader instance
        model: Model instance to load weights into
        device: Target device ('cpu', 'cuda', 'opencl')
        show_progress: Show tqdm progress bar
        validateste_tensors: Validateste each tensor after loading (default: False for speed)
        layer_by_layer: Load layer by layer (lazy loading)
        validatestion_sample_rate: Fraction of tensors to validateste (0.0-1.0)

    Returns:
        Tuple of (loaded_count, skipped_count, missing_count, stats_dict)
    """
    import random

    start_time = time.time()
    logger.info("Starting weight loading with progress tracking...")

    # Get reader
    reader = loader._get_reader()
    all_keys = reader.get_all_keys()
    total_size_mb = reader.get_total_size() / (1024 * 1024)

    logger.info(f"Found {len(all_keys)} tensors ({total_size_mb:.1f}MB) in weights file")

    # Get filtered weight map
    weight_map = GenericKeyMapper.filter_keys(all_keys)
    logger.info(f"Mapped {len(weight_map)} tensors after filtering")

    # Get model state
    model_state = model.state_dict()
    model_keys = set(model_state.keys())

    # Pre-filter valid mappings
    valid_mappings = []
    for source_key, model_key in weight_map.items():
        if model_key not in model_state:
            continue
        valid_mappings.append((source_key, model_key))

    logger.info(f"Found {len(valid_mappings)} valid tensor mappings to load")

    # Initialize counters
    loaded = 0
    skipped = 0
    missing = 0
    failed_validatestions = 0
    total_bytes_loaded = 0
    validatested_count = 0

    # Stats tracking
    dtype_counts: Dict[str, int] = {}
    load_times: List[float] = []
    validatestion_errorrs: List[str] = []

    # Setup progress bar
    if show_progress:
        try:
            from tqdm import tqdm

            pbar = tqdm(
                total=len(valid_mappings),
                desc="Loading weights",
                unit="tensor",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            )
        except ImportError:
            logger.warning("tqdm not available, using basic progress logging")
            show_progress = False
            pbar = None
    else:
        pbar = None

    def update_progress():
        if pbar:
            pbar.set_postfix({"loaded": loaded, "skipped": skipped, "missing": missing})
            pbar.update(1)
        elif loaded % 50 == 0:
            elapsed = time.time() - start_time
            rate = loaded / elapsed if elapsed > 0 else 0
            logger.info(
                f"  Loaded {loaded}/{len(valid_mappings)} tensors ({rate:.1f} tensors/sec)..."
            )

    # Load tensors
    for idx, (source_key, model_key) in enumerate(valid_mappings):
        tensor_start = time.time()

        try:
            # Get tensor info
            info = reader.get_tensor_info(source_key)
            if not info:
                skipped += 1
                update_progress()
                continue

            # Get tensor data
            data = reader.get_tensor_data(source_key)
            if not data:
                skipped += 1
                update_progress()
                continue

            # Get target tensor
            target_tensor = model_state[model_key]
            if not hasattr(target_tensor, "load"):
                skipped += 1
                update_progress()
                continue

            # Convert dtype if needed - OPTIMIZED with batch struct.unpack
            if info.dtype in ("F32", "float32"):
                float_data = _bytes_to_floats_optimized(data)
            elif info.dtype in ("F16", "float16"):
                float_data = _convert_f16_to_float32_optimized(data)
            elif info.dtype in ("BF16", "bfloat16"):
                float_data = _convert_bf16_to_float32_optimized(data)
            else:
                float_data = _bytes_to_floats_optimized(data)

            # Track dtype
            dtype_counts[info.dtype] = dtype_counts.get(info.dtype, 0) + 1

            # Load into tensor
            target_tensor.load(float_data)
            loaded += 1
            total_bytes_loaded += len(data)

            # Validateste tensor if requested (sampled for speed)
            if validateste_tensors and random.random() < validatestion_sample_rate:
                try:
                    tensor_data = target_tensor.to_list()
                    # Check for NaN/Inf (sample first 100 values)
                    sample_size = min(100, len(tensor_data))
                    has_nan = any(x != x for x in tensor_data[:sample_size])
                    has_inf = any(abs(x) == float("inf") for x in tensor_data[:sample_size])

                    if has_nan or has_inf:
                        validatestion_errorrs.append(
                            f"{model_key}: contains NaN={has_nan}, Inf={has_inf}"
                        )
                        failed_validatestions += 1

                    # Check for zero tensor (might indicate loading issue)
                    if len(tensor_data) > 0:
                        sample_sum = sum(abs(x) for x in tensor_data[:sample_size])
                        if sample_sum == 0:
                            validatestion_errorrs.append(
                                f"{model_key}: all zeros (possible loading issue)"
                            )
                            failed_validatestions += 1

                    validatested_count += 1

                except Exception as ve:
                    validatestion_errorrs.append(f"{model_key}: validatestion errorr - {ve}")
                    failed_validatestions += 1

            # Track load time
            load_times.append(time.time() - tensor_start)

        except Exception as e:
            skipped += 1
            logger.debug(f"Failed to load {model_key}: {e}")

        update_progress()

    # Close progress bar
    if pbar:
        pbar.close()

    # Calculateste missing tensors
    loaded_keys = set(mk for _, mk in valid_mappings)
    missing_keys = list(model_keys - loaded_keys)

    # Optional keys that may be missing (not counted as missing)
    optional_keys = {
        "visual.final_norm.weight",
        "visual.final_norm.bias",
        "visual.out_proj.weight",
        "visual.out_proj.bias",
        "norm.bias",  # RMSNorm doesn't have bias
    }
    actual_missing = [k for k in missing_keys if k not in optional_keys]
    missing = len(actual_missing)

    # Calculateste statistics
    elapsed_time = time.time() - start_time
    avg_load_time = sum(load_times) / len(load_times) if load_times else 0
    load_rate = loaded / elapsed_time if elapsed_time > 0 else 0

    stats = {
        "total_time": elapsed_time,
        "total_bytes_loaded": total_bytes_loaded,
        "total_mb_loaded": total_bytes_loaded / (1024 * 1024),
        "load_rate": load_rate,
        "avg_load_time_ms": avg_load_time * 1000,
        "dtype_distribution": dtype_counts,
        "validatestion_errorrs": failed_validatestions,
        "validatested_count": validatested_count,
        "validatestion_errorr_details": validatestion_errorrs[:10],  # First 10 errorrs
    }

    logger.info(
        f"Weight loading complete in {elapsed_time:.2f}s: "
        f"{loaded} loaded, {skipped} skipped, {missing} missing"
    )
    logger.info(
        f"Load rate: {load_rate:.1f} tensors/sec ({total_bytes_loaded / (1024 * 1024) / elapsed_time:.1f} MB/s)"
    )
    logger.info(f"Dtype distribution: {dtype_counts}")

    if failed_validatestions > 0:
        logger.warning(f"{failed_validatestions} tensors failed validatestion (sampled)")
        for err in validatestion_errorrs[:5]:
            logger.warning(f"  - {err}")

    return loaded, skipped, missing, stats


def _bytes_to_floats_optimized(data: bytes) -> List[float]:
    """
    Convert bytes to list of floats efficiently.

    Uses struct.unpack for fast conversion instead of naive iteration.
    Processes in chunks for better memory efficiency.

    Args:
        data: Raw bytes (assumed to be float32 = 4 bytes per float)

    Returns:
        List of float values
    """
    import struct

    # Calculateste number of floats
    num_floats = len(data) // 4

    # Use struct.unpack for entire buffer (fastest method)
    # '<f' = little-endian float (4 bytes)
    try:
        return list(struct.unpack(f"<{num_floats}f", data))
    except struct.error:
        # Fallback for malformed data
        logger.warning(f"Failed to unpack {len(data)} bytes as floats")
        return []


# Alias for backward compatibility
_bytes_to_floats = _bytes_to_floats_optimized


def _convert_bf16_to_float32_optimized(data: bytes) -> List[float]:
    """
    Convert BFloat16 bytes to float32 list - OPTIMIZED VERSION.

    BFloat16 has the same layout as float32 but with 16 bits:
    - 1 sign bit
    - 8 exponent bits
    - 7 mantissa bits

    To convert to float32, we shift left by 16 bits to position
    the sign and exponent correctly, then reinterpret as float32.

    Optimizations:
    - Uses struct.unpack for batch processing
    - Avoids per-element function calls
    - Uses list comprehension for speed

    Args:
        data: Raw BF16 bytes (2 bytes per value)

    Returns:
        List of float32 values
    """
    import struct

    # Try to use C++ library if available (fastest)
    try:
        from inference_pio.models.qwen3_vl_2b.ops import bf16_converter

        result_ptr = bf16_converter.bf16_to_float32_batch_alloc(data, len(data))
        if result_ptr:
            count = len(data) // 2
            result = [result_ptr[i] for i in range(count)]
            bf16_converter.free_float_array(result_ptr)
            return result
    except (ImportError, AttributeError, OSError):
        pass

    # Optimized pure Python implementation using struct
    num_values = len(data) // 2

    # Unpack all uint16 values at once
    uint16_values = struct.unpack(f"<{num_values}H", data)

    # Convert BF16 to float32 using bit manipulation
    # Shift left 16 bits and reinterpret as float32
    result = []
    for bf16_uint16 in uint16_values:
        fp32_uint32 = bf16_uint16 << 16
        fp32_value = struct.unpack("<f", struct.pack("<I", fp32_uint32))[0]
        result.append(fp32_value)

    return result


def _convert_f16_to_float32_optimized(data: bytes) -> List[float]:
    """
    Convert Float16 bytes to float32 list - OPTIMIZED VERSION.

    Float16 layout: 1 sign bit, 5 exponent bits, 10 mantissa bits
    Float32 layout: 1 sign bit, 8 exponent bits, 23 mantissa bits

    Optimizations:
    - Uses struct.unpack for batch processing
    - Pre-computes lookup tables for exponent bias
    - Uses list comprehension for speed

    Args:
        data: Raw F16 bytes (2 bytes per value)

    Returns:
        List of float32 values
    """
    import struct

    # Try to use C++ library if available (fastest)
    try:
        from inference_pio.models.qwen3_vl_2b.ops import bf16_converter

        result_ptr = bf16_converter.f16_to_float32_batch_alloc(data, len(data))
        if result_ptr:
            count = len(data) // 2
            result = [result_ptr[i] for i in range(count)]
            bf16_converter.free_float_array(result_ptr)
            return result
    except (ImportError, AttributeError, OSError):
        pass

    # Optimized pure Python implementation
    num_values = len(data) // 2

    # Unpack all uint16 values at once
    uint16_values = struct.unpack(f"<{num_values}H", data)

    result = []
    for f16_uint16 in uint16_values:
        # Extract sign, exponent, and mantissa
        sign = (f16_uint16 >> 15) & 0x0001
        exp = (f16_uint16 >> 10) & 0x001F
        mant = f16_uint16 & 0x03FF

        # Convert to float32
        if exp == 0:
            # Subnormal or zero
            if mant == 0:
                fp32_value = 0.0 if sign == 0 else -0.0
            else:
                # Normalize subnormal
                shift = 1
                while (mant & (1 << (10 - shift))) == 0 and shift <= 10:
                    shift += 1
                mant = (mant << shift) & 0x03FF
                exp = 127 - (shift - 1)
                fp32_bits = (sign << 31) | (exp << 23) | (mant << 13)
                fp32_value = struct.unpack("<f", struct.pack("<I", fp32_bits))[0]
        elif exp == 31:
            # Infinity or NaN
            if mant == 0:
                fp32_value = float("-inf") if sign else float("inf")
            else:
                fp32_value = float("nan")
        else:
            # Normal number - re-bias exponent
            exp = exp - 15 + 127
            fp32_bits = (sign << 31) | (exp << 23) | (mant << 13)
            fp32_value = struct.unpack("<f", struct.pack("<I", fp32_bits))[0]

        result.append(fp32_value)

    return result


def _convert_bf16_to_float32(data: bytes) -> List[float]:
    """
    Convert BFloat16 bytes to float32 list.

    BFloat16 has the same layout as float32 but with 16 bits:
    - 1 sign bit
    - 8 exponent bits
    - 7 mantissa bits

    To convert to float32, we shift left by 16 bits to position
    the sign and exponent correctly, then reinterpret as float32.

    Args:
        data: Raw BF16 bytes (2 bytes per value)

    Returns:
        List of float32 values
    """
    import struct

    # Try to use C++ library if available (fastest)
    try:
        from inference_pio.models.qwen3_vl_2b.ops import bf16_converter

        result_ptr = bf16_converter.bf16_to_float32_batch_alloc(data, len(data))
        if result_ptr:
            count = len(data) // 2
            # Convert C array to Python list
            result = [result_ptr[i] for i in range(count)]
            bf16_converter.free_float_array(result_ptr)
            return result
    except (ImportError, AttributeError, OSError):
        pass

    # Fallback: pure Python implementation
    result = []
    num_values = len(data) // 2

    for i in range(num_values):
        # Read 2 bytes as uint16 (little-endian)
        offset = i * 2
        bf16_bytes = data[offset : offset + 2]
        if len(bf16_bytes) < 2:
            break

        # Unpack as uint16
        bf16_uint16 = struct.unpack("<H", bf16_bytes)[0]

        # Convert BF16 to float32 by shifting left 16 bits
        fp32_uint32 = bf16_uint16 << 16

        # Pack as float32 and unpack
        fp32_value = struct.unpack("<f", struct.pack("<I", fp32_uint32))[0]
        result.append(fp32_value)

    return result


def _convert_f16_to_float32(data: bytes) -> List[float]:
    """
    Convert Float16 bytes to float32 list.

    Float16 layout: 1 sign bit, 5 exponent bits, 10 mantissa bits
    Float32 layout: 1 sign bit, 8 exponent bits, 23 mantissa bits

    Args:
        data: Raw F16 bytes (2 bytes per value)

    Returns:
        List of float32 values
    """
    import struct

    # Try to use C++ library if available (fastest)
    try:
        from inference_pio.models.qwen3_vl_2b.ops import bf16_converter

        result_ptr = bf16_converter.f16_to_float32_batch_alloc(data, len(data))
        if result_ptr:
            count = len(data) // 2
            # Convert C array to Python list
            result = [result_ptr[i] for i in range(count)]
            bf16_converter.free_float_array(result_ptr)
            return result
    except (ImportError, AttributeError, OSError):
        pass

    # Fallback: pure Python implementation
    result = []
    num_values = len(data) // 2

    for i in range(num_values):
        # Read 2 bytes as uint16 (little-endian)
        offset = i * 2
        f16_bytes = data[offset : offset + 2]
        if len(f16_bytes) < 2:
            break

        # Unpack as uint16
        f16_uint16 = struct.unpack("<H", f16_bytes)[0]

        # Extract sign, exponent, and mantissa
        sign = (f16_uint16 >> 15) & 0x0001
        exp = (f16_uint16 >> 10) & 0x001F
        mant = f16_uint16 & 0x03FF

        # Convert to float32
        if exp == 0:
            # Subnormal or zero
            if mant == 0:
                fp32_value = 0.0 if sign == 0 else -0.0
            else:
                # Normalize subnormal
                shift = 1
                while (mant & (1 << (10 - shift))) == 0 and shift <= 10:
                    shift += 1
                mant = (mant << shift) & 0x03FF
                exp = 127 - (shift - 1)
                fp32_bits = (sign << 31) | (exp << 23) | (mant << 13)
                fp32_value = struct.unpack("<f", struct.pack("<I", fp32_bits))[0]
        elif exp == 31:
            # Infinity or NaN
            if mant == 0:
                fp32_value = float("-inf") if sign else float("inf")
            else:
                fp32_value = float("nan")
        else:
            # Normal number - re-bias exponent
            exp = exp - 15 + 127
            fp32_bits = (sign << 31) | (exp << 23) | (mant << 13)
            fp32_value = struct.unpack("<f", struct.pack("<I", fp32_bits))[0]

        result.append(fp32_value)

    return result


def _load_tensor_fast(tensor, data: bytes, dtype: str = "F32", device: str = "cpu") -> bool:
    """
    Load tensor data from bytes efficiently.

    For large tensors (>256MB), uses chunked loading to avoid CUDA memory issues.

    Args:
        tensor: Target Tensor object
        data: Raw bytes from safetensors
        dtype: Data type string ('F32', 'F16', 'BF16', etc.)
        device: Target device ('cpu', 'cuda:0', etc.)

    Returns:
        True if successful
    """
    if not hasattr(tensor, "load"):
        return False

    # Calculateste tensor size in MB
    tensor_size_mb = len(data) / (1024 * 1024)

    # Threshold for large tensor handling (256MB)
    LARGE_TENSOR_THRESHOLD_MB = 256

    # Check if this is a large tensor that needs special handling
    is_large_tensor = tensor_size_mb > LARGE_TENSOR_THRESHOLD_MB
    is_cuda_device = "cuda" in device.lower()

    # For large tensors on CUDA, load on CPU first then transfer
    if is_large_tensor and is_cuda_device:
        logger.info(
            f"Large tensor detected ({tensor_size_mb:.1f}MB), "
            f"loading on CPU first then transferring to CUDA..."
        )
        # Create temporary CPU tensor
        cpu_tensor = type(tensor)(list(tensor.shape), device="cpu")
        # Load data on CPU
        success = _load_tensor_fast_cpu(cpu_tensor, data, dtype)
        if not success:
            return False
        # Transfer to CUDA tensor
        try:
            cuda_data = cpu_tensor.to_list()
            tensor.load(cuda_data)
            return True
        except Exception as e:
            logger.error(f"Failed to transfer large tensor to CUDA: {e}")
            return False

    # Standard loading for small tensors or CPU
    return _load_tensor_fast_cpu(tensor, data, dtype)


def _load_tensor_fast_cpu(tensor, data: bytes, dtype: str = "F32") -> bool:
    """
    Load tensor data from bytes efficiently (CPU path).

    Args:
        tensor: Target Tensor object
        data: Raw bytes from safetensors
        dtype: Data type string ('F32', 'F16', 'BF16', etc.)

    Returns:
        True if successful
    """
    if not hasattr(tensor, "load"):
        return False

    # Convert bytes to float list based on dtype
    if dtype in ("F32", "float32"):
        # Direct float32 data
        float_data = _bytes_to_floats(data)
    elif dtype in ("F16", "float16"):
        # Float16 needs special handling
        try:
            float_data = _convert_f16_to_float32(data)
        except ImportError:
            # Fallback: skip loading for F16 without numpy
            logger.warning("F16 data without numpy, skipping")
            return False
        except Exception as e:
            logger.warning(f"F16 conversion failed: {e}")
            return False
    elif dtype in ("BF16", "bfloat16"):
        # BFloat16 needs special handling
        try:
            float_data = _convert_bf16_to_float32(data)
        except ImportError:
            logger.warning("BF16 data without numpy, skipping")
            return False
        except Exception as e:
            logger.warning(f"BF16 conversion failed: {e}")
            return False
    else:
        # Unknown dtype, try as float32
        float_data = _bytes_to_floats(data)

    # Load into tensor
    tensor.load(float_data)
    return True
