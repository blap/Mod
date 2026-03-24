"""
Generic Model Runner with Async Prefetch for Layer Offloading

Implements efficient execution of models with layers split across GPU and CPU,
using asynchronous prefetching to hide data transfer latency.

Features:
- Async layer prefetching with CUDA streams
- Layer eviction for memory management
- Overlapping compute and data transfer
- Support for heterogeneous GPU/CPU execution
"""

import logging
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class LayerState:
    """Tracks the state of a layer."""

    layer_idx: int
    device: str
    is_loaded: bool = False
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0


class GenericModelRunner:
    """
    Generic model runner with async prefetch for layer offloading.

    This runner executes model layers that may be split across GPU and CPU,
    using asynchronous prefetching to minimize data transfer overhead.

    Key Features:
    - Asynchronous layer prefetching using background threads
    - CUDA stream-based async operations
    - LRU-style layer eviction for memory management
    - Support for models with layers on mixed devices
    - Batch transfers for reduced PCIe overhead
    - Reduced synchronization for better performance

    Usage:
        config = ModelConfig()
        allocator = LayerAllocationManager()

        runner = GenericModelRunner(model, allocator, config)

        # Run inference
        output = runner.forward(hidden_states)

        # Or use generate for autoregressive generation
        output = runner.generate(input_ids, max_new_tokens=100)
    """

    def __init__(
        self,
        model: Any,
        allocator: Any,
        config: Any,
        device_id: int = 0,
        prefetch_depth: int = 2,
        max_gpu_layers: Optional[int] = None,
        batch_size: int = 3,
        sync_interval: int = 5,
    ):
        """
        Initialize the generic model runner with optimizations.

        Args:
            model: Model instance to run
            allocator: LayerAllocationManager instance
            config: Model configurestion
            device_id: CUDA device ID
            prefetch_depth: Number of layers to prefetch ahead
            max_gpu_layers: Maximum layers to keep on GPU (None = auto)
            batch_size: Number of layers to transfer in batch
            sync_interval: Sync CUDA every N layers to reduce overhead
        """
        self.model = model
        self.allocator = allocator
        self.config = config
        self.device_id = device_id
        self.prefetch_depth = prefetch_depth
        self.max_gpu_layers = max_gpu_layers
        self.batch_size = batch_size
        self.sync_interval = sync_interval
        self._last_sync_layer = -1
        self._current_layer_idx = -1

        # Get model info
        self.num_layers = self._get_num_layers()
        self.layer_memory = self._estimate_layer_memory()

        # Layer state tracking
        self.layer_states: Dict[int, LayerState] = {}
        self._init_layer_states()

        # Allocation (use existing gpu_layers if model has it)
        if hasattr(model, "gpu_layers") and model.gpu_layers is not None:
            # Model already has layers distributed
            self.allocation = {
                i: "cuda:0" if i < model.gpu_layers else "cpu" for i in range(self.num_layers)
            }
            logger.info(f"Using model's gpu_layers setting: {model.gpu_layers}/{self.num_layers}")
        else:
            # Compute allocation
            self.allocation = self._compute_allocation()

        # Async prefetch components
        self._prefetch_queue: queue.Queue = queue.Queue()
        self._prefetch_futures: Dict[int, Future] = {}
        self._prefetch_executor = ThreadPoolExecutor(max_workers=prefetch_depth)
        self._prefetch_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._cuda_streams: Dict[int, Any] = {}

        # LRU tracking
        self._access_order: List[int] = []
        self._lock = threading.Lock()

        # Initialize CUDA streams for async operations
        self._init_cuda_streams()

        logger.info(
            f"GenericModelRunner initialized: "
            f"{self.num_layers} layers, "
            f"prefetch_depth={prefetch_depth}, "
            f"device_id={device_id}"
        )

    def _get_num_layers(self) -> int:
        """Get number of layers from model."""
        if hasattr(self.model, "get_num_layers"):
            return self.model.get_num_layers()
        if hasattr(self.model, "num_layers"):
            return self.model.num_layers
        if hasattr(self.model, "config") and hasattr(self.model.config, "num_hidden_layers"):
            return self.model.config.num_hidden_layers
        if hasattr(self.model, "layers"):
            return len(self.model.layers)
        raise ValueError("Cannot determine number of layers")

    def _estimate_layer_memory(self) -> int:
        """Estimate memory per layer."""
        if hasattr(self.model, "get_layer_memory_estimate"):
            return self.model.get_layer_memory_estimate(0)

        # Estimate from total parameters
        if hasattr(self.model, "parameters"):
            total_params = sum(p.size if hasattr(p, "size") else 1 for p in self.model.parameters())
            # Assume float32 (4 bytes) with 10% overhead
            total_bytes = int(total_params * 4 * 1.1)
            return total_bytes // self.num_layers

        # Default estimate: 50MB per layer
        return 50 * 1024 * 1024

    def _init_layer_states(self):
        """Initialize layer state tracking."""
        for i in range(self.num_layers):
            self.layer_states[i] = LayerState(
                layer_idx=i, device="cpu"  # Will be updated by allocation
            )

    def _compute_allocation(self) -> Dict[int, str]:
        """Compute layer allocation."""
        allocation = self.allocator.allocate_layers(
            num_layers=self.num_layers,
            layer_memory_bytes=self.layer_memory,
            device_id=self.device_id,
        )

        # Update layer states
        for idx, device in allocation.items():
            if idx in self.layer_states:
                self.layer_states[idx].device = device

        return allocation

    def _init_cuda_streams(self):
        """Initialize CUDA streams for async operations."""
        try:
            from .backend import HAS_CUDA, CUDAStream

            if HAS_CUDA:
                # Create streams for prefetch operations
                self._cuda_streams["prefetch"] = CUDAStream()
                self._cuda_streams["compute"] = CUDAStream()
                logger.debug("CUDA streams initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize CUDA streams: {e}")

    def forward(self, hidden_states: Any, **kwargs) -> Any:
        """
        Execute model forward pass with async prefetch.

        Args:
            hidden_states: Input hidden states tensor
            **kwargs: Additional arguments for layer execution

        Returns:
            Output hidden states
        """
        current_hidden = hidden_states

        # Track which layers need to be loaded
        layers_to_process = list(range(self.num_layers))

        for layer_idx in layers_to_process:
            # Update current layer index for sync tracking
            self._current_layer_idx = layer_idx

            # Prefetch next layers asynchronously
            self._prefetch_next_layers(layer_idx)

            # Wait for current layer to be ready
            self._wait_for_layer(layer_idx)

            # Ensure current layer is on correct device
            target_device = self.allocation.get(layer_idx, "cpu")
            self._ensure_layer_loaded(layer_idx, target_device)

            # Execute current layer
            layer = self._get_layer(layer_idx)
            current_hidden = self._execute_layer(layer, current_hidden, **kwargs)

            # Update access tracking
            self._update_layer_access(layer_idx)

            # Evict old layers
            self._evict_old_layers(layer_idx)

        return current_hidden

    def _prefetch_next_layers(self, current_idx: int):
        """
        Prefetch upcoming layers asynchronously.

        Args:
            current_idx: Current layer index being processed
        """
        for offset in range(1, self.prefetch_depth + 1):
            next_idx = current_idx + offset

            if next_idx >= self.num_layers:
                break

            target_device = self.allocation.get(next_idx, "cpu")

            # Skip if already on correct device
            state = self.layer_states.get(next_idx)
            if state and state.is_loaded and state.device == target_device:
                continue

            # Submit prefetch task using dedicated prefetch executor
            with self._prefetch_lock:
                if (
                    next_idx not in self._prefetch_futures
                    or self._prefetch_futures[next_idx].done()
                ):
                    future = self._prefetch_executor.submit(
                        self._move_layer_async, next_idx, target_device
                    )
                    self._prefetch_futures[next_idx] = future
                    logger.debug(f"Prefetching layer {next_idx} to {target_device}")

        # Also prefetch batch of layers for batch transfer optimization
        if self.batch_size > 1:
            batch_indices = []
            for offset in range(1, min(self.batch_size + 1, self.prefetch_depth + 1)):
                next_idx = current_idx + offset
                if next_idx < self.num_layers:
                    batch_indices.append(next_idx)

            if batch_indices:
                self._prefetch_layers_batch(batch_indices)

    def _prefetch_layer(self, layer_idx: int, target_device: str):
        """
        Prefetch a single layer to target device.

        Args:
            layer_idx: Layer to prefetch
            target_device: Target device
        """
        try:
            # Move layer to target device
            if hasattr(self.model, "move_layer_to"):
                self.model.move_layer_to(layer_idx, target_device)

                # Update state
                if layer_idx in self.layer_states:
                    self.layer_states[layer_idx].device = target_device
                    self.layer_states[layer_idx].is_loaded = True

        except Exception as e:
            logger.warning(f"Prefetch failed for layer {layer_idx}: {e}")

    def _move_layer_async(self, layer_idx: int, target_device: str):
        """
        Move layer asynchronously (non-blocking).

        Args:
            layer_idx: Layer index
            target_device: Target device ('cuda:0', 'cpu', etc.)
        """
        try:
            if hasattr(self.model, "move_layer_to"):
                self.model.move_layer_to(layer_idx, target_device)

                # Update state
                if layer_idx in self.layer_states:
                    self.layer_states[layer_idx].device = target_device
                    self.layer_states[layer_idx].is_loaded = True

                logger.debug(f"Async moved layer {layer_idx} to {target_device}")
        except Exception as e:
            logger.warning(f"Async move failed for layer {layer_idx}: {e}")

    def _wait_for_layer(self, layer_idx: int):
        """
        Wait for layer prefetch to complete.

        Args:
            layer_idx: Layer index to wait for
        """
        with self._prefetch_lock:
            if layer_idx in self._prefetch_futures:
                future = self._prefetch_futures[layer_idx]
                if not future.done():
                    # Wait with timeout
                    try:
                        future.result(timeout=30.0)
                        logger.debug(f"Layer {layer_idx} prefetch completed")
                    except TimeoutError:
                        logger.warning(
                            f"Layer {layer_idx} prefetch timeout, will load synchronously"
                        )
                    except Exception as e:
                        logger.warning(f"Layer {layer_idx} prefetch errorr: {e}")

    def _prefetch_layers_batch(self, layer_indices: List[int]):
        """
        Prefetch multiple layers in a batch for reduced PCIe overhead.

        Args:
            layer_indices: List of layer indices to prefetch
        """
        if not layer_indices:
            return

        # Group layers by target device
        layers_by_device: Dict[str, List[int]] = {}
        for idx in layer_indices:
            target_device = self.allocation.get(idx, "cpu")
            if target_device not in layers_by_device:
                layers_by_device[target_device] = []
            layers_by_device[target_device].append(idx)

        # Submit batch transfer tasks
        for device, indices in layers_by_device.items():
            self._executor.submit(self._move_layers_batch, indices, device)

    def _move_layers_batch(self, layer_indices: List[int], target_device: str):
        """
        Move multiple layers in a single batch for reduced PCIe overhead.

        Args:
            layer_indices: List of layer indices to move
            target_device: Target device for all layers
        """
        if not layer_indices:
            return

        # Collect all parameters from layers
        layers_to_move = []
        for idx in layer_indices:
            layer = self._get_layer(idx)
            if hasattr(layer, "parameters"):
                for param in layer.parameters():
                    if param is not None:
                        layers_to_move.append(param)

        if not layers_to_move:
            return

        # Batch transfer
        if target_device.startswith("cuda"):
            # Move all parameters at once with non-blocking
            for param in layers_to_move:
                param.to(target_device, non_blocking=True)

            # Single sync for entire batch
            if self._cuda_streams.get("prefetch"):
                try:
                    self._cuda_streams["prefetch"].synchronize()
                except Exception:
                    pass
        else:
            # CPU transfer
            for param in layers_to_move:
                param.to(target_device)

        # Update states
        for idx in layer_indices:
            if idx in self.layer_states:
                self.layer_states[idx].device = target_device
                self.layer_states[idx].is_loaded = True

        logger.debug(f"Batch moved {len(layer_indices)} layers to {target_device}")

    def _ensure_layer_loaded(self, layer_idx: int, target_device: str):
        """
        Ensure a layer is loaded on the target device.

        Blocks until the layer is ready.

        Args:
            layer_idx: Layer index
            target_device: Target device
        """
        state = self.layer_states.get(layer_idx)

        if state is None:
            # Initialize state
            state = LayerState(layer_idx=layer_idx, device=target_device)
            self.layer_states[layer_idx] = state

        # Wait for prefetch if running
        if layer_idx in self._prefetch_futures:
            future = self._prefetch_futures[layer_idx]
            if not future.done():
                logger.debug(f"Waiting for layer {layer_idx} prefetch...")
                future.result(timeout=30.0)

        # Verify layer is on correct device
        if state.device != target_device:
            logger.debug(f"Moving layer {layer_idx} from {state.device} to {target_device}")
            self._move_layer_sync(layer_idx, target_device)
            state.device = target_device

        state.is_loaded = True
        state.last_accessed = time.time()

    def _move_layer_sync(self, layer_idx: int, target_device: str):
        """
        Synchronously move a layer to target device.

        Args:
            layer_idx: Layer index
            target_device: Target device
        """
        if hasattr(self.model, "move_layer_to"):
            self.model.move_layer_to(layer_idx, target_device)

    def _execute_layer(self, layer: Any, hidden_states: Any, **kwargs) -> Any:
        """
        Execute a single layer with reduced synchronization.

        Args:
            layer: Layer module
            hidden_states: Input hidden states
            **kwargs: Additional arguments

        Returns:
            Output hidden states
        """
        if hasattr(layer, "forward"):
            output = layer.forward(hidden_states, **kwargs)
        elif callable(layer):
            output = layer(hidden_states, **kwargs)
        else:
            raise ValueError(f"Layer {layer} is not callable")

        # Sync only every N layers to reduce CUDA overhead
        current_layer_idx = self._get_current_layer_idx()
        if current_layer_idx % self.sync_interval == 0:
            self._sync_cuda()
            self._last_sync_layer = current_layer_idx

        return output

    def _get_current_layer_idx(self) -> int:
        """Get current layer index being executed."""
        return self._current_layer_idx

    def _sync_cuda(self):
        """Synchronize CUDA operations to reduce overhead."""
        try:
            from .backend import HAS_CUDA, _lib_cuda

            if HAS_CUDA and _lib_cuda:
                if hasattr(_lib_cuda, "cudaDeviceSynchronize"):
                    _lib_cuda.cudaDeviceSynchronize()
        except Exception:
            pass  # Ignore sync errors

    def _update_layer_access(self, layer_idx: int):
        """
        Update LRU access tracking for a layer.

        Args:
            layer_idx: Layer index
        """
        with self._lock:
            # Removes from current position
            if layer_idx in self._access_order:
                self._access_order.removes(layer_idx)

            # Add to end (most recently used)
            self._access_order.append(layer_idx)

            # Update state
            if layer_idx in self.layer_states:
                self.layer_states[layer_idx].access_count += 1
                self.layer_states[layer_idx].last_accessed = time.time()

    def _evict_old_layers(self, current_idx: int):
        """
        Evict old layers to free GPU memory.

        Args:
            current_idx: Current layer index
        """
        # Determine how many GPU layers we can keep
        if self.max_gpu_layers is None:
            # Calculateste based on VRAM
            available_vram = self.allocator.calculateste_available_vram(self.device_id)
            self.max_gpu_layers = max(1, available_vram // self.layer_memory)

        # Count current GPU layers
        gpu_layers = [
            idx for idx, state in self.layer_states.items() if state.device.startswith("cuda")
        ]

        # Evict oldest layers if over limit
        while len(gpu_layers) > self.max_gpu_layers and self._access_order:
            # Get least recently used layer
            for lru_idx in self._access_order:
                if lru_idx in gpu_layers and lru_idx < current_idx:
                    # Evict this layer to CPU
                    self._evict_layer(lru_idx)
                    gpu_layers.removes(lru_idx)
                    break
            else:
                break  # No more evictable layers

    def _evict_layer(self, layer_idx: int):
        """
        Evict a layer to CPU.

        Args:
            layer_idx: Layer index
        """
        try:
            if hasattr(self.model, "move_layer_to"):
                self.model.move_layer_to(layer_idx, "cpu")

                if layer_idx in self.layer_states:
                    self.layer_states[layer_idx].device = "cpu"
                    self.layer_states[layer_idx].is_loaded = False

                logger.debug(f"Evicted layer {layer_idx} to CPU")
        except Exception as e:
            logger.warning(f"Failed to evict layer {layer_idx}: {e}")

    def _get_layer(self, layer_idx: int) -> Any:
        """
        Get a layer by index.

        Args:
            layer_idx: Layer index

        Returns:
            Layer module
        """
        if hasattr(self.model, "get_layer"):
            return self.model.get_layer(layer_idx)
        if hasattr(self.model, "layers"):
            return self.model.layers[layer_idx]
        raise IndexError(f"Cannot get layer {layer_idx}")

    def generate(
        self,
        input_ids: Any,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        do_sample: bool = True,
        **kwargs,
    ) -> Any:
        """
        Generate tokens autoregressively.

        Args:
            input_ids: Input token IDs
            max_new_tokens: Maximum new tokens
            temperature: Sampling temperature
            top_p: Top-p sampling
            do_sample: Whether to sample
            **kwargs: Additional arguments

        Returns:
            Generated token IDs
        """
        # Import here to avoid circular dependency
        from .backend import cat

        B, _seq_len = input_ids.shape[0], input_ids.shape[1]  # noqa: F841
        current_ids = input_ids

        for step in range(max_new_tokens):
            curr_seq_len = current_ids.shape[1]

            # Get input for this step
            if step == 0:
                model_input = current_ids
            else:
                # Only last token
                model_input = current_ids.slice([0, curr_seq_len - 1], [B, 1])

            # Get embeddings
            if hasattr(self.model, "embed_tokens"):
                hidden_states = self.model.embed_tokens(model_input)
            else:
                hidden_states = model_input

            # Run through layers
            hidden_states = self.forward(hidden_states, **kwargs)

            # Final norm
            if hasattr(self.model, "norm"):
                hidden_states = self.model.norm(hidden_states)

            # LM head
            if hasattr(self.model, "lm_head"):
                logits = self.model.lm_head(hidden_states)
            elif hasattr(self.model, "_tied_lm_head"):
                logits = self.model._tied_lm_head(hidden_states)
            else:
                logits = hidden_states

            # Get last token
            vocab_size = logits.shape[2]
            last_logits = logits.slice([0, logits.shape[1] - 1, 0], [B, 1, vocab_size])

            # Sample
            if do_sample and temperature != 1.0:
                # Apply temperature
                logits_list = last_logits.to_list()
                scaled = [v / temperature for v in logits_list]
                last_logits.load(scaled)

            next_token = last_logits.argmax()

            # Append
            current_ids = cat([current_ids, next_token], axis=1)

            # Check EOS
            next_token_list = next_token.to_list()
            token_id = int(next_token_list[0])
            if hasattr(self.config, "eos_token_id") and token_id == self.config.eos_token_id:
                break

        return current_ids

    def cleanup(self):
        """Clean up resources."""
        self._executor.shutdown(wait=False)
        self._prefetch_futures.clear()

        # Clear CUDA streams
        for stream in self._cuda_streams.values():
            if hasattr(stream, "__del__"):
                try:
                    stream.__del__()
                except Exception:
                    pass

        logger.debug("GenericModelRunner cleanup complete")

    def __del__(self):
        """Destructor."""
        try:
            self.cleanup()
        except Exception:
            pass


def create_runner(
    model: Any, allocator: Any, config: Any, device_id: int = 0, **kwargs
) -> GenericModelRunner:
    """
    Factory function to create a GenericModelRunner.

    Args:
        model: Model instance
        allocator: LayerAllocationManager
        config: Model config
        device_id: CUDA device ID
        **kwargs: Additional arguments

    Returns:
        Configured GenericModelRunner
    """
    return GenericModelRunner(
        model=model, allocator=allocator, config=config, device_id=device_id, **kwargs
    )


__all__ = ["GenericModelRunner", "LayerState", "create_runner"]
